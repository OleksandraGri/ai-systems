"""Планувальник дня й тижня на локальній моделі (Ollama).

Запуск: див. README.md. Коротко:
    ollama pull qwen3:4b-instruct-2507-q4_K_M
    pip install -r requirements.txt
    python planner.py   ->  http://127.0.0.1:7861
"""

import csv
import json
import os
import time
from datetime import date, datetime, timedelta

import gradio as gr
import pandas as pd
from openai import APIConnectionError, APITimeoutError, NotFoundError

import core

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(os.path.join(LOG_DIR, "plans"), exist_ok=True)
USAGE_LOG = os.path.join(LOG_DIR, "usage.csv")
DAY_COLUMNS = ["Початок", "Кінець", "Що робити", "Тип"]
WEEK_COLUMNS = ["Дата", "День", "Справа", "Годин"]


def friendly_error(error):
    if isinstance(error, APIConnectionError):
        return "🔌 Ollama не запущена. Запусти її (іконка в треї або `ollama serve`) і спробуй ще раз."
    if isinstance(error, APITimeoutError):
        return "⏱ Модель думала занадто довго. Спробуй коротший список справ."
    if isinstance(error, NotFoundError):
        return f"📦 Модель не знайдена. Виконай: `ollama pull {core.MODEL}`"
    if isinstance(error, (ValueError, KeyError)):
        return f"⚠️ Модель повернула некоректну відповідь ({error}). Натисни «Скласти план» ще раз."
    return f"⚠️ Помилка: {error}"


def write_usage(row):
    new_file = not os.path.exists(USAGE_LOG)
    with open(USAGE_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def start_session():
    return {"started": time.time(), "generations": 0, "fixes": 0, "tokens": 0, "result": None, "table": None}


def status_text(result, seconds):
    lines = [f"Готово за {seconds:.0f} с. Виправлень після перевірки: {result['fixes']}."]
    if result["errors"]:
        lines.append("⚠️ Перевірка знайшла проблеми, які модель не виправила. Подивись уважно:")
        lines += [f"- {e}" for e in result["errors"]]
    else:
        lines.append("✅ Перевірка пройдена: нічого не перетинається з парами й подіями.")
    for item in result.get("not_fit", []):
        lines.append(f"🕒 Не влізло: {item.get('title')} — {item.get('reason', '')}")
    if result.get("comment"):
        lines.append(f"💬 {result['comment']}")
    return "\n".join(lines)


# ---------- день ----------

def make_day_plan(day_str, tasks_text, session):
    session = session or start_session()
    if not tasks_text.strip():
        return None, "Напиши, що треба зробити.", session
    try:
        day = date.fromisoformat(day_str.strip())
    except ValueError:
        return None, "Дата має бути у форматі РРРР-ММ-ДД, наприклад 2026-12-07.", session
    t0 = time.time()
    try:
        result = core.plan_day(day, tasks_text)
    except Exception as error:
        return None, friendly_error(error), session
    session["generations"] += 1
    session["fixes"] += result["fixes"]
    session["tokens"] += result["tokens"]
    session["result"] = result
    rows = [[p.get("start"), p.get("end"), p.get("title"), p.get("type", "task")] for p in result["plan"]]
    rows += [[b["start"], b["end"], "🔒 " + b["title"], "зайнято"] for b in result["busy"]]
    table = pd.DataFrame(sorted(rows, key=lambda r: str(r[0]).zfill(5)), columns=DAY_COLUMNS)
    session["table"] = table.values.tolist()
    return table, status_text(result, time.time() - t0), session


def accept_day(table, tasks_text, session):
    if not session or not session.get("result"):
        return "Спершу склади план.", None, start_session()
    result = session["result"]
    edits = count_edits(session["table"], table)
    seconds = time.time() - session["started"]
    # беру план з таблиці, бо я могла його підправити руками
    edited = [{"start": r[0], "end": r[1], "title": r[2], "type": r[3]} for r in table.values.tolist()
              if r[3] != "зайнято"]
    result = dict(result, plan=edited)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(os.path.join(LOG_DIR, "plans", f"{stamp}_day.json"), "w", encoding="utf-8") as f:
        json.dump({"input": tasks_text, **result}, f, ensure_ascii=False, indent=1)
    ics_path = os.path.join(LOG_DIR, "plans", f"{stamp}_day.ics")
    with open(ics_path, "w", encoding="utf-8") as f:
        f.write(core.day_plan_to_ics(result))
    write_usage({"time": stamp, "mode": "day", "target": result["day"], "seconds": round(seconds),
                 "generations": session["generations"], "auto_fixes": session["fixes"],
                 "errors_left": len(result["errors"]), "manual_edits": edits,
                 "tokens": session["tokens"], "model": core.MODEL})
    msg = (f"✅ План прийнято і збережено. На планування пішло {seconds / 60:.1f} хв, "
           f"генерацій: {session['generations']}, ручних правок: {edits}.\n"
           f"Файл для Google Календаря нижче: Налаштування → Імпорт і експорт → Імпорт.")
    return msg, ics_path, start_session()


# ---------- тиждень ----------

def make_week_plan(start_str, tasks_text, session):
    session = session or start_session()
    if not tasks_text.strip():
        return None, "Напиши справи на тиждень.", session
    try:
        start = date.fromisoformat(start_str.strip())
    except ValueError:
        return None, "Дата має бути у форматі РРРР-ММ-ДД.", session
    t0 = time.time()
    try:
        result = core.plan_week(start, tasks_text)
    except Exception as error:
        return None, friendly_error(error), session
    session["generations"] += 1
    session["fixes"] += result["fixes"]
    session["tokens"] += result["tokens"]
    session["result"] = result
    rows = []
    for day in result["days"]:
        d = date.fromisoformat(day["date"])
        for task in day.get("tasks", []):
            rows.append([day["date"], core.WEEKDAYS_UA[d.weekday()], task.get("title"), task.get("hours")])
    table = pd.DataFrame(rows, columns=WEEK_COLUMNS)
    session["table"] = table.values.tolist()
    free = ", ".join(f"{i['weekday'][:2]} {i['free_hours']}г" for i in result["days_info"])
    return table, status_text(result, time.time() - t0) + f"\nВільний час по днях: {free}", session


def accept_week(table, tasks_text, session):
    if not session or not session.get("result"):
        return "Спершу склади план.", start_session()
    result = session["result"]
    edits = count_edits(session["table"], table)
    seconds = time.time() - session["started"]
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(os.path.join(LOG_DIR, "plans", f"{stamp}_week.json"), "w", encoding="utf-8") as f:
        json.dump({"input": tasks_text, "table": table.values.tolist(), **result}, f, ensure_ascii=False, indent=1,
                  default=str)
    write_usage({"time": stamp, "mode": "week", "target": result["start"], "seconds": round(seconds),
                 "generations": session["generations"], "auto_fixes": session["fixes"],
                 "errors_left": len(result["errors"]), "manual_edits": edits,
                 "tokens": session["tokens"], "model": core.MODEL})
    return (f"✅ Тижневий план збережено. Планування зайняло {seconds / 60:.1f} хв, "
            f"генерацій: {session['generations']}, ручних правок: {edits}."), start_session()


def count_edits(original, table):
    if original is None or table is None:
        return 0
    new = table.values.tolist()
    changed = sum(1 for a, b in zip(original, new) for x, y in zip(a, b) if str(x) != str(y))
    return changed + abs(len(original) - len(new))


def show_data():
    schedule = core.load_schedule()
    today = date.today()
    lines = [f"**Модель:** `{core.MODEL}`", f"**День:** {schedule['day_start']}–{schedule['day_end']}", "",
             "**Зайнято на найближчі 7 днів:**"]
    for d in core.week_dates(today):
        slots = core.busy_slots(d, schedule)
        text = "; ".join(f"{s['start']}–{s['end']} {s['title']}" for s in slots) or "вільно"
        lines.append(f"- {d.isoformat()} ({core.WEEKDAYS_UA[d.weekday()]}): {text}")
    lines += ["", "**Дедлайни:**"]
    lines += [f"- {d['due']}: {d['title']} (~{d['hours']} год)" for d in core.load_deadlines()] or ["- немає"]
    if not os.path.exists(os.path.join(core.DATA_DIR, "calendar.ics")):
        lines.append("\n_Файл data/calendar.ics не знайдено: події з Google Календаря не враховуються._")
    return "\n".join(lines)


tomorrow = (date.today() + timedelta(days=1)).isoformat()
next_monday = (date.today() + timedelta(days=(7 - date.today().weekday()) % 7 or 7)).isoformat()

with gr.Blocks(title="Планувальник дня й тижня") as demo:
    gr.Markdown("## 🗓 Планувальник дня й тижня\nЛокальна модель через Ollama, дані нікуди не відправляються.")
    with gr.Tab("День"):
        day_session = gr.State(start_session)
        with gr.Row():
            with gr.Column(scale=1):
                day_in = gr.Textbox(value=tomorrow, label="Дата (РРРР-ММ-ДД)")
                day_tasks = gr.Textbox(lines=8, label="Що треба зробити (як в голові)",
                                       placeholder="доробити лабу з ШІ ~2 год, купити продукти, подзвонити мамі, ...")
                day_btn = gr.Button("Скласти план", variant="primary")
                day_accept = gr.Button("✅ Прийняти план")
            with gr.Column(scale=2):
                day_status = gr.Markdown()
                day_table = gr.Dataframe(headers=DAY_COLUMNS, interactive=True, wrap=True)
                day_msg = gr.Markdown()
                day_file = gr.File(label="План для Google Календаря (.ics)")
        day_btn.click(lambda: "⏳ Складаю план, це займає 10-40 секунд...", outputs=day_status).then(
            make_day_plan, [day_in, day_tasks, day_session], [day_table, day_status, day_session])
        day_accept.click(accept_day, [day_table, day_tasks, day_session], [day_msg, day_file, day_session])

    with gr.Tab("Тиждень"):
        week_session = gr.State(start_session)
        with gr.Row():
            with gr.Column(scale=1):
                week_in = gr.Textbox(value=next_monday, label="Понеділок тижня (РРРР-ММ-ДД)")
                week_tasks = gr.Textbox(lines=10, label="Справи на тиждень",
                                        placeholder="лаба 4 з ШІ (4 год), підготуватись до контрольної, прибирання, ...")
                week_btn = gr.Button("Скласти план на тиждень", variant="primary")
                week_accept = gr.Button("✅ Прийняти план")
            with gr.Column(scale=2):
                week_status = gr.Markdown()
                week_table = gr.Dataframe(headers=WEEK_COLUMNS, interactive=True, wrap=True)
                week_msg = gr.Markdown()
        week_btn.click(lambda: "⏳ Розкладаю справи по днях...", outputs=week_status).then(
            make_week_plan, [week_in, week_tasks, week_session], [week_table, week_status, week_session])
        week_accept.click(accept_week, [week_table, week_tasks, week_session], [week_msg, week_session])

    with gr.Tab("Мої дані"):
        data_md = gr.Markdown()
        gr.Button("Оновити").click(show_data, outputs=data_md)
        demo.load(show_data, outputs=data_md)

if __name__ == "__main__":
    demo.launch(server_port=7861, allowed_paths=[LOG_DIR])
