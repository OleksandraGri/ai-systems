"""Логіка планувальника: збираю дані, питаю модель, перевіряю відповідь кодом."""

import csv
import json
import os
import re
from datetime import date, datetime, timedelta, timezone

from openai import OpenAI

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("PLANNER_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WEEKDAYS_UA = ["понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота", "неділя"]

client = OpenAI(base_url=BASE_URL, api_key="local", timeout=180, max_retries=0)


# ---------- дані ----------

def load_schedule():
    with open(os.path.join(DATA_DIR, "schedule.json"), encoding="utf-8") as f:
        return json.load(f)


def load_deadlines():
    path = os.path.join(DATA_DIR, "deadlines.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{"title": r["title"], "due": r["due"], "hours": float(r.get("hours") or 1)} for r in rows]


def unfold_ics(text):
    return re.sub(r"\r?\n[ \t]", "", text)


def load_calendar_events(day):
    """Події з експорту Google Календаря (data/calendar.ics) на конкретний день.
    Читаю тільки прості події з часом початку й кінця, повторювані події пропускаю."""
    path = os.path.join(DATA_DIR, "calendar.ics")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        text = unfold_ics(f.read())
    events = []
    for block in text.split("BEGIN:VEVENT")[1:]:
        fields = {}
        for line in block.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.split(";")[0]] = value.strip()
        start, end = fields.get("DTSTART", ""), fields.get("DTEND", "")
        if "RRULE" in fields or len(start) < 15 or len(end) < 15:
            continue
        start_dt = parse_ics_time(start)
        end_dt = parse_ics_time(end)
        if start_dt.date() == day:
            events.append({"start": start_dt.strftime("%H:%M"), "end": end_dt.strftime("%H:%M"),
                           "title": fields.get("SUMMARY", "Подія з календаря")})
    return events


def parse_ics_time(value):
    dt = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    if value.endswith("Z"):  # Google зберігає час в UTC, переводжу в локальний
        dt = dt.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    return dt


def busy_slots(day, schedule=None):
    """Усе, що вже зайняте в цей день: пари, постійні справи, події з календаря."""
    schedule = schedule or load_schedule()
    weekday = WEEKDAYS[day.weekday()]
    slots = []
    for number, subject in schedule["pairs"].get(weekday, []):
        start, end = schedule["pair_times"][str(number)]
        slots.append({"start": start, "end": end, "title": f"{number} пара: {subject}"})
    for item in schedule.get("fixed", []):
        if weekday in item["days"]:
            slots.append({"start": item["start"], "end": item["end"], "title": item["title"]})
    slots += load_calendar_events(day)
    return sorted(slots, key=lambda s: s["start"])


# ---------- допоміжне ----------

def to_minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def overlaps(a, b):
    return to_minutes(a["start"]) < to_minutes(b["end"]) and to_minutes(b["start"]) < to_minutes(a["end"])


def free_minutes(day, schedule=None):
    schedule = schedule or load_schedule()
    total = to_minutes(schedule["day_end"]) - to_minutes(schedule["day_start"])
    busy = sum(to_minutes(s["end"]) - to_minutes(s["start"]) for s in busy_slots(day, schedule))
    return max(total - busy, 0)


def ask_model(system, user, temperature=0.2, max_tokens=1200):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    text = resp.choices[0].message.content or ""
    tokens = resp.usage.completion_tokens if resp.usage else 0
    try:
        return json.loads(text), tokens
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0)), tokens
        raise ValueError("Модель повернула не JSON: " + text[:200])


# ---------- план на день ----------

DAY_SYSTEM = """Ти помічник студентки, який складає план дня по годинах.
Тобі дають: дату, межі дня, зайняті слоти (пари, постійні справи, події календаря), дедлайни і список справ.
Правила:
- не став справи на зайняті слоти і між собою справи не мають перетинатися;
- усі справи мають бути між початком і кінцем дня;
- між великими блоками роби перерви 10-15 хвилин, на обід хоча б 30 хвилин;
- справи з ближчим дедлайном став раніше;
- якщо біля справи вказано тривалість (наприклад «2 години»), дай їй саме стільки часу;
- зайняті слоти НЕ включай у plan, там тільки справи, перерви й обід;
- не вигадуй нових справ, яких немає в списку (типу «підготовка до пари»), і не міняй їхні назви;
- якщо справу можна робити тільки з певної дати (наприклад «з 10 грудня»), раніше її не став;
- якщо всі справи не влазять, ті, що не влізли, поклади в "not_fit" і поясни чому.
Відповідай тільки JSON у форматі:
{"plan": [{"start": "HH:MM", "end": "HH:MM", "title": "...", "type": "task|break|meal"}],
 "not_fit": [{"title": "...", "reason": "..."}], "comment": "одне речення українською"}"""


def day_prompt(day, tasks_text, schedule):
    busy = busy_slots(day, schedule)
    deadlines = [d for d in load_deadlines() if d["due"] >= day.isoformat()]
    return (f"Дата: {day.isoformat()} ({WEEKDAYS_UA[day.weekday()]}).\n"
            f"Початок дня: {schedule['day_start']}, кінець: {schedule['day_end']}.\n"
            f"Зайняті слоти (їх НЕ чіпати): {json.dumps(busy, ensure_ascii=False)}\n"
            f"Дедлайни: {json.dumps(deadlines, ensure_ascii=False)}\n"
            f"Справи на сьогодні (як написала студентка):\n{tasks_text}")


def check_day_plan(result, day, schedule):
    """Повертає список помилок у плані. Порожній список = план коректний."""
    errors = []
    plan = result.get("plan")
    if not isinstance(plan, list) or not plan:
        return ["план порожній або не у форматі списку"]
    busy = busy_slots(day, schedule)
    day_start, day_end = to_minutes(schedule["day_start"]), to_minutes(schedule["day_end"])
    for item in plan:
        if not all(k in item for k in ("start", "end", "title")):
            errors.append(f"у пункті {item} немає start/end/title")
            continue
        if not re.fullmatch(r"\d{1,2}:\d{2}", str(item["start"])) or not re.fullmatch(r"\d{1,2}:\d{2}", str(item["end"])):
            errors.append(f"неправильний формат часу в «{item['title']}»")
            continue
        if to_minutes(item["end"]) <= to_minutes(item["start"]):
            errors.append(f"«{item['title']}» закінчується раніше, ніж починається")
        if to_minutes(item["start"]) < day_start or to_minutes(item["end"]) > day_end:
            errors.append(f"«{item['title']}» виходить за межі дня")
        for slot in busy:
            if overlaps(item, slot):
                errors.append(f"«{item['title']}» ({item['start']}-{item['end']}) перетинається з «{slot['title']}»")
    timed = sorted([p for p in plan if re.fullmatch(r"\d{1,2}:\d{2}", str(p.get("start", "")))
                    and re.fullmatch(r"\d{1,2}:\d{2}", str(p.get("end", "")))], key=lambda p: to_minutes(p["start"]))
    for a, b in zip(timed, timed[1:]):
        if overlaps(a, b):
            errors.append(f"«{a['title']}» і «{b['title']}» перетинаються між собою")
    return errors


def drop_busy_copies(result, busy):
    """Модель іноді копіює пари в план. Такі пункти просто викидаю, бо пари й так показуються окремо."""
    plan = result.get("plan")
    if isinstance(plan, list):
        result["plan"] = [p for p in plan if not any(
            p.get("start") == s["start"] and p.get("end") == s["end"] or p.get("title") == s["title"] for s in busy)]
    return result


def plan_day(day, tasks_text, max_fixes=2):
    """Питає модель і, якщо в плані є помилки, просить виправити (до max_fixes разів)."""
    schedule = load_schedule()
    user = day_prompt(day, tasks_text, schedule)
    busy = busy_slots(day, schedule)
    result, tokens = ask_model(DAY_SYSTEM, user)
    result = drop_busy_copies(result, busy)
    errors = check_day_plan(result, day, schedule) + check_day_coverage(result, tasks_text)
    fixes = 0
    while errors and fixes < max_fixes:
        fixes += 1
        fix_user = (user + "\n\nТвій попередній план:\n" + json.dumps(result, ensure_ascii=False) +
                    "\n\nУ ньому помилки, виправ їх і поверни повний план заново:\n- " + "\n- ".join(errors))
        result, more = ask_model(DAY_SYSTEM, fix_user)
        result = drop_busy_copies(result, busy)
        tokens += more
        errors = check_day_plan(result, day, schedule) + check_day_coverage(result, tasks_text)
    plan = sorted(result.get("plan", []), key=lambda p: to_minutes(p["start"]) if re.fullmatch(r"\d{1,2}:\d{2}", str(p.get("start", ""))) else 0)
    return {"day": day.isoformat(), "plan": plan, "busy": busy_slots(day, schedule),
            "not_fit": result.get("not_fit", []), "comment": result.get("comment", ""),
            "errors": errors, "fixes": fixes, "tokens": tokens}


# ---------- чи всі справи потрапили в план ----------

def parse_tasks(tasks_text):
    """Розбираю текст справ на пункти: перше слово (щоб шукати в плані), години і скільки разів."""
    items = []
    for line in re.split(r"[\n,;]+", tasks_text):
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        hours = re.search(r"(\d+(?:[.,]\d+)?)(?:\s*-\s*\d+(?:[.,]\d+)?)?\s*год", low)
        times = 1
        if "двічі" in low or "2 рази" in low:
            times = 2
        elif "тричі" in low or "3 рази" in low:
            times = 3
        elif "щодня" in low or "кожен день" in low:
            times = 7
        items.append({"text": line, "key": low.split()[0][:5],
                      "hours": float(hours.group(1).replace(",", ".")) if hours else None, "times": times})
    return items


def in_not_fit(result, key):
    return any(key in str(n.get("title", "")).lower() for n in result.get("not_fit", []) or [])


def check_day_coverage(result, tasks_text):
    errors = []
    for task in parse_tasks(tasks_text):
        if in_not_fit(result, task["key"]):
            continue
        blocks = [p for p in result.get("plan", []) if task["key"] in str(p.get("title", "")).lower()
                  and re.fullmatch(r"\d{1,2}:\d{2}", str(p.get("start", ""))) and re.fullmatch(r"\d{1,2}:\d{2}", str(p.get("end", "")))]
        if not blocks:
            errors.append(f"справи «{task['text']}» немає в плані, додай її або поклади в not_fit")
            continue
        minutes = sum(to_minutes(b["end"]) - to_minutes(b["start"]) for b in blocks)
        if task["hours"] and minutes < task["hours"] * 60 - 15:
            errors.append(f"«{task['text']}» має займати {task['hours']:g} год, а в плані лише {minutes} хв")
    return errors


def check_week_coverage(result, tasks_text):
    errors = []
    for task in parse_tasks(tasks_text):
        if in_not_fit(result, task["key"]):
            continue
        days_with = sum(1 for d in result.get("days", []) or []
                        if any(task["key"] in str(t.get("title", "")).lower() for t in d.get("tasks", [])))
        # «щодня» з датою початку («з 10 грудня») рахую хоча б як 3 дні, щоб справа не зникала
        need = task["times"] if not re.search(r"\bз\s+\d", task["text"].lower()) else min(task["times"], 3)
        if days_with < need:
            errors.append(f"«{task['text']}» стоїть у {days_with} дн., а треба хоча б {need}")
    return errors


# ---------- план на тиждень ----------

WEEK_SYSTEM = """Ти помічник студентки, який розподіляє справи на тиждень по днях.
Тобі дають: дні тижня з кількістю вільних годин у кожному, дедлайни і список справ.
Правила:
- справу з дедлайном став не пізніше дня дедлайну, краще за 1-2 дні до нього;
- великі справи (більше 2 годин) розбивай на частини по 1-2 години в різні дні;
- у день не можна ставити більше годин, ніж там вільно, і краще лишати запас 1-2 години;
- якщо справу треба зробити кілька разів (наприклад «двічі»), постав її стільки разів у різні дні;
- «щодня» означає кожен день тижня, а «з 10 числа» означає не раніше цієї дати;
- не вигадуй нових справ і не міняй назви справ зі списку;
- кожна справа зі списку має потрапити в план або в "not_fit".
Відповідай тільки JSON у форматі:
{"days": [{"date": "YYYY-MM-DD", "tasks": [{"title": "...", "hours": 1.5}]}],
 "not_fit": [{"title": "...", "reason": "..."}], "comment": "одне речення українською"}"""


def week_dates(start):
    return [start + timedelta(days=i) for i in range(7)]


def check_week_plan(result, dates, schedule):
    errors = []
    days = result.get("days")
    if not isinstance(days, list) or not days:
        return ["немає списку днів"]
    allowed = {d.isoformat(): d for d in dates}
    deadlines = {d["title"].lower(): d["due"] for d in load_deadlines()}
    for day in days:
        iso = day.get("date")
        if iso not in allowed:
            errors.append(f"день {iso} не входить у цей тиждень")
            continue
        hours = sum(float(t.get("hours", 0)) for t in day.get("tasks", []))
        free = free_minutes(allowed[iso], schedule) / 60
        if hours > free:
            errors.append(f"на {iso} заплановано {hours:.1f} год, а вільно лише {free:.1f} год")
        for task in day.get("tasks", []):
            if float(task.get("hours", 0)) > 2.5:
                errors.append(f"«{task['title']}» на {iso} займає {task['hours']} год одним блоком, розбий на частини по 1-2 год у різні дні")
            for title, due in deadlines.items():
                if title in str(task.get("title", "")).lower() and iso > due:
                    errors.append(f"«{task['title']}» стоїть на {iso}, а дедлайн {due}")
    return errors


def plan_week(start, tasks_text, max_fixes=2):
    schedule = load_schedule()
    dates = week_dates(start)
    days_info = [{"date": d.isoformat(), "weekday": WEEKDAYS_UA[d.weekday()],
                  "free_hours": round(free_minutes(d, schedule) / 60, 1)} for d in dates]
    user = (f"Дні тижня: {json.dumps(days_info, ensure_ascii=False)}\n"
            f"Дедлайни: {json.dumps(load_deadlines(), ensure_ascii=False)}\n"
            f"Справи на тиждень (як написала студентка):\n{tasks_text}")
    result, tokens = ask_model(WEEK_SYSTEM, user, max_tokens=1500)
    errors = check_week_plan(result, dates, schedule) + check_week_coverage(result, tasks_text)
    fixes = 0
    while errors and fixes < max_fixes:
        fixes += 1
        fix_user = (user + "\n\nТвій попередній план:\n" + json.dumps(result, ensure_ascii=False) +
                    "\n\nУ ньому помилки, виправ їх і поверни повний план заново:\n- " + "\n- ".join(errors))
        result, more = ask_model(WEEK_SYSTEM, fix_user, max_tokens=1500)
        tokens += more
        errors = check_week_plan(result, dates, schedule) + check_week_coverage(result, tasks_text)
    return {"start": start.isoformat(), "days": result.get("days", []), "days_info": days_info,
            "not_fit": result.get("not_fit", []), "comment": result.get("comment", ""),
            "errors": errors, "fixes": fixes, "tokens": tokens}


# ---------- експорт у Google Календар ----------

def day_plan_to_ics(result):
    day = date.fromisoformat(result["day"]).strftime("%Y%m%d")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//day-planner//UA"]
    for i, item in enumerate(result["plan"]):
        if item.get("type") == "break":
            continue
        start = item["start"].replace(":", "").zfill(4)
        end = item["end"].replace(":", "").zfill(4)
        lines += ["BEGIN:VEVENT", f"UID:{day}-{i}@day-planner", f"DTSTAMP:{datetime.now():%Y%m%dT%H%M%S}",
                  f"DTSTART:{day}T{start}00", f"DTEND:{day}T{end}00", f"SUMMARY:{item['title']}", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
