"""Тренажер до захисту лаби — локальна модель через Ollama.

Вставляєш свій код або шматок звіту, модель ставить питання, які може поставити викладач
на захисті, а потім перевіряє твою відповідь і пояснює, чого в ній не вистачає.

Запуск (детальніше в README.md):
    1. Встановити Ollama з https://ollama.com і завантажити модель:
           ollama pull qwen3:4b-instruct-2507-q4_K_M
    2. pip install -r requirements.txt
    3. python app.py   ->  відкрити http://127.0.0.1:7860
"""

import os
import re

import gradio as gr
from openai import OpenAI, APIConnectionError, APITimeoutError, NotFoundError, APIStatusError

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("TRAINER_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
TIMEOUT = 120

# Параметри генерації (чому саме такі — в README.md)
QUESTIONS_TEMPERATURE = 0.4
CHECK_TEMPERATURE = 0.1
QUESTIONS_MAX_TOKENS = 450
CHECK_MAX_TOKENS = 400
MAX_INPUT_CHARS = 8000    # ~2.5-3 тис. токенів: разом із системним промптом і відповіддю влазить у контекст 4096, який Ollama ставить за замовчуванням

client = OpenAI(base_url=BASE_URL, api_key="local", timeout=TIMEOUT, max_retries=0)

QUESTIONS_SYSTEM = (
    "Ти викладач університету на захисті лабораторної роботи. Тобі дають код або фрагмент звіту студента. "
    "Постав рівно 5 коротких питань українською, які перевіряють, чи студент сам розуміє свою роботу: "
    "чому обрано саме такий підхід, що робить конкретний рядок чи функція, що буде, якщо щось змінити. "
    "Питання мають стосуватися саме цього тексту, а не теорії загалом. "
    "Формат відповіді: тільки нумерований список з 5 рядків, без вступу і без відповідей."
)

CHECK_SYSTEM = (
    "Ти викладач на захисті лабораторної. Оціни відповідь студента на питання до його роботи. "
    "Відповідай українською у такому форматі:\n"
    "Оцінка: X/5\n"
    "Що добре: одне-два речення.\n"
    "Чого не вистачає: одне-два речення.\n"
    "Як відповісти краще: коротка правильна відповідь у 2-3 реченнях.\n"
    "Якщо студент написав щось на кшталт «не знаю» або відповідь не по темі, став 0/5 і поясни правильну відповідь."
)


def friendly_error(error):
    """Перетворює помилку клієнта на зрозуміле повідомлення."""
    if isinstance(error, APITimeoutError):
        return f"⏱ Модель не відповіла за {TIMEOUT} с. Спробуй коротший текст або перевір, чи модель не завантажена в RAM замість відеокарти (`ollama ps`)."
    if isinstance(error, APIConnectionError):
        return f"🔌 Не вдалося підключитися до Ollama за адресою {BASE_URL}. Запусти Ollama (іконка в треї або `ollama serve`) і спробуй ще раз."
    if isinstance(error, NotFoundError):
        return f"📦 Модель `{MODEL}` не знайдено. Завантаж її командою: `ollama pull {MODEL}`"
    if isinstance(error, APIStatusError):
        return f"⚠️ Сервер повернув помилку {error.status_code}: {error.message}"
    return f"⚠️ Несподівана помилка: {error}"


def stream_answer(system, user, temperature, max_tokens):
    """Стрімінговий запит; повертає (накопичений текст, причина зупинки) по шматочках."""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    text = ""
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            text += choice.delta.content
        yield text, choice.finish_reason


def parse_questions(text):
    questions = []
    for line in text.splitlines():
        match = re.match(r"^\s*\d+[.)]\s*(.+)", line)
        if match:
            questions.append(match.group(1).strip())
    return questions


def read_file(file_path):
    if file_path is None:
        return gr.update()
    try:
        with open(file_path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        gr.Warning("Не вдалося прочитати файл як текст. Підтримуються .py, .js, .md, .txt та інші текстові файли.")
        return gr.update()


def generate_questions(work_text):
    if not work_text or not work_text.strip():
        yield "Встав код або фрагмент звіту, щоб я могла поставити питання.", gr.update(choices=[], value=None)
        return
    note = ""
    if len(work_text) > MAX_INPUT_CHARS:
        work_text = work_text[:MAX_INPUT_CHARS]
        note = f"\n\n_Текст довгий, тому я взяла тільки перші {MAX_INPUT_CHARS} символів._"

    yield "⏳ Модель читає твою роботу...", gr.update(choices=[], value=None)
    text, finish = "", None
    try:
        for text, finish in stream_answer(QUESTIONS_SYSTEM, work_text, QUESTIONS_TEMPERATURE, QUESTIONS_MAX_TOKENS):
            yield text, gr.update()
    except Exception as error:
        yield friendly_error(error), gr.update(choices=[], value=None)
        return

    questions = parse_questions(text)
    if len(questions) < 3:
        yield (text + "\n\n⚠️ Модель повернула відповідь не у форматі списку питань. Натисни кнопку ще раз.",
               gr.update(choices=[], value=None))
        return
    if finish == "length":
        note += "\n\n_Відповідь обрізано лімітом токенів._"
    yield text + note, gr.update(choices=questions, value=questions[0])


def check_answer(work_text, question, answer):
    if not question:
        yield "Спершу згенеруй питання і вибери одне зі списку."
        return
    if not answer or not answer.strip():
        yield "Напиши свою відповідь на питання."
        return
    user = (f"Робота студента:\n{work_text[:MAX_INPUT_CHARS]}\n\n"
            f"Питання: {question}\n\nВідповідь студента: {answer}")
    yield "⏳ Перевіряю відповідь..."
    text = ""
    try:
        for text, finish in stream_answer(CHECK_SYSTEM, user, CHECK_TEMPERATURE, CHECK_MAX_TOKENS):
            yield text
    except Exception as error:
        yield friendly_error(error)
        return
    if not text.strip():
        yield "⚠️ Модель повернула порожню відповідь. Спробуй ще раз."
    elif "Оцінка" not in text:
        yield text + "\n\n_⚠️ Модель відповіла не за шаблоном, оцінку не виставлено._"


with gr.Blocks(title="Тренажер до захисту лаби") as demo:
    gr.Markdown(f"## 🎓 Тренажер до захисту лаби\nЛокальна модель `{MODEL}` через Ollama, нічого не йде в інтернет.")
    with gr.Row():
        with gr.Column():
            file_in = gr.File(label="Файл з кодом або звітом (необовʼязково)", type="filepath")
            work_in = gr.Textbox(lines=14, label="Код або фрагмент звіту", placeholder="Встав сюди свій код...")
            ask_btn = gr.Button("Поставити питання", variant="primary")
        with gr.Column():
            questions_out = gr.Markdown(label="Питання викладача")
            question_pick = gr.Dropdown(label="Питання, на яке відповідаю", choices=[])
            answer_in = gr.Textbox(lines=4, label="Моя відповідь")
            check_btn = gr.Button("Перевірити відповідь")
            feedback_out = gr.Markdown()

    file_in.change(read_file, inputs=file_in, outputs=work_in)
    ask_btn.click(generate_questions, inputs=work_in, outputs=[questions_out, question_pick])
    check_btn.click(check_answer, inputs=[work_in, question_pick, answer_in], outputs=feedback_out)

if __name__ == "__main__":
    demo.launch()
