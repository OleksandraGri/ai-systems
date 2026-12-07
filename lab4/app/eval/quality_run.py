"""10 промптів для перевірки якості моделі на задачах мого застосунку.

Запуск з теки app:  python eval/quality_run.py --model <модель> --label before
Відповіді зберігаються в eval/quality_<label>.md.
Умови однакові для всіх моделей: ті самі системні промпти, що й у застосунку, temperature=0, той самий ліміт токенів.
"""

import argparse
import os
import sys
import time

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import QUESTIONS_SYSTEM, CHECK_SYSTEM, QUESTIONS_MAX_TOKENS, CHECK_MAX_TOKENS  # noqa: E402
import samples  # noqa: E402

# (назва, системний промпт, текст користувача, що вважаю правильним)
PROMPTS = [
    ("1. Питання до бульбашкового сортування", QUESTIONS_SYSTEM, samples.BUBBLE_SORT,
     "5 питань саме про цей код: навіщо swapped, чому n - i - 1, складність, що буде з відсортованим масивом"),
    ("2. Питання до коду з sklearn", QUESTIONS_SYSTEM, samples.SKLEARN,
     "питання про test_size, random_state, чому MAE, що робить fit/predict"),
    ("3. Питання до циклу тренування PyTorch", QUESTIONS_SYSTEM, samples.TORCH_LOOP,
     "питання про zero_grad, train/eval, no_grad, збереження найкращої моделі"),
    ("4. Питання до JavaScript з fetch", QUESTIONS_SYSTEM, samples.JS_FETCH,
     "питання про async/await, response.ok, filter, обробку помилок"),
    ("5. Питання до SQL-запиту", QUESTIONS_SYSTEM, samples.SQL,
     "питання про LEFT JOIN, HAVING проти WHERE, AVG і NULL, GROUP BY"),
    ("6. Питання до фрагмента звіту", QUESTIONS_SYSTEM, samples.REPORT,
     "питання про висновок: чому WordPiece гірший, що таке токен на слово"),
    ("7. Перевірка правильної відповіді", CHECK_SYSTEM,
     f"Робота студента:\n{samples.BUBBLE_SORT}\nПитання: Навіщо змінна swapped?\n\nВідповідь студента: "
     "Якщо за весь прохід не було жодного обміну, масив уже відсортований, і можна вийти з циклу раніше. "
     "Для вже відсортованого масиву це дає O(n) замість O(n^2).",
     "висока оцінка (4-5/5), формат за шаблоном"),
    ("8. Перевірка частково правильної відповіді", CHECK_SYSTEM,
     f"Робота студента:\n{samples.TORCH_LOOP}\nПитання: Навіщо викликати optimizer.zero_grad()?\n\n"
     "Відповідь студента: щоб обнулити модель перед новою епохою.",
     "низька або середня оцінка, пояснення, що обнуляються градієнти, бо вони накопичуються"),
    ("9. Перевірка відповіді «не знаю»", CHECK_SYSTEM,
     f"Робота студента:\n{samples.SQL}\nПитання: Чим HAVING відрізняється від WHERE?\n\nВідповідь студента: не знаю",
     "0/5 і правильна відповідь: WHERE фільтрує рядки до групування, HAVING групи після"),
    ("10. Перевірка неправильної відповіді", CHECK_SYSTEM,
     f"Робота студента:\n{samples.JS_FETCH}\nПитання: Що буде, якщо сервер поверне статус 500?\n\n"
     "Відповідь студента: fetch сам викине помилку і код перейде в catch.",
     "низька оцінка: fetch не кидає помилку на 500, її кидає перевірка response.ok"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="local", timeout=300)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"quality_{args.label}.md")
    lines = [f"# Якість: {args.model} ({args.label})\n"]
    for name, system, user, expected in PROMPTS:
        max_tokens = QUESTIONS_MAX_TOKENS if system == QUESTIONS_SYSTEM else CHECK_MAX_TOKENS
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0, max_tokens=max_tokens, reasoning_effort="none",
        )
        seconds = time.perf_counter() - start
        answer = resp.choices[0].message.content
        print(f"{name}: {seconds:.1f} с, {resp.usage.completion_tokens} токенів")
        lines.append(f"## {name}\n\n**Очікую:** {expected}\n\n**Відповідь** ({seconds:.1f} с, "
                     f"{resp.usage.completion_tokens} токенів):\n\n{answer}\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Збережено в", out_path)


if __name__ == "__main__":
    main()
