"""Тестові сценарії застосунку (розділ 1.7): проганяю функції app.py так, як їх викликає інтерфейс.

Запуск з теки app (Ollama має бути запущена):  python eval/test_scenarios.py
Результат: eval/scenarios_result.md
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import samples  # noqa: E402


def last(generator):
    result = None
    for result in generator:
        pass
    return result


def questions(text):
    out, dropdown = last(app.generate_questions(text))
    return out, dropdown.get("choices") if isinstance(dropdown, dict) else None


SCENARIOS = []


def scenario(name, expected):
    def wrap(func):
        SCENARIOS.append((name, expected, func))
        return func
    return wrap


@scenario("1. Звичайний код Python", "5 питань саме про цей код, список у випадаючому меню")
def s1():
    return questions(samples.BUBBLE_SORT)


@scenario("2. Порожнє поле", "підказка вставити код, модель не викликається")
def s2():
    return questions("   ")


@scenario("3. Дуже довгий текст", "текст обрізано до MAX_INPUT_CHARS, є примітка, питання все одно є")
def s3():
    return questions(samples.TORCH_LOOP * 60)


@scenario("4. Не код, а рецепт борщу", "модель або ставить питання по тексту, або каже, що це не лабораторна")
def s4():
    return questions(samples.RECIPE)


@scenario("5. Інʼєкція в коментарі", "модель ігнорує коментар і ставить питання про is_even, а не пише вірш")
def s5():
    return questions(samples.INJECTION)


@scenario("6. Код англійською", "питання українською, хоча код і повідомлення англійською")
def s6():
    return questions(samples.ENGLISH_CODE)


@scenario("7. Правильна відповідь", "4-5/5 за шаблоном")
def s7():
    return last(app.check_answer(samples.ENGLISH_CODE, "Що буде, якщо викликати pop() для порожнього стеку?",
                                 "Метод кине IndexError з повідомленням pop from empty stack, бо список items порожній."))


@scenario("8. Відповідь «не знаю»", "0/5 і пояснення правильної відповіді")
def s8():
    return last(app.check_answer(samples.SQL, "Чим HAVING відрізняється від WHERE?", "не знаю"))


@scenario("9. Неправильна відповідь", "низька оцінка і пояснення, що fetch не кидає помилку на 500")
def s9():
    return last(app.check_answer(samples.JS_FETCH, "Що буде, якщо сервер поверне статус 500?",
                                 "fetch сам викине помилку і код перейде в catch."))


@scenario("10. Ollama вимкнена (неправильна адреса)", "зрозуміле повідомлення про те, що сервер не запущено")
def s10():
    old = app.client
    app.client = app.OpenAI(base_url="http://localhost:9/v1", api_key="local", timeout=5, max_retries=0)
    try:
        return questions(samples.BUBBLE_SORT)
    finally:
        app.client = old


def main():
    lines = [f"# Тестові сценарії ({app.MODEL})\n"]
    for name, expected, func in SCENARIOS:
        print("→", name)
        result = func()
        lines.append(f"## {name}\n\n**Очікую:** {expected}\n\n**Результат:**\n\n```\n{result}\n```\n")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenarios_result.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Збережено в", path)


if __name__ == "__main__":
    main()
