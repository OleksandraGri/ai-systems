"""Секундомір для замірів «до»: засікаю, скільки часу йде на планування без AI.

Запуск: python timer.py day   (або week)
Натисни Enter, коли почала планувати, і ще раз, коли план готовий.
Результат дописується в logs/before.csv.
"""

import csv
import os
import sys
import time
from datetime import datetime

mode = sys.argv[1] if len(sys.argv) > 1 else "day"
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "before.csv")
os.makedirs(os.path.dirname(path), exist_ok=True)

input(f"Планування ({mode}) без AI. Натисни Enter, коли почнеш...")
start = time.time()
input("Плануй як зазвичай. Натисни Enter, коли план готовий...")
minutes = (time.time() - start) / 60
edits = input("Скільки разів довелось щось переносити чи виправляти? (число, Enter = 0): ").strip() or "0"
note = input("Коротка примітка (необовʼязково): ").strip()

new_file = not os.path.exists(path)
with open(path, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["time", "mode", "minutes", "manual_edits", "note"])
    writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), mode, round(minutes, 1), edits, note])
print(f"Записано: {minutes:.1f} хв")
