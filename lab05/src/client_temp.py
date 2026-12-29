import os
import csv
import time
import requests
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL")
URL = os.getenv("BASE_URL")

if not MODEL or not URL:
    raise ValueError("Не заданы переменные окружения OLLAMA_MODEL или BASE_URL")

PROMPT = (
    "Придумай короткую историю (4–6 предложений) о роботе, "
    "который научился мечтать. Дай истории название."
)

TEMPERATURES = [
    ("низкая", 0.3),
    ("средняя", 1.0),
    ("высокая", 1.5),
]

os.makedirs("../results", exist_ok=True)
csv_path = "../results/temperature_test.csv"

file_exists = os.path.isfile(csv_path)
rows = []

print(f"Запуск задания")

for label, temp in TEMPERATURES:
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "stream": False,
        "options": {"temperature": temp},
    }

    t0 = time.perf_counter()

    try:
        r = requests.post(URL, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        answer = data.get("response", "").strip()
    except Exception as e:
        print(f"Ошибка при запросе для температуры {label}: {e}")
        answer = "[Ошибка получения ответа]"
        dt = time.perf_counter() - t0
    else:
        dt = time.perf_counter() - t0

    # Данные: метка, значение, промпт, ответ
    row = [label, temp, PROMPT, answer]
    rows.append(row)

    preview = answer[:80] + "..." if len(answer) > 80 else answer
    print(f"Температура: {label} ({temp}) — время: {dt:.2f} с")
    print(f"  Ответ (фрагмент): {preview}\n")

with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow([
            "Температура (метка)",
            "Значение температуры",
            "Промпт",
            "Ответ модели"
        ])
    writer.writerows(rows)

print(f"\nРезультаты CSV сохранены в: {os.path.abspath(csv_path)}")
