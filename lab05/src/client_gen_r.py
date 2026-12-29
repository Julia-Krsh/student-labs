import os
import csv
import time
import requests
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL")
URL = os.getenv("BASE_URL")

PROMPT = (
    "Перечисли ровно пять принципов информационной безопасности. "
    "Для каждого принципа приведи название и одно предложение с кратким пояснением. "
    "Ответ оформи нумерованным списком от 1 до 5, без вступлений и выводов."
)
RUNS = 5

os.makedirs("../results", exist_ok=True)
csv_path = "../results/benchmark.csv"

file_exists = os.path.isfile(csv_path)
rows = []
first_run_time = None
repeat_times = []

for i in range(1, RUNS + 1):
    payload = {"model": MODEL, "prompt": PROMPT, "stream": False}
    t0 = time.perf_counter()

    r = requests.post(URL, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    dt = time.perf_counter() - t0

    tok = data.get("eval_count", 0)
    gen_ns = data.get("eval_duration", 0)
    speed = tok / (gen_ns / 1e9) if gen_ns else 0.0

    run_type = "первый" if i == 1 else "повторный"
    rows.append([i, run_type, round(dt, 2), tok, round(speed, 2)])

    if i == 1:
        first_run_time = dt
    else:
        repeat_times.append(dt)

    print(
        f"Запуск {i} ({run_type}): {dt:.2f} с, токенов: {tok}, скорость: {speed:.2f} ток/с"
    )

# Дописываем в CSV (режим 'a'), заголовки только если файла не было
with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow([
            "№", "Первый/повторный запуск", "Время ответа, с",
            "Выходных токенов", "Токенов/с"
        ])
    writer.writerows(rows)

avg_repeat = sum(repeat_times) / len(repeat_times) if repeat_times else 0.0
diff = first_run_time - avg_repeat if first_run_time is not None else 0.0

print(f"\nПервый запуск: {first_run_time:.2f} с")
print(f"Среднее время повторных запусков: {avg_repeat:.2f} с")
print(f"Разница (первый − среднее повторных): {diff:+.2f} с")
print(f"Результаты сохранены в: {os.path.abspath(csv_path)}")
