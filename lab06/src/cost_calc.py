import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRICE_IN = 0.80
PRICE_OUT = 4.00

def main():
    df = pd.read_csv(ROOT / "results" / "raw_results.csv")
    cloud = df[df["model"] == "cloud"]
    n_in = pd.to_numeric(cloud["prompt_tokens"], errors="coerce").fillna(0).sum()
    n_out = pd.to_numeric(cloud["completion_tokens"], errors="coerce").fillna(0).sum()
    n_requests = len(cloud)

    one_in = n_in / n_requests
    one_out = n_out / n_requests
    cost_one = one_in * PRICE_IN / 1e6 + one_out * PRICE_OUT / 1e6

    print(f"Запросов в прогоне: {n_requests}")
    print(f"Входных токенов всего: {n_in:.0f}, выходных: {n_out:.0f}")
    print(f"В среднем на запрос: {one_in:.0f} входных, {one_out:.0f} выходных")
    print(f"Стоимость одного запроса: ${cost_one:.6f}")
    print(f"Стоимость 1 000 запросов: ${cost_one * 1000:.2f}")
    print(f"Стоимость 100 000 запросов: ${cost_one * 100000:.2f}")
    for per_day in (100, 1000):
        print(f"Нагрузка {per_day} запросов/день: ${cost_one * per_day * 30:.2f} в месяц")


if __name__ == "__main__":
    main()
