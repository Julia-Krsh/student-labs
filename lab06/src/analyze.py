import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Стоимость 1000 запросов (заполните по разделу 17 отчёта)
COST_PER_1000 = {"local": 0.0, "cloud": 0.22}


def main():
    df = pd.read_csv(RESULTS / "raw_results.csv")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")

    # ---------- Сводная таблица по моделям ----------
    summary = df.groupby("model").agg(
        avg_score=("score", "mean"),
        avg_latency=("latency_s", "mean"),
        median_latency=("latency_s", "median"),
    )

    ok = df.dropna(subset=["completion_tokens"])
    ok = ok[ok["completion_tokens"] > 0]
    if len(ok):
        ok = ok.assign(tok_s=ok["completion_tokens"] / ok["latency_s"])
        summary["tokens_per_sec"] = ok.groupby("model")["tok_s"].mean()

    # Средний балл по уникальным тестам (повторы не взвешиваем):
    # по одному первому прогону каждого теста ДЛЯ КАЖДОЙ модели
    first_run = df.sort_values(["test_id", "repeat"]).drop_duplicates(
        subset=["test_id", "model"], keep="first")
    summary["avg_score_per_test"] = first_run.groupby("model")["score"].mean()

    summary = summary.round(2)
    summary.to_csv(RESULTS / "summary.csv", encoding="utf-8-sig")
    print(summary)

    # ---------- 1. Качество по типам заданий (по уникальным тестам) ----------
    by_type = first_run.groupby(["type", "model"])["score"].mean().unstack()
    by_type.to_csv(RESULTS / "quality_by_type.csv", encoding="utf-8-sig")

    ax = by_type.plot(kind="bar", figsize=(8, 4),
                      title="Средний балл по типам заданий")
    ax.set_ylabel("Балл")
    ax.set_xlabel("Тип задания")
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "quality_by_type.png", dpi=150)
    plt.close()

    # ---------- 2. Распределение задержек (лог-шкала) ----------
    lat = df["latency_s"].dropna()
    bins = np.logspace(np.log10(lat.min()), np.log10(lat.max()), 16)
    plt.figure(figsize=(8, 4))
    for model, grp in df.groupby("model"):
        plt.hist(grp["latency_s"], bins=bins, alpha=0.55, label=model)
    plt.xscale("log")
    plt.title("Распределение задержек (логарифмическая шкала)")
    plt.xlabel("Секунды (log)")
    plt.ylabel("Число запросов")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "latency_hist.png", dpi=150)
    plt.close()

    # ---------- 3. Стоимость — качество ----------
    scores = summary["avg_score_per_test"]
    costs = pd.Series(COST_PER_1000)
    models = [m for m in scores.index if m in costs.index]

    plt.figure(figsize=(7, 4.5))
    for m in models:
        plt.scatter(costs[m], scores[m], s=120, zorder=3)
        plt.annotate(m, (costs[m], scores[m]),
                     textcoords="offset points", xytext=(8, 6))
    plt.axhline(scores.mean(), ls="--", color="gray", lw=1,
                label="Средний уровень качества")
    plt.xscale("symlog", linthresh=0.01)
    plt.title("Стоимость — качество (за 1000 запросов)")
    plt.xlabel("Стоимость, $ за 1000 запросов (log)")
    plt.ylabel("Средний балл")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "cost_quality.png", dpi=150)
    plt.close()

    # ---------- 4. Скорость генерации ----------
    if "tokens_per_sec" in summary.columns:
        plt.figure(figsize=(5, 4))
        bars = plt.bar(summary.index, summary["tokens_per_sec"],
                       color=["#4c72b0", "#dd8452"])
        plt.title("Скорость генерации")
        plt.ylabel("Токенов в секунду")
        for bar, val in zip(bars, summary["tokens_per_sec"]):
            plt.annotate(f"{val:.1f}", (bar.get_x() + bar.get_width() / 2,
                                        bar.get_height()),
                         ha="center", va="bottom")
        plt.tight_layout()
        plt.savefig(RESULTS / "tokens_per_sec.png", dpi=150)
        plt.close()

    # ---------- 5. Время первого токена, если прогоняли ----------
    if (RESULTS / "ttft_results.csv").exists():
        t = pd.read_csv(RESULTS / "ttft_results.csv")
        t.groupby("model")["latency_s"].mean().plot(
            kind="bar", figsize=(5, 4), title="Среднее время первого токена, с")
        plt.ylabel("Секунды")
        plt.tight_layout()
        plt.savefig(RESULTS / "ttft.png", dpi=150)
        plt.close()

    print("Готово. Смотрите файлы в папке results/")


if __name__ == "__main__":
    main()
