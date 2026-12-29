import os
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "experiments.csv")

summary = pd.read_csv(SUMMARY_PATH)

cs = summary[summary["experiment_id"].isin(["cs300", "cs600", "cs1200", "base"])].copy()
cs["avg_chunk"] = cs["chunk_size"].replace(0, 99)  # база ~99 симв. — для сравнения на одной оси
cs = cs.sort_values("avg_chunk")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(cs["avg_chunk"], cs["Hit@k"], "o-", label="Hit@k")
ax.plot(cs["avg_chunk"], cs["Recall@k"], "^--", label="Recall@k")
ax.plot(cs["avg_chunk"], cs["MRR"], "s--", label="MRR")
for _, row in cs.iterrows():
    ax.annotate(row["experiment_id"], (row["avg_chunk"], row["Hit@k"]),
                textcoords="offset points", xytext=(0, 8))
ax.set_xlabel("Средний размер блока, символов")
ax.set_ylabel("Метрика")
ax.set_title("Качество поиска в зависимости от размера фрагмента")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(os.path.join(RESULTS_DIR, "fig_chunk_size.png"), dpi=150, bbox_inches="tight")
print("Сохранено: results/fig_chunk_size.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
labels = summary["experiment_id"].tolist()
x = range(len(labels))

ax.bar([i - 0.2 for i in x], summary["avg_latency_s"], width=0.4, label="Средняя задержка, с")
if summary["refusal_rate"].notna().any():
    ax2 = ax.twinx()
    ax2.bar([i + 0.2 for i in x], summary["refusal_rate"], width=0.4,
            label="Доля корректных отказов", color="tab:red")
    ax2.set_ylim(0, 1.2)
    ax2.set_ylabel("Доля корректных отказов")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.05, 1))

ax.set_xticks(list(x))
ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("Средняя задержка, с")
ax.set_title("Стоимость качества: задержка и надёжность отказов по конфигурациям")
ax.legend(loc="upper left")
ax.grid(alpha=0.3, axis="y")
fig.savefig(os.path.join(RESULTS_DIR, "fig_cost_quality.png"), dpi=150, bbox_inches="tight")
print("Сохранено: results/fig_cost_quality.png")
