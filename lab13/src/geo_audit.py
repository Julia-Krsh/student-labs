import csv
import sys
from collections import defaultdict
from pathlib import Path

REQUIRED = {
    "query_id", "intent", "system", "run", "status",
    "brand_mentioned", "brand_cited", "claims_true",
    "claims_false", "claims_unknown",
}


def to_int(value, label, idx):
    try:
        return int(float(value))
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Строка {idx}: {label} не число (значение: {value!r})")


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or REQUIRED - set(reader.fieldnames):
            raise ValueError("Нет столбцов: " + ", ".join(
                sorted(REQUIRED - set(reader.fieldnames or []))))
        rows = list(reader)
    if not rows:
        raise ValueError("Таблица пуста")
    for idx, row in enumerate(rows, start=2):
        if None in row:  # лишние поля: незакавыченная запятая в comment
            extra = row.pop(None)
            row["comment"] = (row.get("comment") or "") + "," + ", ".join(extra)
        for key in row:  # нормализация на месте: в Python словарное
            row[key] = (row[key] or "").strip()  # включение создало бы копию
        if row["status"] not in {"ok", "error", "unavailable"}:
            raise ValueError(f"Строка {idx}: неверный status")
        if row["status"] == "ok":
            for flag in ("brand_mentioned", "brand_cited"):
                value = to_int(row[flag], flag, idx)
                if value not in (0, 1):
                    raise ValueError(
                        f"Строка {idx}: {flag} должен быть 0 или 1 (значение: {row[flag]!r})")
                row[flag] = str(value)
            for field in ("claims_true", "claims_false", "claims_unknown"):
                row[field] = str(to_int(row[field], field, idx))
    return rows


def safe_pct(numerator, denominator):
    return round(100 * numerator / denominator, 1) if denominator else "н/д"


def calculate(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["query_id"], row["system"], row["run"])
        if key in seen:
            raise ValueError(f"Повтор уникального измерения: {key}")
        seen.add(key)
        groups[(row["system"], row["intent"])].append(row)
        groups[(row["system"], "ИТОГО")].append(row)
    result = []
    for (system, intent), block in sorted(
            groups.items(),
            key=lambda kv: (kv[0][1] == "ИТОГО", kv[0][0], kv[0][1])):
        ok = [r for r in block if r["status"] == "ok"]
        counts = {c: sum(int(r[c]) for r in ok)
                  for c in ("claims_true", "claims_false", "claims_unknown")}
        inspected = sum(counts.values())
        result.append({
            "system": system, "intent": intent,
            "attempts": len(block), "answered": len(ok),
            "completion_%": safe_pct(len(ok), len(block)),
            "mention_%": safe_pct(sum(int(r["brand_mentioned"]) for r in ok), len(ok)),
            "own_citation_%": safe_pct(sum(int(r["brand_cited"]) for r in ok), len(ok)),
            "verified_claim_%": safe_pct(counts["claims_true"], inspected),
            "false_claim_%": safe_pct(counts["claims_false"], inspected),
            "cited_not_mentioned": sum(
                1 for r in ok
                if r["brand_cited"] == "1" and r["brand_mentioned"] == "0"),
        })
    return result


INTENT_ORDER = ["информационный", "коммерческий", "новостной",
                "преференциальный", "репутационный"]
SYSTEM_COLORS = {"Поиск_A": "#1f77b4", "Поиск_B": "#d62728"}


def _num(value):
    """'44.0' -> 44.0; 'н/д' -> None (на графике — пропуск)."""
    return None if value == "н/д" else float(value)


def make_charts(summary, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib не установлен — рисунки пропущены (pip install matplotlib)")
        return

    per_intent = [r for r in summary if r["intent"] in INTENT_ORDER]
    totals = {r["system"]: r for r in summary if r["intent"] == "ИТОГО"}
    files = []

    # Рисунок 1: Mention и Own Citation по интентам (панель на систему)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (system, color) in zip(axes, SYSTEM_COLORS.items()):
        rows = sorted((r for r in per_intent if r["system"] == system),
                      key=lambda r: INTENT_ORDER.index(r["intent"]))
        x = np.arange(len(rows))
        mention = [_num(r["mention_%"]) or 0 for r in rows]
        cited = [_num(r["own_citation_%"]) or 0 for r in rows]
        ax.bar(x - 0.2, mention, 0.4, label="Mention", color=color)
        ax.bar(x + 0.2, cited, 0.4, label="Own Citation",
               color=color, alpha=0.45)
        ax.set_xticks(x, [r["intent"][:12] for r in rows], rotation=30,
                      ha="right")
        ax.set_title(system)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% ответов")
    axes[0].legend(loc="upper left")
    fig.suptitle("Упоминание бренда и собственное цитирование по интентам")
    fig.tight_layout()
    p = out_dir / "fig1_mention_citation.png"
    fig.savefig(p, dpi=200)
    files.append(p)
    plt.close(fig)

    # Рисунок 2: Verified и False по интентам
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (system, color) in zip(axes, SYSTEM_COLORS.items()):
        rows = sorted((r for r in per_intent if r["system"] == system),
                      key=lambda r: INTENT_ORDER.index(r["intent"]))
        x = np.arange(len(rows))
        verified = [_num(r["verified_claim_%"]) for r in rows]
        false = [_num(r["false_claim_%"]) for r in rows]
        ax.bar(x - 0.2, [v or 0 for v in verified], 0.4,
               label="Verified", color=color)
        ax.bar(x + 0.2, [v or 0 for v in false], 0.4,
               label="False", color=color, alpha=0.45)
        for xi, v in zip(x, verified):  # отметка «н/д» вместо нуля
            if v is None:
                ax.text(xi, 4, "н/д", ha="center", fontsize=8, color="grey")
        ax.set_xticks(x, [r["intent"][:12] for r in rows], rotation=30,
                      ha="right")
        ax.set_title(system)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% оценённых утверждений")
    axes[0].legend(loc="upper left")
    fig.suptitle("Доля верифицированных и ложных утверждений по интентам")
    fig.tight_layout()
    p = out_dir / "fig2_verified_false.png"
    fig.savefig(p, dpi=200)
    files.append(p)
    plt.close(fig)

    # Рисунок 3: кейсы «цитирован без упоминания»
    fig, ax = plt.subplots(figsize=(5, 4))
    systems = list(SYSTEM_COLORS)
    counts = [totals[s]["cited_not_mentioned"] for s in systems]
    ax.bar(systems, counts, 0.5,
           color=[SYSTEM_COLORS[s] for s in systems])
    for i, c in enumerate(counts):
        ax.text(i, c + 0.1, str(c), ha="center", fontweight="bold")
    ax.set_ylabel("Число кейсов")
    ax.set_ylim(0, max(counts) + 1.2)
    ax.set_title("«Цитирован без упоминания»")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "fig3_cited_not_mentioned.png"
    fig.savefig(p, dpi=200)
    files.append(p)
    plt.close(fig)

    for f in files:
        print(f"Рисунок записан: {f}")


def default_source():
    """results/responses.csv рядом со скриптом: lab13/src -> lab13/results."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "results" / "responses.csv"


def main():
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    else:
        src = default_source()
    if not src.exists():
        raise FileNotFoundError(
            f"Не найден входной файл: {src}\n"
            "Запустите из корня проекта либо укажите путь явно:\n"
            "  python src/geo_audit.py results/responses.csv")
    try:
        summary = calculate(read_rows(src))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    out = src.parent / "summary.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    make_charts(summary, src.parent)
    for row in summary:
        if row["intent"] == "ИТОГО":
            print(row)
    print(f"Файл {out} записан. Интерпретируйте сегменты отдельно!")


if __name__ == "__main__":
    main()
