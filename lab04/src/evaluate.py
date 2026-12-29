import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"


def compute_metrics(df: pd.DataFrame) -> dict:
    y_true = df["expected"]
    y_pred = df["predicted"]
    valid = df[df["format_ok"]]

    # бинарные метрики по классу suspicious (normal = негативный класс)
    tp = int(((valid["predicted"] == "suspicious") & (valid["expected"] == "suspicious")).sum())
    fp = int(((valid["predicted"] == "suspicious") & (valid["expected"] == "normal")).sum())
    fn = int(((valid["predicted"] == "normal") & (valid["expected"] == "suspicious")).sum())
    tn = int(((valid["predicted"] == "normal") & (valid["expected"] == "normal")).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(valid) if len(valid) else 0.0

    out = {
        "n_total": len(df),
        "n_parsed": len(valid),
        "format_ok_rate": len(valid) / len(df) if len(df) else 0.0,
        "accuracy": accuracy,
        "precision_suspicious": precision,
        "recall_suspicious": recall,
        "f1_suspicious": f1,
        "mean_latency_s": df["latency_s"].mean(),
        "mean_output_tokens": df["output_tokens"].mean() if df["output_tokens"].notna().any() else None,
    }
    return out


def per_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[df["format_ok"]]
    rows = []
    for diff, g in valid.groupby("difficulty"):
        acc = (g["predicted"] == g["expected"]).mean()
        rows.append({"difficulty": diff, "n": len(g), "accuracy": round(acc, 3)})
    return pd.DataFrame(rows)


def main():
    dfs = {}
    summary = []
    for key in ["a", "b"]:
        path = RESULTS_DIR / f"results_model_{key}.csv"
        df = pd.read_csv(path)
        dfs[key] = df

        m = compute_metrics(df)
        m["model"] = key.upper()
        summary.append(m)

        print(f"\n=== Модель {key.upper()} ===")
        print(f"Формат OK: {m['format_ok_rate']:.0%} ({m['n_parsed']}/{m['n_total']})")
        print(f"Accuracy:  {m['accuracy']:.3f}")
        print(f"Precision (suspicious): {m['precision_suspicious']:.3f}")
        print(f"Recall (suspicious):    {m['recall_suspicious']:.3f}")
        print(f"F1 (suspicious):        {m['f1_suspicious']:.3f}")
        print(f"Средняя latency: {m['mean_latency_s']:.1f}s")

        pd_df = per_difficulty(df)
        print("По сложности:")
        print(pd_df.to_string(index=False))

        # ошибки по классам
        errors = df[(df["format_ok"]) & (df["predicted"] != df["expected"])]
        fp_ids = errors[errors["predicted"] == "suspicious"]["id"].tolist()
        fn_ids = errors[errors["predicted"] == "normal"]["id"].tolist()
        print(f"FP (normal→suspicious): {fp_ids}")
        print(f"FN (suspicious→normal): {fn_ids}")

    sm = pd.DataFrame(summary)
    sm.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print("\nСводка сохранена:", RESULTS_DIR / "summary.csv")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
