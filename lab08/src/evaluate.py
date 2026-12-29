import json
import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_PATH = os.path.join(PROJECT_ROOT, "results", "runs.jsonl")
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "data", "questions.jsonl")
SUMMARY_PATH = os.path.join(PROJECT_ROOT, "results", "summary.csv")
REVIEW_PATH = os.path.join(PROJECT_ROOT, "results", "answers_for_review.csv")


def recall_at_k(retrieved_ids, expected, k):
    top = retrieved_ids[:k]
    if not expected:
        return None
    return sum(1 for e in expected if e in top) / len(expected)


def mrr_single(retrieved_ids, expected):
    for rank, cid in enumerate(retrieved_ids, 1):
        if cid in expected:
            return 1.0 / rank
    return 0.0


def main():
    questions = {q["id"]: q for q in
                 (json.loads(l) for l in open(QUESTIONS_PATH, encoding="utf-8") if l.strip())}
    runs = [json.loads(l) for l in open(RUNS_PATH, encoding="utf-8") if l.strip()]

    by_k = {}
    for r in runs:
        by_k.setdefault(r["k"], []).append(r)

    summary = []
    for k in sorted(by_k):
        rs = by_k[k]
        recall_vals, mrr_vals, lat_vals = [], [], []
        for r in rs:
            q = questions[r["qid"]]
            expected = q.get("expected_sources", [])
            if q.get("has_answer") and expected:
                retrieved_ids = [x["chunk_id"] for x in r["retrieved"][:k]]
                rec = recall_at_k(retrieved_ids, expected, k)
                if rec is not None:
                    recall_vals.append(rec)
                mrr_vals.append(mrr_single(retrieved_ids, expected))
            lat_vals.append(r["latency_s"])
        summary.append({
            "k": k,
            "Recall@k": round(sum(recall_vals) / len(recall_vals), 4) if recall_vals else None,
            "MRR": round(sum(mrr_vals) / len(mrr_vals), 4) if mrr_vals else None,
            "avg_latency_s": round(sum(lat_vals) / len(lat_vals), 2),
            "n_runs": len(rs),
        })

    pd.DataFrame(summary).to_csv(SUMMARY_PATH, index=False, encoding="utf-8")
    print("=== Сводка по k ===")
    print(pd.DataFrame(summary).to_string(index=False))


    rows = []
    for r in runs:
        q = questions[r["qid"]]
        rows.append({
            "qid": r["qid"],
            "type": q["type"],
            "has_answer": q["has_answer"],
            "k": r["k"],
            "question": r["question"],
            "expected_sources": ", ".join(q.get("expected_sources", [])),
            "retrieved_top": ", ".join(x["chunk_id"] for x in r["retrieved"][:r["k"]]),
            "answer": r["answer"],
            "latency_s": r["latency_s"],
            "Оценка (0-10)": "",
            "Комментарий": "",
        })
    pd.DataFrame(rows).to_csv(REVIEW_PATH, index=False, encoding="utf-8")
    print(f"\nДля ручной оценки: {REVIEW_PATH}")


if __name__ == "__main__":
    main()