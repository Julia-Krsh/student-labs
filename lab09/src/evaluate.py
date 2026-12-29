import json
import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_PATH = os.path.join(PROJECT_ROOT, "results", "runs.jsonl")
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "data", "questions.jsonl")
SUMMARY_PATH = os.path.join(PROJECT_ROOT, "results", "experiments.csv")
REVIEW_PATH = os.path.join(PROJECT_ROOT, "results", "answers_for_review.csv")

REJECTION_PHRASE = "недостаточно информации"


def _doc_ids_of(item):
    return set(item.get("doc_ids", [item.get("chunk_id")]))


def doc_hit_at_k(retrieved, expected_docs, k):
    found = set()
    for ch in retrieved[:k]:
        found |= _doc_ids_of(ch)
    return 1.0 if set(expected_docs) & found else 0.0


def doc_recall_at_k(retrieved, expected_docs, k):
    if not expected_docs:
        return None
    found = set()
    for ch in retrieved[:k]:
        found |= _doc_ids_of(ch)
    return len(set(expected_docs) & found) / len(expected_docs)


def doc_mrr(retrieved, expected_docs):
    for rank, ch in enumerate(retrieved, 1):
        if _doc_ids_of(ch) & set(expected_docs):
            return 1.0 / rank
    return 0.0


def unique_docs_in_topk(retrieved, k):
    found = set()
    for ch in retrieved[:k]:
        found |= _doc_ids_of(ch)
    return len(found)


def is_refusal(answer):
    return bool(answer) and REJECTION_PHRASE.lower() in answer.lower()


def main():
    questions = {q["id"]: q for q in
                 (json.loads(l) for l in open(QUESTIONS_PATH, encoding="utf-8") if l.strip())}
    runs = [json.loads(l) for l in open(RUNS_PATH, encoding="utf-8") if l.strip()]

    by_exp = {}
    for r in runs:
        by_exp.setdefault(r.get("experiment_id", "base"), []).append(r)

    summary = []
    for exp_id in sorted(by_exp):
        rs = by_exp[exp_id]
        k = rs[0]["k"]
        hit_vals, recall_vals, mrr_vals, uniq_vals = [], [], [], []
        refusal_ok, lat_vals, prompt_chars = [], [], []

        for r in rs:
            q = questions[r["qid"]]
            expected = q.get("expected_sources", [])

            if q.get("has_answer") and expected:
                hit_vals.append(doc_hit_at_k(r["retrieved"], expected, r["k"]))
                rec = doc_recall_at_k(r["retrieved"], expected, r["k"])
                if rec is not None:
                    recall_vals.append(rec)
                mrr_vals.append(doc_mrr(r["retrieved"], expected))
                uniq_vals.append(unique_docs_in_topk(r["retrieved"], r["k"]))
            else:
                refusal_ok.append(1 if is_refusal(r["answer"]) else 0)

            lat_vals.append(r["latency_s"])
            if "prompt_chars" in r:
                prompt_chars.append(r["prompt_chars"])

        summary.append({
            "experiment_id": exp_id,
            "chunk_size": rs[0].get("chunk_size"),
            "overlap": rs[0].get("overlap"),
            "search_mode": rs[0].get("search_mode"),
            "candidate_N": rs[0].get("candidate_N"),
            "k": k,
            "Hit@k": round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None,
            "Recall@k": round(sum(recall_vals) / len(recall_vals), 4) if recall_vals else None,
            "MRR": round(sum(mrr_vals) / len(mrr_vals), 4) if mrr_vals else None,
            "avg_unique_docs": round(sum(uniq_vals) / len(uniq_vals), 2) if uniq_vals else None,
            "refusal_rate": round(sum(refusal_ok) / len(refusal_ok), 4) if refusal_ok else None,
            "avg_latency_s": round(sum(lat_vals) / len(lat_vals), 2),
            "avg_prompt_chars": round(sum(prompt_chars) / len(prompt_chars)) if prompt_chars else None,
            "n_runs": len(rs),
        })

    df = pd.DataFrame(summary)
    df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8")
    print("=== Сводка по конфигурациям ===")
    print(df.to_string(index=False))

    rows = []
    for r in runs:
        q = questions[r["qid"]]
        found_docs = []
        for ch in r["retrieved"][:r["k"]]:
            found_docs.extend(ch.get("doc_ids", [ch.get("chunk_id")]))
        rows.append({
            "experiment_id": r.get("experiment_id", "base"),
            "qid": r["qid"],
            "type": q["type"],
            "has_answer": q["has_answer"],
            "k": r["k"],
            "question": r["question"],
            "expected_sources": ", ".join(q.get("expected_sources", [])),
            "expected_facts": " | ".join(q.get("expected_facts", [])),
            "retrieved_top": ", ".join(x["chunk_id"] for x in r["retrieved"][:r["k"]]),
            "found_docs": ", ".join(sorted(set(found_docs))),
            "answer": r["answer"],
            "latency_s": r["latency_s"],
            "Оценка (0-10)": "",
            "Факты подтверждены": "",
            "Комментарий": "",
        })
    pd.DataFrame(rows).to_csv(REVIEW_PATH, index=False, encoding="utf-8")
    print(f"\nДля ручной оценки: {REVIEW_PATH}")


if __name__ == "__main__":
    main()
