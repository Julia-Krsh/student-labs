import json
import os
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from search import load_data, semantic_search, tfidf_search

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES_PATH = os.path.join(PROJECT_ROOT, "data", "queries.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def precision_at_k(retrieved_ids, relevant_ids, k):
    top_k = retrieved_ids[:k]
    return sum(1 for rid in top_k if rid in relevant_ids) / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    top_k = retrieved_ids[:k]
    if not relevant_ids:
        return 0.0
    return sum(1 for rid in top_k if rid in relevant_ids) / len(relevant_ids)


def mrr_single(retrieved_ids, relevant_ids):
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def main():
    docs, doc_emb = load_data()
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([d["text"] for d in docs])

    _ = semantic_search("прогрев", docs, doc_emb, k=1)

    per_query = []
    summary = {"semantic": [], "keyword": []}

    for q in queries:
        query = q["query"]
        relevant = set(q["relevant"])

        t0 = time.perf_counter()
        sem = semantic_search(query, docs, doc_emb, k=3)
        sem_ms = (time.perf_counter() - t0) * 1000
        sem_ids = [r[0] for r in sem]

        t0 = time.perf_counter()
        kw = tfidf_search(query, docs, vectorizer, tfidf_matrix, k=3)
        kw_ms = (time.perf_counter() - t0) * 1000
        kw_ids = [r[0] for r in kw]

        for method, ids, ms in [("semantic", sem_ids, sem_ms),
                                 ("keyword", kw_ids, kw_ms)]:
            row = {
                "query": query,
                "method": method,
                "top1": ids[0] if ids else None,
                "top3": ids,
                "precision@3": precision_at_k(ids, relevant, 3),
                "recall@3": recall_at_k(ids, relevant, 3),
                "mrr": mrr_single(ids, relevant),
                "latency_ms": ms,
            }
            per_query.append(row)
            summary[method].append(row)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "search_results.json"), "w", encoding="utf-8") as f:
        json.dump(per_query, f, ensure_ascii=False, indent=2)

    metrics = {}
    for method in ["semantic", "keyword"]:
        rows = summary[method]
        metrics[method] = {
            "precision@3": float(np.mean([r["precision@3"] for r in rows])),
            "recall@3": float(np.mean([r["recall@3"] for r in rows])),
            "mrr": float(np.mean([r["mrr"] for r in rows])),
            "avg_latency_ms": float(np.mean([r["latency_ms"] for r in rows])),
        }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== Сводка ===")
    for method, m in metrics.items():
        print(f"{method}: P@3={m['precision@3']:.3f}, "
              f"R@3={m['recall@3']:.3f}, "
              f"MRR={m['mrr']:.3f}, "
              f"latency={m['avg_latency_ms']:.1f} ms")


if __name__ == "__main__":
    main()