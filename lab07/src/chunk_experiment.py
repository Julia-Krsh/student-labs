import json
import os
import time

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OLLAMA_API_KEY")
BASE_URL = os.getenv("OLLAMA_URL")
MODEL_NAME = os.getenv("EMBEDDING_MODEL")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "corpus.jsonl")
QUERIES_PATH = os.path.join(PROJECT_ROOT, "data", "queries.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def load_corpus():
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_queries():
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ollama_embed(texts):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    resp = requests.post(
        BASE_URL,
        json={"model": MODEL_NAME, "input": texts},
        headers=headers,
    )
    resp.raise_for_status()
    return np.array(resp.json()["embeddings"], dtype="float32")


def build_long_docs(docs):
    by_cat = {}
    for d in docs:
        by_cat.setdefault(d["category"], []).append(d)

    long_docs = []
    for cat, items in by_cat.items():
        parts = []
        spans = []
        pos = 0
        for d in items:
            piece = d["text"] + " "
            spans.append((pos, pos + len(piece), d["id"]))
            parts.append(piece)
            pos += len(piece)
        long_docs.append({
            "id": f"long_{cat}",
            "text": "".join(parts),
            "category": cat,
            "spans": spans,
        })
    return long_docs


def chunk_text(text, spans, chunk_size, overlap):
    chunks = []
    n = len(text)
    step = max(chunk_size - overlap, 1)
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        doc_ids = [did for s, e, did in spans if s < end and e > start]
        chunks.append({
            "text": text[start:end],
            "doc_ids": doc_ids,
        })
        if end >= n:
            break
        start += step
    return chunks


def make_chunks(long_docs, chunk_size, overlap):
    chunks = []
    for d in long_docs:
        parts = chunk_text(d["text"], d["spans"], chunk_size, overlap)
        for i, part in enumerate(parts):
            chunks.append({
                "id": f"{d['id']}_c{i}",
                "text": part["text"],
                "category": d["category"],
                "doc_ids": part["doc_ids"],
            })
    return chunks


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


def embed_query(query):
    return ollama_embed([query])[0]


def evaluate_scheme(chunks, queries, k=3):
    t0 = time.time()
    emb = ollama_embed([c["text"] for c in chunks])
    build_time = time.time() - t0

    p_list, r_list, mrr_list, lat_list = [], [], [], []

    for q in queries:
        t0 = time.perf_counter()
        q_vec = embed_query(q["query"])
        scores = emb @ q_vec
        lat_ms = (time.perf_counter() - t0) * 1000.0

        order = np.argsort(scores)[::-1][:k]
        retrieved = [chunks[i]["id"] for i in order]

        relevant = {
            c["id"] for c in chunks
            if set(c["doc_ids"]) & set(q["relevant"])
        }

        p_list.append(precision_at_k(retrieved, relevant, k))
        r_list.append(recall_at_k(retrieved, relevant, k))
        mrr_list.append(mrr_single(retrieved, relevant))
        lat_list.append(lat_ms)

    return {
        "n_chunks": len(chunks),
        "build_time_s": round(build_time, 2),
        "precision@3": float(np.mean(p_list)),
        "recall@3": float(np.mean(r_list)),
        "mrr": float(np.mean(mrr_list)),
        "avg_latency_ms": round(float(np.mean(lat_list)), 2),
    }


def main():
    docs = load_corpus()
    queries = load_queries()
    long_docs = build_long_docs(docs)

    print(f"Длинных документов: {len(long_docs)}")
    for d in long_docs:
        print(f"  {d['id']}: {len(d['text'])} символов, "
              f"doc_ids={[did for _, _, did in d['spans']]}")

    _ = ollama_embed(["прогрев"])

    schemes = {
        "A_400_50": (400, 50),
        "B_1000_100": (1000, 100),
    }

    results = {}
    for name, (size, overlap) in schemes.items():
        chunks = make_chunks(long_docs, size, overlap)
        print(f"\nСхема {name}: фрагментов {len(chunks)}")
        results[name] = evaluate_scheme(chunks, queries)
        print(json.dumps(results[name], ensure_ascii=False, indent=2))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "chunk_experiment.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== Сводка ===")
    print(f"{'Схема':<14} {'Чанков':>7} {'P@3':>8} {'R@3':>8} {'MRR':>8} {'build, с':>10} {'lat, мс':>10}")
    for name, r in results.items():
        print(f"{name:<14} {r['n_chunks']:>7} {r['precision@3']:>8.3f} "
              f"{r['recall@3']:>8.3f} {r['mrr']:>8.3f} "
              f"{r['build_time_s']:>10.2f} {r['avg_latency_ms']:>10.1f}")


if __name__ == "__main__":
    main()