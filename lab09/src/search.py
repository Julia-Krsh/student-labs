import json
import os
import numpy as np
import requests
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

BASE_URL = os.getenv("OLLAMA_URL")
MODEL_NAME = os.getenv("EMBEDDING_MODEL")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "corpus.jsonl")
EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "data", "doc_embeddings.npy")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_data():
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    emb = np.load(EMBEDDINGS_PATH)
    return docs, emb


def load_chunks(chunk_size, overlap):
    with open(os.path.join(DATA_DIR, f"chunks_{chunk_size}_{overlap}.jsonl"), encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    emb = np.load(os.path.join(DATA_DIR, f"emb_{chunk_size}_{overlap}.npy"))
    return chunks, emb


def embed_query(query: str) -> np.ndarray:
    resp = requests.post(
        BASE_URL,
        json={"model": MODEL_NAME, "input": [query]},
        headers={"Content-Type": "application/json"},
    )
    resp.raise_for_status()
    return np.array(resp.json()["embeddings"][0], dtype="float32")


def semantic_search(query: str, docs, doc_emb, k: int = 5):
    q = embed_query(query)
    scores = doc_emb @ q
    order = np.argsort(scores)[::-1][:k]
    return [
        (docs[i]["id"], float(scores[i]), docs[i]["text"][:120])
        for i in order
    ]


def build_tfidf(docs):
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([d["text"] for d in docs])
    return vectorizer, matrix


def tfidf_search(query, docs, vectorizer, tfidf_matrix, k=5):
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    order = np.argsort(scores)[::-1][:k]
    return [
        (docs[i]["id"], float(scores[i]), docs[i]["text"][:120])
        for i in order
        if scores[i] > 0
    ]

def tfidf_search_chunks(query, items, k):
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([it["text"] for it in items])
    scores = cosine_similarity(vectorizer.transform([query]), matrix).flatten()
    order = np.argsort(scores)[::-1]
    keep = [int(i) for i in order if scores[i] > 0][:k]
    return keep, [float(scores[i]) for i in keep]


def rrf_fuse(dense_order, lex_order, c=60):
    scores = {}
    for rank, idx in enumerate(dense_order, 1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (c + rank)
    for rank, idx in enumerate(lex_order, 1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (c + rank)
    fused_order = sorted(scores, key=lambda x: -scores[x])
    return fused_order, scores


def hybrid_search_chunks(query, items, emb, q, k):
    dense_scores = emb @ q
    dense_order = [int(i) for i in np.argsort(dense_scores)[::-1][:len(items)]]
    lex_order, _ = tfidf_search_chunks(query, items, len(items))
    fused_order, fused_scores = rrf_fuse(dense_order, lex_order)
    top = fused_order[:k]
    return top, [float(fused_scores[i]) for i in top]


if __name__ == "__main__":
    docs, doc_emb = load_data()
    query = "что делать если украли пароль"
    results = semantic_search(query, docs, doc_emb, k=5)

    print(f"Запрос: {query}\n")
    for rank, (doc_id, score, preview) in enumerate(results, 1):
        print(f"{rank}. [{doc_id}] score={score:.4f} | {preview}")
