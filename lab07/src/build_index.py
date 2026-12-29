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
EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "data", "doc_embeddings.npy")


def load_corpus(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ollama_embed(texts: list[str]) -> np.ndarray:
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


def main():
    docs = load_corpus(CORPUS_PATH)
    print(f"Загружено документов: {len(docs)}")

    t0 = time.time()
    emb = ollama_embed([d["text"] for d in docs])
    elapsed = time.time() - t0

    print(f"Модель: {MODEL_NAME}")
    print(f"Размерность: {emb.shape[1]}")
    print(f"Время построения индекса: {elapsed:.2f} с")
    print(f"Норма (первый вектор): {np.linalg.norm(emb[0]):.4f}")

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    np.save(EMBEDDINGS_PATH, emb)
    print(f"Эмбеддинги сохранены в {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()