import json
import os
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("OLLAMA_URL")
MODEL_NAME = os.getenv("EMBEDDING_MODEL")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "corpus.jsonl")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embed_texts(texts):
    vecs = []
    for text in texts:
        resp = requests.post(
            BASE_URL,
            headers={"Content-Type": "application/json"},
            json={"model": MODEL_NAME, "input": [text]},
        )
        resp.raise_for_status()
        vecs.append(resp.json()["embeddings"][0])
    emb = np.array(vecs, dtype="float32")
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb


def build_chunks(corpus, chunk_size, overlap):
    chunks = []
    i = 0
    while i < len(corpus):
        doc_ids, sources, texts = [], [], []
        size, j = 0, i
        while j < len(corpus) and size < chunk_size:
            texts.append(corpus[j]["text"])
            doc_ids.append(corpus[j]["id"])
            sources.append(corpus[j]["source"])
            size += len(corpus[j]["text"])
            j += 1
        chunks.append({
            "chunk_id": f"c{len(chunks) + 1:03d}",
            "text": "\n".join(texts),
            "doc_ids": doc_ids,
            "sources": sources,
            "categories": sorted({corpus[m]["category"] for m in range(i, j)}),
            "chunk_size": size,
        })
        if overlap > 0 and j < len(corpus):
            back, acc = 0, 0
            while j - 1 - back > i and acc < overlap:
                acc += len(corpus[j - 1 - back]["text"])
                back += 1
            i = max(i + 1, j - back)
        else:
            i = j
    return chunks


def build_index(chunk_size, overlap):
    corpus = load_corpus()
    chunks = build_chunks(corpus, chunk_size, overlap)
    emb = embed_texts([c["text"] for c in chunks])

    with open(os.path.join(DATA_DIR, f"chunks_{chunk_size}_{overlap}.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(os.path.join(DATA_DIR, f"emb_{chunk_size}_{overlap}.npy"), emb)

    print(f"chunk_size={chunk_size} overlap={overlap}: {len(chunks)} блоков из {len(corpus)} регламентов")
    return chunks, emb


if __name__ == "__main__":
    for size in (300, 600, 1200):   # Шаг 3: размер фрагмента
        build_index(size, 100)
    build_index(600, 0)             # Шаг 4: перекрытие
    build_index(600, 200)
