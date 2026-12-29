import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from search import load_data, embed_query

_docs = None
_emb = None


def _load():
    global _docs, _emb
    if _docs is None:
        _docs, _emb = load_data()
    return _docs, _emb


def retrieve(query, k=4):
    docs, emb = _load()

    # кодируем запрос и нормализуем — тогда score = честный косинус
    q = embed_query(query)
    q = q / max(float(np.linalg.norm(q)), 1e-12)

    scores = emb @ q
    order = np.argsort(scores)[::-1][:k]

    results = []
    for rank, idx in enumerate(order, start=1):
        doc = docs[idx]
        results.append({
            "rank": rank,
            "chunk_id": doc["id"],
            "text": doc["text"],
            "source": doc["source"],
            "category": doc["category"],
            "access_level": doc["access_level"],
            "score": float(scores[idx]),
        })
    return results


if __name__ == "__main__":
    for r in retrieve("что делать при компрометации учётной записи", k=3):
        print(f"[S{r['rank']}] {r['chunk_id']} score={r['score']:.3f} source={r['source']}")
        print(f"    {r['text']}")