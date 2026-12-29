import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import load_data, load_chunks, embed_query, tfidf_search_chunks, hybrid_search_chunks
from rerank import rerank_chunks

_docs = None
_emb = None
_cache = {}


def _load_base():
    global _docs, _emb
    if _docs is None:
        _docs, _emb = load_data()
    return _docs, _emb


def _get_items(chunk_size, overlap):
    if chunk_size == 0:
        return _load_base()
    key = (chunk_size, overlap)
    if key not in _cache:
        _cache[key] = load_chunks(chunk_size, overlap)
    return _cache[key]


def _format(items, order, scores):
    results = []
    for rank, idx in enumerate(order, start=1):
        it = items[idx]
        cid = it.get("chunk_id") or it.get("id", "?")
        results.append({
            "rank": rank,
            "chunk_id": cid,
            "doc_ids": it.get("doc_ids", [cid]),
            "text": it["text"],
            "source": it.get("source") or "; ".join(it.get("sources", [])),
            "score": scores[rank - 1] if scores else None,
        })
    return results


def retrieve(query, k=4, chunk_size=0, overlap=0, search_mode="dense", candidate_N=None):
    items, emb = _get_items(chunk_size, overlap)

    q = embed_query(query)
    q = q / max(float(np.linalg.norm(q)), 1e-12)

    k_search = candidate_N if (search_mode == "reranked" and candidate_N) else k

    if search_mode == "lexical":
        order, scores = tfidf_search_chunks(query, items, k_search)

    elif search_mode == "hybrid":
        order, scores = hybrid_search_chunks(query, items, emb, q, k_search)

    elif search_mode == "reranked":
        top, rel_scores, candidate_doc_ids = rerank_chunks(
            query, items, emb, q,
            candidate_N=candidate_N or 12, top_k=k,
        )
        results = _format(items, top, rel_scores)
        results[0]["first_stage_doc_ids"] = [d for ids in candidate_doc_ids for d in ids]
        return results

    else:
        all_scores = emb @ q
        order = [int(i) for i in np.argsort(all_scores)[::-1][:k_search]]
        scores = [float(all_scores[i]) for i in order]

    return _format(items, order, scores)


if __name__ == "__main__":
    for mode in ("dense", "lexical", "hybrid"):
        print(f"--- {mode} ---")
        for r in retrieve("что делать при компрометации учётной записи",
                          k=3, search_mode=mode):
            print(f"[S{r['rank']}] {r['chunk_id']} score={r['score']} source={r['source']}")
            print(f"    {r['text'][:80]}...")
