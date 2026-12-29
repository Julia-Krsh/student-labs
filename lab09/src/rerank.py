import numpy as np
from prompt import LLM_RERANK_PROMPT
from llm import llm_chat


def parse_relevance(text):
    if not text:
        return 0
    for ch in str(text):
        if ch.isdigit() and int(ch) <= 3:
            return int(ch)
    return 0


def rerank_chunks(query, items, emb, q, candidate_N=12, top_k=4):
    dense_scores = emb @ q
    order = [int(i) for i in np.argsort(dense_scores)[::-1][:candidate_N]]

    rated = []
    for idx in order:
        text = items[idx]["text"]
        raw = llm_chat([
            {"role": "system", "content": LLM_RERANK_PROMPT},
            {"role": "user",
             "content": f"ВОПРОС:\n{query}\n\nФРАГМЕНТ:\n{text}\n\nОценка (только число 0-3):"},
        ])
        rel = parse_relevance(raw)
        rated.append((idx, rel, float(dense_scores[idx])))

    rated.sort(key=lambda t: (-t[1], -t[2]))

    top = [idx for idx, _, _ in rated[:top_k]]
    scores = [rel for _, rel, _ in rated[:top_k]]
    candidate_doc_ids = [items[i].get("doc_ids", [items[i].get("id")]) for i in order]
    return top, scores, candidate_doc_ids
