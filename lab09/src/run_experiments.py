import json
import os

from rag import rag_answer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "data", "questions.jsonl")
RUNS_PATH = os.path.join(PROJECT_ROOT, "results", "runs.jsonl")

CONFIGS = [
    ("cs300",    300, 100, "dense",    None, 4),
    ("cs600",    600, 100, "dense",    None, 4),
    ("cs1200",  1200, 100, "dense",    None, 4),
    ("ov0",      600,   0, "dense",    None, 4),
    ("ov200",    600, 200, "dense",    None, 4),
    ("k2",         0,   0, "dense",    None, 2),
    ("k8",         0,   0, "dense",    None, 8),
    ("hybrid",   600, 100, "hybrid",   None, 4),
    ("reranked", 600, 100, "reranked",   12, 4),
    ("base",       0,   0, "dense",    None, 4),
]


def main():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(l) for l in f if l.strip()]
    print(f"Вопросов: {len(questions)}")

    done = set()
    if os.path.exists(RUNS_PATH):
        with open(RUNS_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r.get("experiment_id", "base"), r["qid"], r["k"]))

    os.makedirs(os.path.dirname(RUNS_PATH), exist_ok=True)
    with open(RUNS_PATH, "a", encoding="utf-8") as out:
        for exp_id, cs, ov, mode, cn, k in CONFIGS:
            print(f"\n=== Конфигурация {exp_id} (chunk={cs}, overlap={ov}, mode={mode}, k={k}) ===")
            for q in questions:
                if (exp_id, q["id"], k) in done:
                    print(f"  [{q['id']}] уже есть — пропускаем")
                    continue
                print(f"  [{q['id']}] {q['question'][:60]}...")
                res = rag_answer(q["question"], k=k, chunk_size=cs, overlap=ov,
                                 search_mode=mode, candidate_N=cn,
                                 experiment_id=exp_id)
                res["qid"] = q["id"]
                res["type"] = q["type"]
                out.write(json.dumps(res, ensure_ascii=False) + "\n")
                out.flush()
                print(f"    → {res['latency_s']} с | {res['answer'][:80]}...")

    print("\nВсе конфигурации выполнены.")


if __name__ == "__main__":
    main()
