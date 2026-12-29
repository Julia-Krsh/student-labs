import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rag import rag_answer
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "data", "questions.jsonl")
RUNS_PATH = os.path.join(PROJECT_ROOT, "results", "runs.jsonl")


def main():
    ks = [2, 4, 8]
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(l) for l in f if l.strip()]

    os.makedirs(os.path.dirname(RUNS_PATH), exist_ok=True)
    with open(RUNS_PATH, "w", encoding="utf-8") as out:
        for q in questions:
            for k in ks:
                print(f"[{q['id']} k={k}] {q['question'][:60]}...")
                res = rag_answer(q["question"], k=k)
                res["qid"] = q["id"]
                res["type"] = q["type"]
                out.write(json.dumps(res, ensure_ascii=False) + "\n")
                out.flush()
                print(f"    → {res['latency_s']} с | {res['answer'][:80]}...")


if __name__ == "__main__":
    main()