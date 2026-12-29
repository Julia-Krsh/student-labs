import argparse
import json
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from retrieve import retrieve
from prompt import SYSTEM_PROMPT, build_context
from llm import llm_chat

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "data", "questions.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RUNS_PATH = os.path.join(RESULTS_DIR, "runs.jsonl")


def rag_answer(question, k=4):
    t0 = time.perf_counter()
    retrieved = retrieve(question, k=k)
    context = build_context(retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
    ]
    answer = llm_chat(messages)
    latency = time.perf_counter() - t0
    return {
        "question": question,
        "k": k,
        "retrieved": retrieved,
        "context": context,
        "answer": answer,
        "latency_s": round(latency, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(l) for l in f if l.strip()]
    if args.only:
        questions = [q for q in questions if q["id"] == args.only]

    os.makedirs(RESULTS_DIR, exist_ok=True)

    done = set()
    if not args.overwrite and os.path.exists(RUNS_PATH):
        with open(RUNS_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["qid"], r["k"]))

    mode = "w" if args.overwrite else "a"
    with open(RUNS_PATH, mode, encoding="utf-8") as out:
        for q in questions:
            for k in args.k:
                if (q["id"], k) in done:
                    print(f"[{q['id']} k={k}] уже есть — пропускаем")
                    continue
                print(f"[{q['id']} k={k}] {q['question'][:60]}...")
                result = rag_answer(q["question"], k=k)
                result["qid"] = q["id"]
                result["type"] = q["type"]
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f"    → {result['latency_s']} с | ответ: {result['answer'][:90]}...")


if __name__ == "__main__":
    main()