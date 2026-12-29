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


def rag_answer(question, k=4, chunk_size=0, overlap=0,
               search_mode="dense", candidate_N=None,
               experiment_id="base", prompt_version="v1"):
    t0 = time.perf_counter()

    retrieved = retrieve(question, k=k,
                         chunk_size=chunk_size, overlap=overlap,
                         search_mode=search_mode, candidate_N=candidate_N)

    context = build_context(retrieved)
    prompt_text = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]

    answer = llm_chat(messages)
    latency = time.perf_counter() - t0

    return {
        "experiment_id": experiment_id,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "search_mode": search_mode,
        "candidate_N": candidate_N,
        "embedding_model": "bge-m3 (Ollama, dim 1024, normalized)",
        "prompt_version": prompt_version,
        "question": question,
        "k": k,
        "prompt_chars": len(prompt_text),
        "retrieved": retrieved,
        "context": context,
        "answer": answer,
        "latency_s": round(latency, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[4])
    parser.add_argument("--config", nargs=5, metavar=("CHUNK", "OVERLAP", "MODE", "CAND_N", "EXP"),
                        default=[0, 0, "dense", "None", "base"],
                        help="chunk_size overlap search_mode candidate_N experiment_id")
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cs, ov, mode, cn, exp_id = args.config
    cs, ov = int(cs), int(ov)
    cn = int(cn) if cn != "None" else None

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
                done.add((r.get("experiment_id", "base"), r["qid"], r["k"]))

    with open(RUNS_PATH, "a" if not args.overwrite else "w", encoding="utf-8") as out:
        for q in questions:
            for k in args.k:
                if (exp_id, q["id"], k) in done:
                    print(f"[{exp_id} {q['id']} k={k}] уже есть — пропускаем")
                    continue
                print(f"[{exp_id} {q['id']} k={k}] {q['question'][:60]}...")
                result = rag_answer(q["question"], k=k, chunk_size=cs, overlap=ov,
                                    search_mode=mode, candidate_N=cn,
                                    experiment_id=exp_id)
                result["qid"] = q["id"]
                result["type"] = q["type"]
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f"    → {result['latency_s']} с | ответ: {result['answer'][:90]}...")


if __name__ == "__main__":
    main()
