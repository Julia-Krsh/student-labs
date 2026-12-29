import argparse, csv, json
from pathlib import Path
from time import perf_counter

from providers import MODELS, SYSTEM_PROMPT
from metrics import system_snapshot

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPEAT_TESTS = {"T01", "T02", "T03", "T04", "T05"}
REPEATS = 3


def call_model(kind, prompt):
    cfg = MODELS[kind]
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    t0 = perf_counter()
    resp = cfg["client"].chat.completions.create(
        model=cfg["model"], messages=messages, temperature=0.2)
    latency = perf_counter() - t0
    usage = getattr(resp, "usage", None)
    text = resp.choices[0].message.content or ""
    return text, latency, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def call_ttft(kind, prompt):
    cfg = MODELS[kind]
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    t0 = perf_counter()
    stream = cfg["client"].chat.completions.create(
        model=cfg["model"], messages=messages, temperature=0.2, stream=True)
    for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content:
            return perf_counter() - t0
    return perf_counter() - t0


def check_answer(test, answer):
    if not answer:
        return 0
    low = answer.lower()
    chk = test["check"]
    kind = chk["kind"]
    if kind == "contains":
        return 1 if chk["value"].lower() in low else 0
    if kind == "contains_any":
        return 1 if any(v.lower() in low for v in chk["values"]) else 0
    if kind == "json_fields":
        try:
            start, end = answer.find("{"), answer.rfind("}")
            data = json.loads(answer[start:end + 1])
        except Exception:
            return 0
        hit = 0
        for key, expected in chk["fields"].items():
            got = str(data.get(key, "")).lower()
            if expected.lower() in got or got in expected.lower():
                hit += 1
        return round(hit / len(chk["fields"]) * 2, 2)
    return None  # ручная оценка по рубрике


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ttft", action="store_true",
                        help="измерять только время первого токена")
    args = parser.parse_args()

    tests = json.loads((ROOT / "data" / "test_cases.json").read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)

    out_name = "ttft_results.csv" if args.ttft else "raw_results.csv"
    fields = ["test_id", "type", "repeat", "model", "latency_s", "prompt_tokens",
              "completion_tokens", "score", "error", "answer"]
    rows = []

    for kind in ("local", "cloud"):
        print(f"\n=== Модель: {kind} ===")
        for test in tests:
            n = REPEATS if test["id"] in REPEAT_TESTS else 1
            for r in range(1, n + 1):
                row = {"test_id": test["id"], "type": test["type"],
                       "repeat": r, "model": kind}
                try:
                    if args.ttft:
                        row["latency_s"] = round(call_ttft(kind, test["prompt"]), 2)
                        row["answer"] = ""
                    else:
                        text, latency, p_tok, c_tok = call_model(kind, test["prompt"])
                        row.update(latency_s=round(latency, 2), prompt_tokens=p_tok,
                                   completion_tokens=c_tok, answer=text,
                                   score=check_answer(test, text))
                    print(f"{test['id']} (повтор {r}/{n}): ок")
                except Exception as e:
                    row.update(latency_s="", score=0, error=str(e)[:200], answer="")
                    print(f"{test['id']} (повтор {r}/{n}): ОШИБКА — {e}")
                rows.append(row)

    with open(RESULTS / out_name, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    snap = system_snapshot()
    (RESULTS / "system_snapshot.txt").write_text(
        json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово. Файл: results/{out_name}")
    print(f"Ресурсы: {snap}")


if __name__ == "__main__":
    main()
