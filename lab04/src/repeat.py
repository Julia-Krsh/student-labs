import time
from pathlib import Path
import pandas as pd

from main import MODELS, RESULTS_DIR, run_one

HARD_IDS = [15, 17, 25, 27, 30]
N_ATTEMPTS = 3
DATA_DIR = RESULTS_DIR.parent / "data"


def run_one_row(model_key: str, row: dict) -> dict:
    """Одиночный прогон одного теста: возвращает строку с результатом."""
    import re
    import json
    import lmstudio as lms
    from main import SYSTEM_PROMPT, GEN_CONFIG, extract_json

    with lms.Client() as client:
        model = client.llm.model(MODELS[model_key])
        prompt = f"{SYSTEM_PROMPT}\n\nСобытие: {row['input']}"

        t0 = time.perf_counter()
        result = model.respond(prompt, config=GEN_CONFIG)
        latency = time.perf_counter() - t0

        raw = (result.content or "").strip()
        parsed = extract_json(raw)
        pred = parsed.get("label", "parse_error") if parsed else "parse_error"

        try:
            model.unload()
        except Exception:
            pass

    return {
        "id": row["id"],
        "predicted": pred,
        "latency_s": round(latency, 3),
    }


def main():
    tests = pd.read_csv(DATA_DIR / "tests.csv")

    rows = []
    for key, tag in [("A", "A"), ("B", "B")]:
        print(f"\n=== Модель {tag}: {MODELS[key]} ===")
        for mid in HARD_IDS:
            row = tests[tests["id"] == mid].iloc[0].to_dict()
            for attempt in range(1, N_ATTEMPTS + 1):
                r = run_one_row(key, row)
                r["model"] = tag
                r["attempt"] = attempt
                rows.append(r)
                print(f"[{tag}] id={mid} попытка {attempt} → {r['predicted']} ({r['latency_s']}s)")

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "reruns.csv"
    df.to_csv(out, index=False)
    print("\nСохранено:", out)

    print(df[["model", "id", "predicted", "latency_s", "attempt"]]
          .to_string(index=False))

    stab = df.groupby(["model", "id"])["predicted"].nunique()
    print("\nПримеров с расхождением классов:", int((stab > 1).sum()),
          "из", len(stab))


if __name__ == "__main__":
    main()
