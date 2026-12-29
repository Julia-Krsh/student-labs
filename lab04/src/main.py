import os
import re
import json
import time
import datetime
import hashlib
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
import lmstudio as lms

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"                # здесь исходные данные: tests.csv
RESULTS_DIR = BASE_DIR / "results"          # здесь результаты: CSV и config.json
DATA_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)
MODELS = {
    "A": os.getenv("MODEL_A"),
    "B": os.getenv("MODEL_B"),
}
if not all(MODELS.values()):
    raise SystemExit("Не заданы MODEL_A / MODEL_B в .env")

SYSTEM_PROMPT = (
    "Ты — аналитик информационной безопасности. "
    "Классифицируй событие как normal или suspicious. "
    "Отвечай ТОЛЬКО JSON без пояснений вне JSON: "
    '{"label":"normal|suspicious","confidence":0.0,"reason":"..."}'
)

PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]
GEN_CONFIG = {"temperature": 0.0, "maxTokens": 500}

REASONING_MARK = "__LM_STUDIO_INTERNAL_LSEP"


def extract_json(raw: str):
    """Достаёт финальный JSON из ответа модели:
    пропускает рассуждения до маркера LM Studio, ищет последний {...}."""
    text = raw.strip()
    if REASONING_MARK in text:
        text = text.split(REASONING_MARK)[-1].strip()
    # последний встреченный плоский JSON-объект и есть финальный ответ
    matches = re.findall(r"\{[^{}]*\}", text, re.DOTALL)
    for m in reversed(matches):
        try:
            return json.loads(m)
        except Exception:
            continue
    return None


def run_one(model_key: str, tests: pd.DataFrame) -> pd.DataFrame:
    model_name = MODELS[model_key]
    print(f"\n=== Модель {model_key}: {model_name} ===")

    rows = []
    with lms.Client() as client:
        model = client.llm.model(model_name)

        records = tests.to_dict("records")
        for i, r in enumerate(records):
            prompt = f"{SYSTEM_PROMPT}\n\nСобытие: {r['input']}"

            t0 = time.perf_counter()
            result = model.respond(prompt, config=GEN_CONFIG)
            latency = time.perf_counter() - t0

            raw = (result.content or "").strip()

            parsed = extract_json(raw)
            if parsed:
                pred = parsed.get("label", "parse_error")
                fmt_ok = pred in ("normal", "suspicious")
                reason = parsed.get("reason", "")
            else:
                pred, fmt_ok, reason = "parse_error", False, ""

            stats = getattr(result, "stats", None)
            in_tok = getattr(stats, "prompt_tokens_count", None) if stats else None
            out_tok = getattr(stats, "predicted_tokens_count", None) if stats else None

            rows.append({
                "id": r["id"],
                "difficulty": r["difficulty"],
                "expected": r["expected_label"],
                "predicted": pred,
                "latency_s": round(latency, 3),
                "format_ok": fmt_ok,
                "reason": reason,
                "raw": raw,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            })
            print(f"[{i + 1}/{len(records)}] id={r['id']} → {pred} ({latency:.1f}s)")

        try:
            model.unload()
        except Exception:
            pass

    return pd.DataFrame(rows)


def main():
    tests = pd.read_csv(DATA_DIR / "tests.csv")
    print("Баланс классов:", tests["expected_label"].value_counts().to_dict())
    print("Сложность:", tests["difficulty"].value_counts().to_dict())

    for key in ["A", "B"]:
        df = run_one(key, tests)
        out = RESULTS_DIR / f"results_model_{key.lower()}.csv"
        df.to_csv(out, index=False)
        print("Сохранено:", out)

    cfg_path = RESULTS_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg[f"run_both_{datetime.datetime.now().isoformat()}"] = {
        "models": MODELS,
        "prompt_version": PROMPT_VERSION,
        "params": GEN_CONFIG,
        "n_tests": len(tests),
        "date": datetime.datetime.now().isoformat(),
    }
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    print("Конфигурация сохранена:", cfg_path)


if __name__ == "__main__":
    main()



