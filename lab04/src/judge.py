import os
import re
import json
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# LM Studio поднимает OpenAI-совместимый сервер на localhost:1234
API_KEY = os.getenv("API_KEY", "lm-studio")          # ключ не нужен, но полю нужно значение
BASE_URL = os.getenv("BASE_URL", "http://localhost:1234/v1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL")

if not JUDGE_MODEL:
    raise SystemExit("Не задан JUDGE_MODEL в .env")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

JUDGE_PROMPT = """Ты независимый оценщик. Оцени ответ ассистента только по данным задачи.
Не учитывай красоту формулировок, если это не входит в критерии.
Критерии (0–2): factual_correctness, completeness, instruction_following, relevance.
Верни только JSON вида:
{"factual_correctness": 0, "completeness": 0, "instruction_following": 0,
 "relevance": 0, "justification": "краткое основание каждой оценки"}"""

N_JUDGED = 10  # сколько ответов каждой модели оценивать (можно поднять до 30)
JUDGE_MAX_TOKENS = 1500  # с запасом: у reasoning-моделей рассуждения тоже тратят токены


def judge_answer(event_text: str, model_answer: str) -> dict:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content":
                f"Задача: {event_text}\n\nОтвет модели:\n{model_answer}"},
        ],
        temperature=0,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    msg = resp.choices[0].message
    raw = (msg.content or "").strip()
    # у reasoning-моделей LM Studio рассуждения лежат отдельно, ответ — в content
    if not raw:
        raw = (getattr(msg, "reasoning_content", "") or "").strip()

    try:
        return json.loads(raw)
    except Exception:
        # финальный ответ обычно в конце — берём последний JSON-объект
        m = re.findall(r"\{[^{}]*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m[-1])
            except Exception:
                pass
        return {"error": "judge не вернул валидный JSON", "raw": raw[:200]}


def main():
    tests = pd.read_csv(DATA_DIR / "tests.csv")

    for name in ("results_model_a", "results_model_b"):
        results = pd.read_csv(RESULTS_DIR / f"{name}.csv")
        scores = []
        for _, r in results.head(N_JUDGED).iterrows():
            ev = tests.loc[tests["id"] == r["id"], "input"].iloc[0]
            j = judge_answer(ev, r["raw"])
            scores.append({"id": r["id"], **j})
            print(f"[{name}] id={r['id']} → {'ошибка' if 'error' in j else 'оценен'}")

        out = pd.DataFrame(scores)
        out_path = RESULTS_DIR / f"judge_{name}.csv"
        out.to_csv(out_path, index=False)
        print(f"\n=== {name} ===")
        print(out.to_string(index=False))
        print("Сохранено:", out_path)


if __name__ == "__main__":
    main()


