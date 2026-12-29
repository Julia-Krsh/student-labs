import os
import json
import csv
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_PATH = os.path.join(RESULTS_DIR, "results.csv")
TESTS_PATH = os.path.join(BASE_DIR, "data", "tests.json")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or None,
)
MODEL = os.getenv("LLM_MODEL")


def ask(system_prompt: str, user_prompt: str) -> tuple[str, float]:
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    elapsed = time.perf_counter() - started
    return response.choices.message.content, elapsed


def load_prompts():
    prompts = {}
    for version in ["v1", "v2", "v3"]:
        path = os.path.join(PROMPTS_DIR, f"prompt_{version}.txt")
        with open(path, "r", encoding="utf-8") as f:
            prompts[version] = f.read()
    return prompts


def load_tests():
    with open(TESTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    prompts = load_prompts()
    tests = load_tests()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    file_exists = os.path.exists(RESULTS_PATH) and os.path.getsize(RESULTS_PATH) > 0

    with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")

        if not file_exists:
            writer.writerow(["test_id", "version", "input", "response", "time_sec"])

        for version, system_prompt in prompts.items():
            print(f"\nПромпт {version}")
            for test in tests:
                user_prompt = test["input"]

                try:
                    response, elapsed = ask(system_prompt, user_prompt)
                except Exception as e:
                    response = f"ERROR: {e}"
                    elapsed = 0.0

                print(f"[{test['id']}] {response[:80]}... ({elapsed:.2f} с)")

                writer.writerow([
                    test["id"],
                    version,
                    test["input"],
                    response,
                    f"{elapsed:.2f}",
                ])

                time.sleep(0.5)

    print(f"\nРезультаты записаны в {RESULTS_PATH}")
