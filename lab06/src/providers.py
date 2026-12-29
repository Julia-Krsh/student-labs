import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODELS = {
    "local": {
        "client": OpenAI(
            base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LOCAL_API_KEY", "local"),
        ),
        "model": os.getenv("LOCAL_MODEL", "gemma3:4b"),
    },
    "cloud": {
        "client": OpenAI(
            base_url=os.getenv("CLOUD_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.environ["CLOUD_API_KEY"],
        ),
        "model": os.getenv("CLOUD_MODEL", "openai/gpt-oss-20b"),
        # лимит вывода: OTPM бесплатного тарифа Groq — 1000 ток/мин
        "max_tokens": 800,
        # отключаем режим рассуждения (thinking)
        "extra_body": {"reasoning_effort": "none"},
    },
}

SYSTEM_PROMPT = ("Ты помощник службы информационной безопасности. "
                 "Отвечай кратко, точно и строго в заданном формате. На русском языке.")
