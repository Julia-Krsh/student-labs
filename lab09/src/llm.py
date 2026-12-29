import os
import requests
from dotenv import load_dotenv

load_dotenv()

CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:4b")


def llm_chat(messages, temperature=0.2):
    resp = requests.post(
        CHAT_URL,
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


if __name__ == "__main__":
    print(llm_chat([{"role": "user", "content": "Ответь одним словом: привет"}]))