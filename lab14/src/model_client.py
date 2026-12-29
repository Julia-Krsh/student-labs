import json
import time
import urllib.request
import urllib.error


class ModelError(Exception):
    pass


class OllamaClient:
    def __init__(self, base_url: str, model_id: str, timeout_s: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout_s = timeout_s

    def chat(self, system: str, user: str) -> tuple:
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ModelError("Ollama недоступна или не ответила в срок: {}".format(e))
        except Exception as e:
            raise ModelError("Ошибка запроса к модели: {}".format(e))
        latency = time.time() - t0
        content = (data.get("message") or {}).get("content", "")
        if not content:
            raise ModelError("Пустой ответ модели")
        return content, latency
