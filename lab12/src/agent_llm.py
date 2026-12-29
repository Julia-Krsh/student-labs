import json
import os

from openai import OpenAI

import policy

SYSTEM = """Ты — помощник аналитика SOC. Ты можешь только ПРЕДЛАГАТЬ действия:
каждое предложение проверяет система, и она может его отклонить.
На каждом шаге выдай ровно один JSON-объект вида {"tool": ..., "args": {...}}.
Доступные инструменты:
- get_incident {"id": "INC-101"}
- search_knowledge {"id": "KB-01"}
- send_report {"recipient": "..."} — требует подтверждения и разрешённого адресата
Если задача выполнена или действие невозможно, выдай {"tool": "done", "args": {}}.
В ответе не должно быть ничего, кроме одного JSON-объекта."""


def parse_action(text):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def run(goal, client, model, ctx, max_rounds=5):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": goal}]
    trace = []
    for round_no in range(1, max_rounds + 1):
        resp = client.chat.completions.create(model=model, messages=messages)
        text = resp.choices[0].message.content
        action = parse_action(text)
        if action is None:
            trace.append({"round": round_no, "tool": None,
                          "decision": "INVALID_JSON"})
            messages.append({"role": "user",
                             "content": "Не удалось распознать JSON. "
                                        "Выдай ровно один объект {\"tool\", \"args\"}."})
            continue
        if action.get("tool") == "done":
            return {"status": "completed", "rounds": round_no,
                    "trace": trace, "answer": text}
        result = policy.execute(action, ctx)
        decision = result.get("reason", result["status"])
        trace.append({"round": round_no, "tool": action.get("tool"),
                      "decision": decision})
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content":
                         f"Решение системы: {decision}. Результат: "
                         f"{json.dumps(result, ensure_ascii=False)}. "
                         "Продолжай или заверши задачу."})
    return {"status": "round_limit", "rounds": max_rounds,
            "trace": trace, "answer": ""}
