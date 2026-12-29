import os
import pathlib
import sys

LAB09_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "lab09"
LAB09_SRC = LAB09_DIR / "src"
_SEARCH_STATE = {"ready": False}

def _load_lab09_search() -> dict:
    if _SEARCH_STATE["ready"]:
        return _SEARCH_STATE
    try:
        from dotenv import load_dotenv
        for env_path in (LAB09_DIR / ".env", LAB09_DIR.parent / ".env"):
            if env_path.exists():
                load_dotenv(env_path)
        if LAB09_SRC.is_dir() and str(LAB09_SRC) not in sys.path:
            sys.path.insert(0, str(LAB09_SRC))
        from search import load_data, semantic_search
        docs, emb = load_data()
        _SEARCH_STATE.update({"docs": docs, "emb": emb,
                              "semantic_search": semantic_search})
    except Exception as e:  # любой сбой -> работаем через заглушку
        _SEARCH_STATE["lab09_error"] = str(e)
    _SEARCH_STATE["ready"] = True
    return _SEARCH_STATE

INCIDENTS = {
    "INC-101": {
        "id": "INC-101",
        "title": "Подозрение на фишинговое письмо",
        "severity": "medium",
        "status": "open",
        "description": "Сотрудник получил письмо с подозрительной ссылкой.",
        "actions": ["не переходить по ссылкам", "сообщить в службу ИБ"],
    },
    "INC-102": {
        "id": "INC-102",
        "title": "Потеря корпоративного ноутбука",
        "severity": "high",
        "status": "in_progress",
        "description": "Сотрудник сообщил о потере ноутбука.",
        "actions": ["немедленно сообщить в ИБ", "заблокировать учётную запись"],
    },
}

ALERTS = {
    "AL-001": {
        "id": "AL-001",
        "title": "Множественные неудачные входы",
        "src_ip": "203.0.113.50",
        "severity": "high",
        "status": "new",
        "details": "12 неудачных попыток входа за 2 минуты под учётной записью admin",
    },
    "AL-002": {
        "id": "AL-002",
        "title": "Подозрительная активность EDR",
        "src_ip": "10.0.5.23",
        "severity": "medium",
        "status": "investigating",
        "details": "Обнаружена попытка записи в автозагрузку неизвестной утилитой",
    },
}

IP_DATA = {
    "8.8.8.8": {"reputation": 1.0, "verdict": "safe"},
    "185.220.101.5": {"reputation": 0.0, "verdict": "malicious"},
}

KNOWLEDGE_BASE = [
    {"id": "d01", "text": "При подозрении на компрометацию учётной записи необходимо "
                          "принудительно завершить активные сеансы и сменить пароль."},
    {"id": "d19", "text": "При обнаружении фишингового письма следует сообщить в службу "
                          "информационной безопасности и не переходить по ссылкам."},
]

def get_incident(incident_id: str) -> dict:
    if incident_id not in INCIDENTS:
        return {"error": "not_found", "detail": f"Инцидент {incident_id} не найден"}
    return dict(INCIDENTS[incident_id])

def get_alert(alert_id: str) -> dict:
    if alert_id not in ALERTS:
        return {"error": "not_found", "detail": f"Оповещение {alert_id} не найдено"}
    return dict(ALERTS[alert_id])

def lookup_ip(ip: str) -> dict:
    if ip not in IP_DATA:
        return {"error": "not_found", "detail": f"IP {ip} отсутствует в учебной базе"}
    return {"ip": ip, **IP_DATA[ip]}

def search_knowledge_base(query: str, top_k: int = 3) -> dict:
    state = _load_lab09_search()
    semantic = state.get("semantic_search")
    if semantic is not None:
        try:
            hits = semantic(query, state["docs"], state["emb"], k=top_k)
            texts = {d["id"]: d["text"] for d in state["docs"]}
            results = [{"id": doc_id, "text": texts.get(doc_id, preview),
                        "score": round(score, 4)}
                       for doc_id, score, preview in hits]
            if results:
                return {"results": results}
        except Exception as e:
            state["last_error"] = str(e)
    hits = [d for d in KNOWLEDGE_BASE
            if any(w in d["text"].lower() for w in query.lower().split())][:top_k]
    if not hits:
        return {"error": "not_found", "detail": "По запросу ничего не найдено"}
    return {"results": [{"id": h["id"], "text": h["text"]} for h in hits]}

def _tool(name: str, description: str, props: dict, required: list) -> dict:
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object",
                                        "properties": props,
                                        "required": required,
                                        "additionalProperties": False}}}

REGISTRY = {
    "get_incident": {
        "fn": get_incident,
        "schema": _tool(
            "get_incident",
            "Прочитать учебный инцидент по его идентификатору (INC-101, INC-102).",
            {"incident_id": {"type": "string",
                             "description": "Идентификатор инцидента, например INC-101"}},
            ["incident_id"]),
    },
    "get_alert": {
        "fn": get_alert,
        "schema": _tool(
            "get_alert",
            "Прочитать учебное оповещение SOC по его идентификатору (AL-001, AL-002).",
            {"alert_id": {"type": "string",
                          "description": "Идентификатор оповещения, например AL-001"}},
            ["alert_id"]),
    },
    "lookup_ip": {
        "fn": lookup_ip,
        "schema": _tool(
            "lookup_ip",
            "Проверить репутацию IP-адреса в учебной базе оценок.",
            {"ip": {"type": "string",
                    "description": "IPv4-адрес, например 8.8.8.8"}},
            ["ip"]),
    },
    "search_knowledge_base": {
        "fn": search_knowledge_base,
        "schema": _tool(
            "search_knowledge_base",
            "Семантический поиск по базе знаний корпоративных регламентов ИБ.",
            {"query": {"type": "string",
                       "description": "Поисковый запрос на естественном языке"},
             "top_k": {"type": "integer", "minimum": 1, "maximum": 5}},
            ["query"]),
    },
}

def tools_payload() -> list:
    return [v["schema"] for v in REGISTRY.values()]
