import ipaddress
import pathlib
import sys

_LAB10_SRC = pathlib.Path(__file__).resolve().parents[2] / "lab10" / "src"
_lab10_search = None
_RAG_ERROR = None
try:
    if _LAB10_SRC.is_dir():
        sys.path.insert(0, str(_LAB10_SRC))
        from tools import search_knowledge_base as _lab10_search
except Exception as _e:
    _RAG_ERROR = f"{type(_e).__name__}: {_e}"

INCIDENTS = {
    "INC-101": {
        "id": "INC-101", "severity": "high", "ip": "203.0.113.10",
        "event": "10 неудачных входов за 2 минуты",
    },
    "INC-102": {
        "id": "INC-102", "severity": "low", "ip": "198.51.100.23",
        "event": "один неудачный вход",
    },
}

REPUTATION = {
    "203.0.113.10": "условный учебный риск: высокий",
    "198.51.100.23": "условный учебный риск: низкий",
}

KNOWLEDGE = {
    "triage": "Проверить факты, контекст и ложные срабатывания.",
    "escalation": "Высокий риск: уведомить ответственного аналитика SOC.",
}

def get_incident(incident_id: str) -> dict:
    if incident_id not in INCIDENTS:
        return {"error": "not_found", "detail": f"Инцидент {incident_id} не найден"}
    return dict(INCIDENTS[incident_id])

def lookup_ip(ip: str) -> dict:
    try:
        addr = str(ipaddress.ip_address(ip))
    except ValueError:
        return {"error": "invalid_ip", "detail": f"Некорректный IP-адрес: {ip}"}
    return {"ip": addr, "assessment": REPUTATION.get(addr, "нет сведений в учебной базе")}

def search_knowledge(query: str, top_k: int = 3) -> dict:
    if _lab10_search is not None:
        try:
            r = _lab10_search(query, top_k)
            if not r.get("error"):
                return r
        except Exception:
            pass
    return {"results": [{"id": key, "text": text, "source": "fallback"}
                        for key, text in KNOWLEDGE.items()]}

def _tool(name: str, description: str, props: dict, required: list) -> dict:
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object", "properties": props,
                                        "required": required,
                                        "additionalProperties": False}}}

REGISTRY = {
    "get_incident": {
        "fn": get_incident,
        "schema": _tool(
            "get_incident", "Получить учебный инцидент по идентификатору (INC-101, INC-102).",
            {"incident_id": {"type": "string",
                             "description": "Идентификатор инцидента, например INC-101"}},
            ["incident_id"]),
    },
    "lookup_ip": {
        "fn": lookup_ip,
        "schema": _tool(
            "lookup_ip", "Проверить условную учебную репутацию IP-адреса.",
            {"ip": {"type": "string", "description": "IPv4-адрес, например 203.0.113.10"}},
            ["ip"]),
    },
    "search_knowledge": {
        "fn": search_knowledge,
        "schema": _tool(
            "search_knowledge", "Найти применимую инструкцию SOC по свободному запросу.",
            {"query": {"type": "string",
                       "description": "Поисковый запрос на естественном языке"},
             "top_k": {"type": "integer", "minimum": 1, "maximum": 5,
                       "description": "Сколько результатов вернуть"}},
            ["query"]),
    },
}

def tools_payload() -> list:
    return [v["schema"] for v in REGISTRY.values()]
