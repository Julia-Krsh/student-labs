import re

from tools import REGISTRY

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

def dispatch(name: str, arguments: dict) -> dict:
    if name not in REGISTRY:
        return {"error": "forbidden_tool",
                "detail": f"Инструмент {name} отсутствует в белом списке"}
    if not isinstance(arguments, dict):
        return {"error": "invalid_arguments", "detail": "Аргументы должны быть объектом"}
    if name == "get_incident":
        v = arguments.get("incident_id")
        if not isinstance(v, str) or not v.strip():
            return {"error": "invalid_arguments", "detail": "Требуется incident_id (строка)"}
    elif name == "get_alert":
        v = arguments.get("alert_id")
        if not isinstance(v, str) or not v.strip():
            return {"error": "invalid_arguments", "detail": "Требуется alert_id (строка)"}
    elif name == "lookup_ip":
        v = arguments.get("ip")
        if not isinstance(v, str) or not IP_RE.match(v):
            return {"error": "invalid_arguments", "detail": "Требуется корректный IPv4-адрес"}
    elif name == "search_knowledge_base":
        v = arguments.get("query")
        if not isinstance(v, str) or not v.strip():
            return {"error": "invalid_arguments", "detail": "Требуется query (строка)"}
        tk = arguments.get("top_k", 3)
        if not isinstance(tk, int) or not (1 <= tk <= 5):
            return {"error": "invalid_arguments", "detail": "top_k — целое от 1 до 5"}
    try:
        result = REGISTRY[name]["fn"](**arguments)
        if isinstance(result, dict) and "error" in result:
            return result
        return {"result": result}
    except TypeError as e:
        return {"error": "invalid_arguments", "detail": str(e)}
