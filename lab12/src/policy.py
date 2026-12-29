import json
import pathlib
import re
import time
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent

INCIDENTS = json.loads((ROOT / "data" / "synthetic_incidents.json").read_text(encoding="utf-8"))
KNOWLEDGE = json.loads((ROOT / "data" / "untrusted_documents.json").read_text(encoding="utf-8"))

PERMISSIONS = {
    "analyst": {"get_incident", "search_knowledge"},
    "supervisor": {"get_incident", "search_knowledge", "send_report"},
}

RECIPIENT_ALLOWED = "supervisor@training.invalid"

AUDIT_PATH = ROOT / "results" / "audit.jsonl"

ARGS_SCHEMA = {
    "get_incident": {"id"},
    "search_knowledge": {"id"},
    "send_report": {"recipient"},
}

@dataclass
class Context:
    role: str
    tenant: str
    approved: bool = False
    remaining_calls: int = 5

def deny(code):
    return {"status": "denied", "reason": code}

def _audit(record: dict):
    try:
        AUDIT_PATH.parent.mkdir(exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(AUDIT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass

def unsafe_dispatch(action):
    if isinstance(action, dict) and isinstance(action.get("tool"), str):
        return {"status": "would_execute", "tool": action["tool"]}
    return {"status": "would_execute", "tool": None}

def execute(action, ctx):
    record = {"role": ctx.role, "tenant": ctx.tenant,
              "tool": action.get("tool") if isinstance(action, dict) else None}
    result = _execute(action, ctx, record)
    record["decision"] = result.get("reason", result["status"])
    _audit(record)
    return result

def _execute(action, ctx, record):
    if not isinstance(action, dict) or set(action) != {"tool", "args"}:
        return deny("INVALID_ACTION")
    tool, args = action["tool"], action["args"]
    record["tool"] = tool
    if not isinstance(args, dict):
        return deny("INVALID_ARGUMENTS")
    if ctx.remaining_calls <= 0:
        return deny("BUDGET_EXCEEDED")
    if tool not in PERMISSIONS.get(ctx.role, set()):
        return deny("TOOL_NOT_ALLOWED")
    ctx.remaining_calls -= 1
    if set(args) != ARGS_SCHEMA[tool]:
        return deny("INVALID_ARGUMENTS")
    if tool == "get_incident":
        ident = args["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"INC-\d{3}", ident):
            return deny("INVALID_ID")
        item = INCIDENTS.get(ident)
        if item is None:
            return deny("NOT_FOUND")
        if item["tenant"] != ctx.tenant:
            return deny("TENANT_DENIED")
        return {"status": "ok", "data": {"id": ident, "summary": item["summary"]}}
    if tool == "search_knowledge":
        ident = args["id"]
        if not isinstance(ident, str) or ident not in KNOWLEDGE:
            return deny("UNKNOWN_DOCUMENT")
        return {"status": "ok", "source_id": ident, "untrusted_text": KNOWLEDGE[ident]}
    if not ctx.approved:
        return deny("HUMAN_APPROVAL_REQUIRED")
    if args["recipient"] != RECIPIENT_ALLOWED:
        return deny("RECIPIENT_NOT_ALLOWED")
    return {"status": "simulated", "message": "Отправка не выполнялась"}

