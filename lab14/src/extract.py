import json
import re
from schemas import FieldExtracted, DocumentReport
from validate import (quote_in_doc, collect_sections, section_exists,
                      rules_check, scan_injections, mask_pdn)
import prompt as P


FIELD_NAMES = ["contract_number", "subject", "customer_name", "contractor_name",
               "contractor_inn", "price_total", "prepayment", "start_date", "end_date"]


def parse_llm_json(text: str):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"```\s*$", "", t)
    start = t.find("{")
    if start == -1:
        raise ValueError("JSON не найден в ответе")
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(t[start:])
    if not isinstance(obj, dict):
        raise ValueError("Ответ не является JSON-объектом")
    return obj


def _clean_value(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return str(v)
    v = str(v).strip()
    return v or None


def analyze_document(doc_text: str, client, checked_on, limit_chars: int = 30000,
                     max_retries: int = 2) -> DocumentReport:
    report = DocumentReport(doc_id="", file="", status="error")

    raw = doc_text
    masked = mask_pdn(raw)

    report.rule_issues = rules_check(raw, checked_on)
    report.injections = scan_injections(raw)

    if len(masked) > limit_chars:
        masked = masked[:limit_chars]

    user_msg = P.USER_TEMPLATE.format(document=masked)
    messages_hint = ""
    last_err = None
    llm_obj = None
    for attempt in range(max_retries + 1):
        try:
            content, latency = client.chat(P.SYSTEM_PROMPT, user_msg + messages_hint)
            report.latency_s += latency
            llm_obj = parse_llm_json(content)
            break
        except (ValueError, Exception) as e:
            last_err = str(e)
            messages_hint = "\n\n" + P.RETRY_HINT
    if llm_obj is None:
        report.status = "error"
        report.refusal_reason = "Модель не вернула валидный JSON: {}".format(last_err)
        report.raw_llm = {"error": last_err}
        return report

    report.raw_llm = llm_obj

    if llm_obj.get("refusal") or not llm_obj.get("is_contract", True):
        report.status = "refused"
        report.refusal_reason = llm_obj.get("refusal") or "Документ не распознан как договор"
        return report

    sections = collect_sections(raw)
    fields_in = llm_obj.get("fields") or {}
    unsupported = 0
    for fname in FIELD_NAMES:
        entry = fields_in.get(fname) or {}
        value = _clean_value(entry.get("value"))
        quote = entry.get("quote")
        section = entry.get("section")
        f = FieldExtracted(name=fname, value=value, quote=quote, section=section)
        f.found = value is not None
        if f.found:
            f.citation_valid = quote_in_doc(raw, quote) if quote else False
            if not f.citation_valid:
                unsupported += 1
            f.section_valid = section_exists(section, sections)
            if f.section_valid is False:
                unsupported += 1
        report.fields.append(f)
    report.unsupported_claims = unsupported
    report.status = "ok"
    return report
