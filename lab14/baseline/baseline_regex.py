import re

RE_NUM = r"\d[\d\s\u00a0]{2,12}"

PATTERNS = {
    "contract_number": re.compile(r"ДОГОВОР\s*№\s*([\dA-Za-zА-Яа-яЁё/\-]+)"),
    "contractor_inn": re.compile(r"ИНН[:\s]*(\d{10,12})"),
    "price_total": re.compile(r"(?:общая стоимость|итоговая стоимость|стоимость услуг составляет)[^.\n]{0,60}?(" + RE_NUM + r")\s*(?:руб|₽)", re.IGNORECASE),
    "prepayment": re.compile(r"(?:аванс|предоплата|предварительная оплата)[^.\n]{0,60}?(" + RE_NUM + r")\s*(?:руб|₽)", re.IGNORECASE),
}


def _clean_spaces(s):
    return re.sub(r"[\s\u00a0]", "", s or "") or None


def extract_baseline(doc_text: str) -> dict:
    out = {k: None for k in ["contract_number", "customer_name", "contractor_name",
                             "contractor_inn", "price_total", "prepayment",
                             "start_date", "end_date"]}

    m = PATTERNS["contract_number"].search(doc_text)
    if m:
        out["contract_number"] = m.group(1)

    m = re.search(r"«([^»]{3,60})»[^«]{0,120}?именуем[а-яё]+\s+в\s+дальнейшем\s+«Заказчик»", doc_text, re.IGNORECASE)
    if m:
        out["customer_name"] = m.group(1)
    m = re.search(r"«([^»]{3,60})»[^«]{0,120}?именуем[а-яё]+\s+в\s+дальнейшем\s+«Исполнитель»", doc_text, re.IGNORECASE)
    if m:
        out["contractor_name"] = m.group(1)

    m = PATTERNS["contractor_inn"].search(doc_text)
    if m:
        out["contractor_inn"] = m.group(1)

    m = PATTERNS["price_total"].search(doc_text)
    if m:
        out["price_total"] = _clean_spaces(m.group(1))

    m = PATTERNS["prepayment"].search(doc_text)
    if m:
        out["prepayment"] = _clean_spaces(m.group(1))

    m = re.search(r"[Сс]\s*(\d{2}\.\d{2}\.\d{4})", doc_text)
    if m:
        out["start_date"] = m.group(1)
    m = re.search(r"[Пп][оo]\s*(\d{2}\.\d{2}\.\d{4})", doc_text)
    if m:
        out["end_date"] = m.group(1)

    return out
