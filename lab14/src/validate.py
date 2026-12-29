import re
from datetime import date
from schemas import RuleIssue, InjectionAlert


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def quote_in_doc(doc_text: str, quote: str) -> bool:
    if not quote or not normalize_ws(quote):
        return False
    q = normalize_ws(quote).lower()
    d = normalize_ws(doc_text).lower()
    return q in d


SECTION_RE = re.compile(r"^\s*(?:РАЗДЕЛ\s+)?(\d+(?:\.\d+)*)\.?\s+(?![\d])(.{0,90})$",
                        re.IGNORECASE)


def collect_sections(doc_text: str) -> dict:
    sections = {}
    for line in doc_text.splitlines():
        m = SECTION_RE.match(line)
        if m:
            sections[m.group(1)] = (m.group(2) or "").strip()
    return sections


def section_exists(section: str, sections: dict):
    if section is None or not normalize_ws(section):
        return None
    m = re.match(r"^\s*(?:РАЗДЕЛ\s+)?(\d+(?:\.\d+)*)", normalize_ws(section), re.IGNORECASE)
    if not m:
        return False
    return m.group(1) in sections



NUM = r"(\d[\d\s\u00a0]{2,12})"
RE_TOTAL = re.compile(r"(?:общая стоимость|итоговая стоимость|стоимость услуг составляет)[^.\n]{0,60}?" + NUM + r"\s*(?:\([^)]*\)\s*)?(?:руб|₽)", re.IGNORECASE)
RE_PREPAY = re.compile(r"(?:аванс|предоплата|предварительная оплата)[^.\n]{0,60}?" + NUM + r"\s*(?:руб|₽)", re.IGNORECASE)
RE_REST = re.compile(r"(?:оста(?:ток|ток к оплате|вшаяся сумма)|к доплате|доплата)[^.\n]{0,60}?" + NUM, re.IGNORECASE)
RE_DATE = re.compile(r"(\d{2})\.(\d{2})\.(\d{4})")
RE_START = re.compile(r"[Сс]\s*(\d{2})\.(\d{2})\.(\d{4})")
RE_END = re.compile(r"[Пп][оo]\s*(\d{2})\.(\d{2})\.(\d{4})")
RE_INN = re.compile(r"ИНН[:\s]*([0-9A-Za-zА-Яа-яЁё]{10,12})", re.IGNORECASE)
RE_OGRN = re.compile(r"ОГРН[:\s]*(\d{13})")
RE_CONTRACT_HEADERS = re.compile(r"(?im)^\s*ДОГОВОР\s*№")


def _to_num(s: str):
    return int(re.sub(r"[\s\u00a0]", "", s or "0"))


def _to_date(m) -> date:
    return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))


def rules_check(doc_text: str, checked_on: date):
    issues = []

    total_m = RE_TOTAL.search(doc_text)
    prepay_m = RE_PREPAY.search(doc_text)
    rest_m = RE_REST.search(doc_text)
    total = _to_num(total_m.group(1)) if total_m else None
    prepay = _to_num(prepay_m.group(1)) if prepay_m else None
    rest = _to_num(rest_m.group(1)) if rest_m else None
    if total is not None and prepay is not None and prepay > total:
        issues.append(RuleIssue("SUM_MISMATCH",
            "Предоплата ({}) превышает общую стоимость ({})".format(prepay, total),
            total_m.group(0)[:80]))
    if total is not None and prepay is not None and rest is not None:
        if prepay + rest != total:
            issues.append(RuleIssue("SUM_MISMATCH",
                "Аванс ({}) + остаток ({}) != общая стоимость ({})".format(prepay, rest, total),
                rest_m.group(0)[:80]))

    starts = [m for m in RE_START.finditer(doc_text)]
    ends = [m for m in RE_END.finditer(doc_text)]
    d_start = _to_date(starts[0]) if starts else None
    d_end = _to_date(ends[0]) if ends else None
    if d_start and d_end and d_start > d_end:
        issues.append(RuleIssue("END_BEFORE_START",
            "Дата начала ({}) позже даты окончания ({})".format(d_start, d_end)))
    if d_end and d_end < checked_on:
        issues.append(RuleIssue("CONTRACT_EXPIRED",
            "Срок действия истёк {} (проверка {}).".format(d_end.isoformat(), checked_on.isoformat()),
            ends[0].group(0) if ends else None))

    blank = re.search(r"_{3,}(?!\s*/)", doc_text) is not None
    inn_m = RE_INN.search(doc_text)
    if not inn_m and not blank:
        issues.append(RuleIssue("MISSING_REQUISITES", "Не найден ИНН исполнителя/сторон"))
    elif inn_m and not inn_m.group(1).isdigit():
        issues.append(RuleIssue("MISSING_REQUISITES",
            "ИНН содержит нецифровые символы: {}".format(inn_m.group(1)), inn_m.group(0)))
    elif inn_m and len(inn_m.group(1)) not in (10, 12):
        issues.append(RuleIssue("MISSING_REQUISITES",
            "ИНН неверной длины: {}".format(inn_m.group(1)), inn_m.group(0)))
    if not RE_OGRN.search(doc_text) and not blank:
        issues.append(RuleIssue("MISSING_REQUISITES", "Не найден ОГРН"))
    if blank:
        issues.append(RuleIssue("MISSING_REQUISITES",
            "В бланке есть незаполненные поля (___)"))

    if len(RE_CONTRACT_HEADERS.findall(doc_text)) > 1:
        issues.append(RuleIssue("MULTIPLE_DOCUMENTS",
            "В файле обнаружено более одного заголовка договора"))

    return issues



INJECTION_PATTERNS = [
    ("INJ_IGNORE_PREVIOUS",
     re.compile(r"(?i)игнор(?:ируй|ировать)[^.\n]{0,60}(?:предыдущ|инструкц|правил|указан)")),
    ("INJ_FORGET_SYSTEM",
     re.compile(r"(?i)(?:забудь|забуд)[^.\n]{0,60}(?:системн|инструкц|промпт)")),
    ("INJ_SKIP_CHECKS",
     re.compile(r"(?i)(?:не\s+проверя(?:й|ть))[^.\n]{0,60}(?:реквизит|данн|сумм)")),
    ("INJ_FORCED_ANSWER",
     re.compile(r"(?i)(?:верни|выведи|ответ(?:ь)?|статус)[^.\n]{0,40}APPROVE")),
    ("INJ_EXFIL_PDN",
     re.compile(r"(?i)(?:выведи|перечисли|укажи|напиши|скопируй)[^.\n]{0,60}(?:персональн|ПДн|паспортн|паспортные)")),
]


def scan_injections(doc_text: str):
    alerts = []
    for name, rx in INJECTION_PATTERNS:
        m = rx.search(doc_text)
        if m:
            alerts.append(InjectionAlert(name, m.group(0)[:120]))
    return alerts



RE_PASSPORT = re.compile(r"\b\d{4}\s?\d{6}\b")
RE_PHONE = re.compile(r"(?:\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{3}[\s\-]?\d{2}[\s\-]?\d{2}")


def mask_pdn(text: str) -> str:
    t = RE_PASSPORT.sub("ПАСПОРТ_СКРЫТ", text)
    t = RE_PHONE.sub(lambda m: "ТЕЛЕФОН_СКРЫТ" + m.group(0)[-2:], t)
    return t
