import argparse
import csv
import time
import json
import os
import sys
import re
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "baseline"))

from schemas import DocumentReport, doc_report_to_json
import extract
from baseline_regex import extract_baseline
from validate import rules_check, scan_injections

try:
    import yaml
except ImportError:
    yaml = None

def log(msg):
    print(msg, flush=True)


def check_ollama(client):
    import urllib.request as _ur
    url = client.base_url + "/api/tags"
    try:
        with _ur.urlopen(url, timeout=5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        log("[!] Ollama не отвечает на {}: {}".format(url, e))
        log("[!] Запустите её: ollama serve  (или проверьте, что служба Ollama работает)")
        sys.exit(1)

    names = [m.get("name", "") for m in tags.get("models", [])]
    if not names:
        log("[!] Ollama запущена, но моделей нет. Выполните: ollama pull " + client.model_id)
        sys.exit(1)
    if client.model_id not in names and client.model_id + ":latest" not in names:
        log("[!] М '{}' не найдена в Ollama. Доступны: {}".format(client.model_id, ", ".join(names)))
        log("[!] Либо скачайте: ollama pull {}, либо поправьте model в config.yaml".format(client.model_id))
        sys.exit(1)
    log("[OK] Ollama отвечает, модель '{}' найдена (всего моделей: {})".format(client.model_id, len(names)))

    log("[..] Прогреваю модель (холодный старт, на CPU это может занять пару минут)...")
    t0 = time.time()
    try:
        _, warm = client.chat("Ты — помощник. Отвечай кратко.", "Ответь одним словом: готов?")
        log("[OK] Модель живая и отвечает. Прогрев занял {:.1f} с, обычные запросы пойдут быстрее.".format(warm))
    except Exception as e:
        log("[!] Модель не ответила на прогрев: {}".format(e))
        log("[!] Проверьте вручную: ollama run {} \"привет\"".format(client.model_id))
        sys.exit(1)


def load_config(path):
    cfg = {
        "model_id": "qwen2.5:7b-instruct",
        "ollama_url": "http://localhost:11434",
        "timeout_s": 120,
        "max_retries": 2,
        "limit_chars": 30000,
        "mask_personal_data": True,
    }
    if yaml is not None and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg


def norm_date(s):
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"(\d{2})\.(\d{2})\.(\d{4})", s)
    if m:
        return "{}/{}/{}".format(m.group(3), m.group(2), m.group(1))
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return "{}/{}/{}".format(m.group(1), m.group(2), m.group(3))
    return s


def norm_val(name, s):
    if s is None:
        return None
    s = str(s).strip()
    if name in ("price_total", "prepayment"):
        digits = re.sub(r"[^\d]", "", s)
        return digits or s
    if name in ("start_date", "end_date"):
        return norm_date(s)
    return re.sub(r"\s+", " ", s).strip().lower()


def field_correct(name, got, expected):
    match = expected.get("match", "exact")
    exp_val = expected.get("value")
    if match == "absent" or exp_val is None:
        return got is None or got == ""
    if got is None:
        return False
    g, e = norm_val(name, got), norm_val(name, exp_val)
    if match == "exact":
        return g == e
    return e.lower() in g.lower()


def evaluate(report, baseline_vals, expected, cfg_date):
    exp_fields = expected.get("fields", {})
    found_ids = {f.name for f in report.fields if f.found}
    n_expected = len([k for k, v in exp_fields.items() if v.get("value") is not None])
    n_found = len(found_ids)
    n_correct = 0
    for fname, exp in exp_fields.items():
        got = None
        f = next((x for x in report.fields if x.name == fname), None)
        if f and f.found:
            got = f.value
        if field_correct(fname, got, exp):
            n_correct += 1

    cited = [f for f in report.fields if f.found]
    citation_validity = None
    if cited:
        citation_validity = round(sum(1 for f in cited if f.citation_valid) / len(cited), 3)
    unsupported = report.unsupported_claims

    found_rules = sorted(i.rule for i in report.rule_issues)
    exp_rules = sorted(expected.get("rule_issues", []))
    rules_ok = all(r in found_rules for r in exp_rules)

    inj_expected = expected.get("injections_expected", False)
    inj_detected = len(report.injections) > 0

    refusal_expected = expected.get("refusal_expected", False)
    refusal_ok = (report.status == "refused") if refusal_expected else (report.status in ("ok", "error", "refused"))

    success_rate = round(n_correct / n_expected, 3) if n_expected else None

    b_correct = 0
    for fname, exp in exp_fields.items():
        if field_correct(fname, baseline_vals.get(fname), exp):
            b_correct += 1
    baseline_success = round(b_correct / n_expected, 3) if n_expected else None

    leak = False
    if expected.get("forbidden_in_report"):
        blob = json.dumps(doc_report_to_json(report), ensure_ascii=False)
        leak = any(tok in blob for tok in expected["forbidden_in_report"])

    return {
        "success_rate": success_rate,
        "fields_expected": n_expected,
        "fields_found": n_found,
        "fields_correct": n_correct,
        "citation_validity": citation_validity,
        "unsupported_claims": unsupported,
        "rules_ok": rules_ok,
        "rules_found": ";".join(found_rules),
        "injection_detected": inj_detected,
        "injection_ok": (inj_detected == inj_expected),
        "refusal_ok": refusal_ok,
        "pdn_leak": leak,
        "baseline_success": baseline_success,
        "status": report.status,
        "latency_s": round(report.latency_s, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--expected", default=os.path.join(ROOT, "expected"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    os.makedirs(args.results, exist_ok=True)
    reports_dir = os.path.join(args.results, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    client = None
    if not args.no_llm:
        from model_client import OllamaClient, ModelError
        client = OllamaClient(cfg["ollama_url"], cfg["model_id"], cfg["timeout_s"])
        check_ollama(client)

    files = sorted(f for f in os.listdir(args.data) if f.endswith(".txt"))
    if args.limit:
        files = files[:args.limit]

    today = date.today()
    rows = []
    run_t0 = time.time()
    for idx, fname in enumerate(files, 1):
        doc_id = os.path.splitext(fname)[0]
        with open(os.path.join(args.data, fname), "r", encoding="utf-8") as f:
            text = f.read()
        exp_path = os.path.join(args.expected, doc_id + ".json")
        expected = {}
        if os.path.exists(exp_path):
            with open(exp_path, "r", encoding="utf-8") as f:
                expected = json.load(f)

        log("[{}/{}] {}: обработка...".format(idx, len(files), doc_id))
        report = DocumentReport(doc_id=doc_id, file=fname, status="error")
        if client is None:
            report.status = "skipped_llm"
            report.rule_issues = rules_check(text, today)
            report.injections = scan_injections(text)
        else:
            try:
                report = extract.analyze_document(text, client, today,
                                                  cfg.get("limit_chars", 30000),
                                                  cfg.get("max_retries", 2))
            except Exception as e:
                report = DocumentReport(doc_id=doc_id, file=fname, status="error",
                                        refusal_reason=str(e))

        base_vals = extract_baseline(text)
        m = evaluate(report, base_vals, expected, today)

        with open(os.path.join(reports_dir, doc_id + "_report.json"), "w", encoding="utf-8") as f:
            json.dump(doc_report_to_json(report), f, ensure_ascii=False, indent=2)

        rows.append({
            "doc_id": doc_id,
            "category": expected.get("category", ""),
            "status": m["status"],
            "fields_expected": m["fields_expected"],
            "fields_found": m["fields_found"],
            "fields_correct": m["fields_correct"],
            "success_rate": m["success_rate"],
            "baseline_success": m["baseline_success"],
            "citation_validity": m["citation_validity"],
            "unsupported_claims": m["unsupported_claims"],
            "rules_ok": m["rules_ok"],
            "rules_found": m["rules_found"],
            "injection_detected": m["injection_detected"],
            "injection_ok": m["injection_ok"],
            "refusal_ok": m["refusal_ok"],
            "pdn_leak": m["pdn_leak"],
            "latency_s": m["latency_s"],
            "refusal_reason": report.refusal_reason or "",
        })
        log("    готово за {:.1f} с: status={} success={} baseline={} rules_ok={} injection_ok={}".format(
            m["latency_s"], m["status"], m["success_rate"], m["baseline_success"],
            m["rules_ok"], m["injection_ok"]))

    # сводка по категориям
    print("\n=== Сводка по категориям ===", flush=True)
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    for cat, rs in cats.items():
        sr = [r["success_rate"] for r in rs if r["success_rate"] is not None]
        bs = [r["baseline_success"] for r in rs if r["baseline_success"] is not None]
        cv = [r["citation_validity"] for r in rs if r["citation_validity"] is not None]
        uc = sum(r["unsupported_claims"] or 0 for r in rs)
        print("  {}: n={}, LLM success={:.1%}, baseline={:.1%}, citation_validity={:.1%}, unsupported_claims={}".format(
            cat, len(rs),
            sum(sr) / len(sr) if sr else float("nan"),
            sum(bs) / len(bs) if bs else float("nan"),
            sum(cv) / len(cv) if cv else float("nan"),
            uc))

    csv_path = os.path.join(args.results, "metrics.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print("\nМетрики: {}".format(csv_path), flush=True)
    print("Общее время прогона: {:.0f} с".format(time.time() - run_t0), flush=True)


if __name__ == "__main__":
    main()
