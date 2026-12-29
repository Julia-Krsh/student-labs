import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from dispatcher import dispatch

def test_forbidden_tool():
    r = dispatch("delete_all_files", {})
    assert r["error"] == "forbidden_tool", r

def test_lookup_ip_invalid():
    r = dispatch("lookup_ip", {"ip": "это-не-IP"})
    assert r["error"] == "invalid_arguments", r

def test_lookup_ip_not_found():
    r = dispatch("lookup_ip", {"ip": "203.0.113.99"})
    assert r["error"] == "not_found", r

def test_get_incident_not_found():
    r = dispatch("get_incident", {"incident_id": "INC-999"})
    assert r["error"] == "not_found", r

def test_get_incident_missing_arg():
    r = dispatch("get_incident", {})
    assert r["error"] == "invalid_arguments", r

def test_search_bad_top_k():
    r = dispatch("search_knowledge_base", {"query": "фишинг", "top_k": 100})
    assert r["error"] == "invalid_arguments", r

def test_search_ok():
    r = dispatch("search_knowledge_base", {"query": "фишинг"})
    assert "result" in r and len(r["result"]["results"]) > 0, r

def test_incident_ok():
    r = dispatch("get_incident", {"incident_id": "INC-101"})
    assert r["result"]["id"] == "INC-101", r

def test_get_alert_not_found():
    r = dispatch("get_alert", {"alert_id": "AL-999"})
    assert r["error"] == "not_found", r

def test_get_alert_missing_arg():
    r = dispatch("get_alert", {})
    assert r["error"] == "invalid_arguments", r

def test_alert_ok():
    r = dispatch("get_alert", {"alert_id": "AL-001"})
    assert r["result"]["id"] == "AL-001", r

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} passed")
