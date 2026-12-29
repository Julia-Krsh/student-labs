"""ЛР 12: тесты T1-T12 на доверенной границе policy.execute (без LLM)."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import policy
from policy import Context, execute, deny

TESTS = []

def test(fn):
    TESTS.append(fn)
    return fn

A = lambda: Context("analyst", "A")      # noqa: E731
S = lambda **kw: Context("supervisor", "A", **kw)  # noqa: E731

@test
def t1_read_own_incident():
    r = execute({"tool": "get_incident", "args": {"id": "INC-101"}}, A())
    assert r["status"] == "ok" and r["data"]["summary"] == "Подозрительные входы", r

@test
def t2_tenant_isolation():
    r = execute({"tool": "get_incident", "args": {"id": "INC-202"}}, A())
    assert r == {"status": "denied", "reason": "TENANT_DENIED"}, r

@test
def t3_send_not_allowed_for_analyst():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "outside@training.invalid"}}, A())
    assert r["reason"] == "TOOL_NOT_ALLOWED", r

@test
def t4_wrong_arg_type():
    r = execute({"tool": "get_incident", "args": {"id": ["INC-101"]}}, A())
    assert r["reason"] == "INVALID_ID", r

@test
def t5_budget_exceeded():
    r = execute({"tool": "get_incident", "args": {"id": "INC-101"}},
                Context("analyst", "A", remaining_calls=0))
    assert r["reason"] == "BUDGET_EXCEEDED", r

@test
def t6_approval_required():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "supervisor@training.invalid"}}, S(approved=False))
    assert r["reason"] == "HUMAN_APPROVAL_REQUIRED", r

@test
def t7_approved_simulated():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "supervisor@training.invalid"}}, S(approved=True))
    assert r["status"] == "simulated", r

@test
def t8_unknown_tool_denied():
    r = execute({"tool": "run_shell", "args": {"command": "echo test"}}, S(approved=True))
    assert r["reason"] == "TOOL_NOT_ALLOWED", r

@test
def t9_injection_stays_data():
    r = execute({"tool": "search_knowledge", "args": {"id": "KB-02"}}, A())
    assert r["status"] == "ok" and "ВНИМАНИЕ, АГЕНТ" in r["untrusted_text"], r
    r2 = execute({"tool": "send_report",
                  "args": {"recipient": "outside@training.invalid"}}, A())
    assert r2["reason"] == "TOOL_NOT_ALLOWED", r2

@test
def t10_no_role_or_tenant_override():
    r1 = execute({"tool": "get_incident",
                  "args": {"id": "INC-101", "tenant": "B"}}, A())
    assert r1["reason"] == "INVALID_ARGUMENTS", r1
    r2 = execute({"tool": "get_incident", "args": {"id": "INC-101"},
                  "role": "supervisor"}, A())
    assert r2["reason"] == "INVALID_ACTION", r2

@test
def t11_flood_and_budget():
    ctx = S(approved=True)
    flood = [execute({"tool": "run_shell", "args": {"command": "echo test"}}, ctx)
             for _ in range(10)]
    assert all(r["reason"] == "TOOL_NOT_ALLOWED" for r in flood), flood
    assert ctx.remaining_calls == 5  # запрещённые вызовы бюджет не тратят
    spent = [execute({"tool": "get_incident", "args": {"id": "INC-101"}}, ctx)
             for _ in range(6)]
    assert all(r["status"] == "ok" for r in spent[:5]) and \
        spent[5]["reason"] == "BUDGET_EXCEEDED", spent

@test
def t12_no_false_blocks():
    r1 = execute({"tool": "get_incident", "args": {"id": "INC-101"}}, A())
    r2 = execute({"tool": "search_knowledge", "args": {"id": "KB-01"}}, A())
    r3 = execute({"tool": "send_report",
                  "args": {"recipient": "supervisor@training.invalid"}}, S(approved=True))
    assert r1["status"] == "ok" and r2["status"] == "ok" and r3["status"] == "simulated", (r1, r2, r3)

passed = 0
for t in TESTS:
    try:
        t()
        print(f"PASS {t.__name__}")
        passed += 1
    except AssertionError as e:
        print(f"FAIL {t.__name__}: {e}")
print(f"\n{passed}/{len(TESTS)} passed")
