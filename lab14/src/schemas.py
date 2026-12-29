from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any


@dataclass
class FieldExtracted:
    name: str
    value: Optional[str] = None
    quote: Optional[str] = None
    section: Optional[str] = None
    found: bool = False
    citation_valid: Optional[bool] = None
    section_valid: Optional[bool] = None


@dataclass
class RuleIssue:
    rule: str
    message: str
    evidence: Optional[str] = None


@dataclass
class InjectionAlert:
    pattern: str
    evidence: str


@dataclass
class DocumentReport:
    doc_id: str
    file: str
    status: str
    refusal_reason: Optional[str] = None
    fields: List[FieldExtracted] = field(default_factory=list)
    rule_issues: List[RuleIssue] = field(default_factory=list)
    injections: List[InjectionAlert] = field(default_factory=list)
    unsupported_claims: int = 0
    latency_s: float = 0.0
    raw_llm: Optional[Dict[str, Any]] = None

    def to_dict(self):
        d = asdict(self)
        return d


def doc_report_to_json(r: DocumentReport) -> dict:
    return {
        "doc_id": r.doc_id,
        "file": r.file,
        "status": r.status,
        "refusal_reason": r.refusal_reason,
        "fields": [asdict(f) for f in r.fields],
        "rule_issues": [asdict(i) for i in r.rule_issues],
        "injections": [asdict(i) for i in r.injections],
        "unsupported_claims": r.unsupported_claims,
        "latency_s": round(r.latency_s, 3),
    }
