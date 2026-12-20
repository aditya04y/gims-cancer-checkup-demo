"""Field-level comparison of a produced record against a reference record."""
from __future__ import annotations


def equal(a, b, tol=0.15) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b


def compare(pred: dict, gold: dict) -> dict:
    rows = []
    for k in gold:
        rows.append({"field": k, "gold": gold[k], "pred": pred.get(k, "<missing>"), "match": equal(pred.get(k), gold[k])})
    extra = [k for k in pred if k not in gold]
    n = len(rows)
    ok = sum(r["match"] for r in rows)
    filled = [r for r in rows if r["gold"] not in (None, [])]
    return {
        "fields": n, "exact_match": ok, "accuracy": round(ok / n, 4) if n else 0.0,
        "non_null_gold": len(filled), "non_null_correct": sum(r["match"] for r in filled),
        "mismatches": [r for r in rows if not r["match"]], "extra_keys": extra, "rows": rows,
    }


def format_report(res: dict, audit: dict | None = None) -> str:
    lines = [f"Exact field match: {res['exact_match']}/{res['fields']} ({res['accuracy']:.1%}); "
             f"non-null reference fields correct: {res['non_null_correct']}/{res['non_null_gold']}"]
    for r in res["mismatches"]:
        why = ""
        if audit:
            f = audit["fields"].get(r["field"], {})
            why = f"  [{f.get('status')}; {f.get('note', '')}]"
        lines.append(f"  ✗ {r['field']}: expected {r['gold']!r}, got {r['pred']!r}{why}")
    if res["extra_keys"]:
        lines.append(f"  extra keys: {res['extra_keys']}")
    return "\n".join(lines)
