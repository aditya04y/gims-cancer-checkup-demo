"""Command line entry point.

    python -m transcript2record TRANSCRIPT.docx SCHEMA.json -o record.json \
        [--meta meta.json] [--gold reference.json] [--reference-date 2025-06-01]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .evaluate import compare, format_report
from .pipeline import Options, run
from .schema import build_json_schema, flatten, load_schema


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Diarized Hindi interview transcript → schema-valid JSON record")
    ap.add_argument("transcript", help=".docx or .txt with 'Clinician: …' / 'Responder: …' turns")
    ap.add_argument("schema", help="form schema JSON (fields/sections format)")
    ap.add_argument("-o", "--out", help="output record path (default: <transcript>_record.json)")
    ap.add_argument("--audit", help="audit/evidence path (default: <out>.audit.json)")
    ap.add_argument("--meta", help="JSON of facts not in the audio (participant_code, cr_no, form_date, names…)")
    ap.add_argument("--name-hint", default="auto", help="'auto' (from file name), 'none', or a name")
    ap.add_argument("--reference-date", help="YYYY-MM-DD used for age/DOB checks (default: form_date or today)")
    ap.add_argument("--no-implicit-negative", action="store_true",
                    help="leave asked-but-unanswered screening questions null instead of N")
    ap.add_argument("--gold", help="reference record to evaluate against")
    ap.add_argument("--emit-json-schema", help="also write the compiled JSON Schema here")
    a = ap.parse_args(argv)

    meta = json.loads(Path(a.meta).read_text(encoding="utf-8")) if a.meta else None
    opts = Options(
        implicit_negative=not a.no_implicit_negative,
        name_hint=None if a.name_hint.lower() == "none" else a.name_hint,
        reference_date=dt.date.fromisoformat(a.reference_date) if a.reference_date else None,
    )
    record, audit = run(a.transcript, a.schema, meta, opts)

    out = Path(a.out or Path(a.transcript).with_suffix("").as_posix() + "_record.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    apath = Path(a.audit or out.with_suffix(".audit.json"))
    apath.write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if a.emit_json_schema:
        specs = flatten(load_schema(a.schema))
        Path(a.emit_json_schema).write_text(json.dumps(build_json_schema(specs), indent=2), encoding="utf-8")

    print(f"record  → {out}")
    print(f"audit   → {apath}")
    print("schema validation:", "PASS" if not audit["validation_errors"] else audit["validation_errors"])
    if audit["needs_review"]:
        print("needs human review:", ", ".join(audit["needs_review"]))
    if a.gold:
        gold = json.loads(Path(a.gold).read_text(encoding="utf-8"))
        print(format_report(compare(record, gold), audit))
    return 0 if not audit["validation_errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
