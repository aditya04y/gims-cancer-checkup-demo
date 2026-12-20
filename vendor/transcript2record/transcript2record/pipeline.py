"""End-to-end pipeline: transcript + form schema → schema-valid record + audit."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import lexicon as L
from .align import align, text_after_cue
from .dialogue import question_score, repair_diarization, segment
from .extractors import Extraction, extract, infer_sex
from .schema import FieldSpec, flatten, load_schema, validate
from .transcript import load_turns, resolve_generic_speakers


@dataclass
class Options:
    implicit_negative: bool = True
    implicit_negative_sections: tuple = ("History", "RiskFactors", "GeneralSymptoms", "OralCancer")
    name_hint: str | None = "auto"      # "auto" = derive from file name; None = off
    reference_date: dt.date | None = None
    review_threshold: float = 0.6
    order_prior_lambda: float = 1.5


@dataclass
class Cell:
    value: object = None
    status: str = "not_asked"          # extracted|inferred|derived|implicit_negative|override|hidden|not_asked|unanswered|rejected
    confidence: float = 0.0
    question_turn: int | None = None
    answer_turns: list[int] = field(default_factory=list)
    question: str = ""
    answer: str = ""
    note: str = ""


_GENERIC_STEM_WORDS = {"clinician", "responder", "dialogue", "dialog", "transcript", "interview", "diarized",
                       "conversation", "audio", "record", "final", "copy", "hindi", "patient", "doctor"}


def name_hint_from_filename(path: Path) -> str | None:
    stem = re.sub(r"^[0-9a-f]{6,}-", "", path.stem)              # upload hash prefixes
    words = re.findall(r"[A-Z][a-z]+|[a-z]+|[A-Z]+(?![a-z])", stem)
    words = [w for w in words if w.lower() not in _GENERIC_STEM_WORDS and not re.fullmatch(r"pt|\d+", w.lower())]
    return words[0].capitalize() if words else None


def participant_code_from_filename(path: Path) -> str | None:
    m = re.search(r"\b(?:pt|p)[-_ ]?(\d+)\b", path.stem, re.I)
    return f"Pt-{m.group(1)}" if m else None


def _empty_value(spec: FieldSpec):
    return [] if spec.type == "array" else None


def run(transcript: str | Path, schema_path: str | Path, meta: dict | None = None,
        opts: Options | None = None) -> tuple[dict, dict]:
    opts = opts or Options()
    meta = dict(meta or {})
    tpath = Path(transcript)
    schema = load_schema(schema_path)
    specs = flatten(schema)
    by_id = {s.field_id: s for s in specs}

    # 1. turns + diarization repair
    turns = load_turns(tpath)
    resolve_generic_speakers(turns, question_score)
    repair_diarization(turns)
    # 2. Q/A segmentation and field alignment
    qas = segment(turns)
    matches = align(specs, qas, lam=opts.order_prior_lambda)

    ref = opts.reference_date
    if ref is None and meta.get("form_date"):
        ref = dt.datetime.strptime(meta["form_date"], "%d/%m/%Y").date()
    ref = ref or dt.date.today()
    hint = opts.name_hint
    if hint == "auto":
        hint = name_hint_from_filename(tpath)
    ctx = {"ref_date": ref, "name_hint": hint, "age": None}

    cells: dict[str, Cell] = {s.field_id: Cell(value=_empty_value(s)) for s in specs}

    # 3. extraction (age first so DOB can be cross-checked)
    order = sorted(specs, key=lambda s: (s.field_id != "age", s.order))
    for s in order:
        m = matches[s.field_id]
        c = cells[s.field_id]
        if m.qa_index is None:
            continue
        qa = qas[m.qa_index]
        c.question_turn, c.question = qa.q_turn, qa.question
        c.answer_turns, c.answer = qa.answer_turns, qa.answer
        ctx["question"] = qa.question
        answer, spoken_by_clinician = qa.answer, False
        if not answer and s.section == "ClinAnthroIndicators":
            # measurements are often read out by the clinician, not answered
            answer = text_after_cue(L.CUE_ALIAS.get(s.field_id, s.field_id), qa.question) or ""
            spoken_by_clinician = bool(answer)
        if not answer:
            c.status = "unanswered"
            continue
        ex = extract(s, answer, ctx)
        if ex is None or ex.value is None:
            c.status = "unanswered" if ex is None else "rejected"
            c.note = ex.note if ex else "question asked; answer did not contain a usable value"
            continue
        conf = ex.confidence * (0.6 if qa.embedded else 1.0)
        c.value, c.status, c.confidence = ex.value, "extracted", round(conf, 2)
        c.note = "; ".join(x for x in [ex.note, "answer recovered from end of clinician turn" if qa.embedded else "",
                                       f"via parent question '{m.inherited_from}'" if m.inherited_from else "",
                                       "value stated by clinician while measuring" if spoken_by_clinician else ""] if x)
        if s.field_id == "age":
            ctx["age"] = ex.value

    def setv(fid, value, status, conf, note):
        if fid in cells:
            c = cells[fid]
            c.value, c.status, c.confidence, c.note = value, status, conf, note

    def empty(fid):
        v = cells[fid].value
        return v is None or v == []

    # 4. metadata / overrides (facts not in the audio: CR no, participant code…)
    if "participant_code" not in meta:
        pc = participant_code_from_filename(tpath)
        if pc:
            meta["participant_code"] = pc
    for k, v in meta.items():
        if k in cells:
            setv(k, v, "override", 1.0, "supplied in metadata")

    # 5. inference rules
    if empty("sex") and "sex" in cells:
        ex = infer_sex(turns)
        if ex:
            setv("sex", ex.value, "inferred", ex.confidence, ex.note)
    if empty("age") and not empty("dob"):
        d = dt.datetime.strptime(cells["dob"].value, "%d/%m/%Y").date()
        setv("age", ref.year - d.year - ((ref.month, ref.day) < (d.month, d.day)), "derived", 0.8, "from DOB")

    # child answered ⇒ parent is Yes
    for s in specs:
        if s.parent and s.show_if and not empty(s.field_id):
            for pid, val in s.show_if.items():
                if pid in cells and empty(pid) and by_id[pid].values and not isinstance(val, list):
                    if by_id[pid].type != "array":
                        setv(pid, val, "inferred", 0.7, f"implied by answer to {s.field_id}")

    def tobacco_alcohol_consistency():
        if "consume_tobacco_or_alcohol" not in cells:
            return
        tu, al = cells["tobacco_use"].value, cells["alcohol_consumption"].value
        if empty("consume_tobacco_or_alcohol") and (tu in ("Smoked", "Smokeless", "Both") or al in ("Occasional", "Regular")):
            setv("consume_tobacco_or_alcohol", "Y", "inferred", 0.8, "from tobacco/alcohol detail")
        if cells["consume_tobacco_or_alcohol"].value == "N":
            src = cells["consume_tobacco_or_alcohol"]
            conf = round(min(0.8, src.confidence), 2)
            if empty("tobacco_use"):
                setv("tobacco_use", "No", "inferred", conf, "consume_tobacco_or_alcohol = N")
            if empty("alcohol_consumption"):
                setv("alcohol_consumption", "Never", "inferred", conf, "consume_tobacco_or_alcohol = N")

    tobacco_alcohol_consistency()

    # asked but no answer → negative (screening-interview convention), flagged for review
    if opts.implicit_negative:
        for s in specs:
            c = cells[s.field_id]
            if c.status != "unanswered" or s.section not in opts.implicit_negative_sections:
                continue
            if s.is_binary:
                setv(s.field_id, False if s.type == "boolean" else "N", "implicit_negative", 0.4,
                     "question asked, no objection/answer recorded; treated as negative")
            elif s.field_id in L.NEGATIVE_VALUE and s.field_id != "physical_activity":
                setv(s.field_id, L.NEGATIVE_VALUE[s.field_id], "implicit_negative", 0.4,
                     "question asked, no answer recorded; treated as negative")
        tobacco_alcohol_consistency()

    # derived fields
    w, h = cells.get("weight"), cells.get("height")
    if "bmi" in cells and w and h and isinstance(w.value, (int, float)) and isinstance(h.value, (int, float)) and h.value:
        setv("bmi", round(w.value / (h.value / 100) ** 2, 1), "derived", round(min(w.confidence, h.confidence), 2),
             by_id["bmi"].raw.get("formula", "weight/(height/100)^2"))

    # 6. show_if: hide children whose condition is false
    for s in specs:
        if not s.show_if:
            continue
        visible = True
        for pid, val in s.show_if.items():
            pv = cells[pid].value if pid in cells else None
            vals = val if isinstance(val, list) else [val]
            ok = any(v in pv for v in vals) if isinstance(pv, list) else pv in vals
            visible = visible and ok
        c = cells[s.field_id]
        if not visible and c.status != "override":
            if not empty(s.field_id):
                c.note = (c.note + "; " if c.note else "") + f"cleared (hidden by show_if; was {c.value!r})"
            c.value, c.status = _empty_value(s), "hidden"

    # 7. coerce + validate; null any field that violates its own constraint
    record = {s.field_id: cells[s.field_id].value for s in specs}
    errors = validate(record, specs)
    for e in list(errors):
        fid = e.split(":")[0].split("/")[0]
        if fid in cells and not by_id[fid].required:
            c = cells[fid]
            c.note = (c.note + "; " if c.note else "") + f"rejected value {c.value!r}: {e}"
            c.value, c.status = _empty_value(by_id[fid]), "rejected"
    record = {s.field_id: cells[s.field_id].value for s in specs}
    errors = validate(record, specs)

    audit = {
        "transcript": tpath.name,
        "form": schema.get("form_name"),
        "schema_version": schema.get("schema_version"),
        "reference_date": ref.isoformat(),
        "validation_errors": errors,
        "turns": [{"idx": t.idx, "speaker": t.speaker, "orig_label": t.raw_speaker, "relabeled": t.relabeled,
                   "text": t.text} for t in turns],
        "fields": {fid: {k: v for k, v in vars(c).items()} for fid, c in cells.items()},
        "needs_review": sorted(
            [fid for fid, c in cells.items()
             if c.status in ("implicit_negative", "rejected") or
             (c.status in ("extracted", "inferred", "derived") and c.confidence < opts.review_threshold) or
             (by_id[fid].required and c.value in (None, []))],
            key=lambda f: by_id[f].order),
    }
    return record, audit
