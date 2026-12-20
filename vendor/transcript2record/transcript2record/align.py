"""Field ↔ question alignment.

score(f, q) = Σ weights of f's cue phrases found in question q   (lexical evidence)
            − λ · |expected_pos(f) − pos(q)|                       (order prior)

The order prior encodes that interviewers follow the paper form roughly in
order; it disambiguates questions that share words (e.g. "लंबी बिमारी" in both
the past-medical-history and chronic-illness questions). Several fields may
map to one question (a combined "tobacco or alcohol?" question), and child
fields without their own question inherit their parent's.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import lexicon as L
from .dialogue import QA
from .normalize import ftokens, phrase_in, prep_phrase
from .schema import FieldSpec


@dataclass
class Match:
    field_id: str
    qa_index: int | None
    score: float
    inherited_from: str | None = None


def _compile(spec: dict) -> dict:
    return {
        "cues": [(prep_phrase(p), 1 + 0.5 * (len(p.split()) - 1)) for p in spec.get("cues", [])],
        "requires": [[prep_phrase(p) for p in grp] for grp in spec.get("requires", [])],
        "forbid": [prep_phrase(p) for p in spec.get("forbid", [])],
        "inherit": spec.get("inherit"),
    }


COMPILED = {fid: _compile(s) for fid, s in L.FIELD_CUES.items()}


def lexical_score(fid: str, text: str) -> float:
    c = COMPILED[fid]
    ft = ftokens(text)
    if any(phrase_in(p, ft) for p in c["forbid"]):
        return 0.0
    for grp in c["requires"]:
        if not any(phrase_in(p, ft) for p in grp):
            return 0.0
    return sum(w for p, w in c["cues"] if phrase_in(p, ft))


def align(specs: list[FieldSpec], qas: list[QA], lam: float = 1.5,
          min_lex: float = 1.0, min_total: float = 0.25) -> dict[str, Match]:
    ids = [s.field_id for s in specs]
    # askable units in form order (object containers like bp count once)
    askable: list[str] = []
    for s in specs:
        key = s.field_id if s.field_id in COMPILED else L.CUE_ALIAS.get(s.field_id)
        if s.field_id in COMPILED and s.field_id not in askable:
            askable.append(s.field_id)
        elif key in COMPILED and key not in askable and key not in ids:
            askable.append(key)          # container (bp)
    nA, nQ = max(1, len(askable) - 1), max(1, len(qas) - 1)

    best: dict[str, Match] = {}
    for ai, fid in enumerate(askable):
        exp = ai / nA
        cand = None
        for qi, qa in enumerate(qas):
            lex = lexical_score(fid, qa.question)
            if lex < min_lex:
                continue
            total = lex - lam * abs(exp - qi / nQ)
            if total >= min_total and (cand is None or total > cand.score):
                cand = Match(fid, qi, total)
        best[fid] = cand or Match(fid, None, 0.0)

    result: dict[str, Match] = {}
    for s in specs:
        fid = s.field_id
        m = best.get(fid)
        alias = L.CUE_ALIAS.get(fid) or (COMPILED.get(fid, {}).get("inherit"))
        # inherit only when declared (CUE_ALIAS / "inherit") or the field has no cues of its own
        if not alias and fid not in COMPILED and s.parent:
            alias = s.parent
        if (m is None or m.qa_index is None) and alias:
            src = alias
            pm = best.get(src)
            if pm and pm.qa_index is not None:
                m = Match(fid, pm.qa_index, pm.score, inherited_from=src)
        result[fid] = m or Match(fid, None, 0.0)
    return result


def text_after_cue(fid: str, text: str) -> str | None:
    """Substring of `text` starting at the first cue of `fid` (used for values the
    clinician states while measuring, e.g. 'BP 130 by 86, pulse 78')."""
    from .normalize import fold, token_match, tokenize
    c = COMPILED.get(fid)
    if not c:
        return None
    toks = tokenize(text)
    ft = [fold(t) for t in toks]
    for i, t in enumerate(ft):
        if any(p and token_match(p[0], t) for p, _ in c["cues"]):
            return " ".join(toks[i + 1:])
    return None
