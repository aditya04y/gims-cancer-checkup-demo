"""Value extraction + normalisation from an answer string, driven by the field's
schema type and, where needed, field-specific parsers.

Every extractor returns Extraction(value, confidence, note) or None.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from . import lexicon as L
from .normalize import (fold, ftokens, is_latin, phrase_in, prep_phrase, similarity,
                        title_name, to_ascii_digits, tokenize, transliterate)
from .numbers import as_int_if_whole, digit_strings, number_values
from .schema import FieldSpec


@dataclass
class Extraction:
    value: object
    confidence: float
    note: str = ""


_NEG = {fold(w) for w in L.NEG_WORDS}
_AFF = {fold(w) for w in L.AFF_WORDS}
_STOP = {fold(w) for w in L.STOPWORDS}


def _lex(d: dict[str, list[str]]):
    return [(canon, [prep_phrase(v) for v in variants]) for canon, variants in d.items()]


VALUE_LEX = {k: _lex(v) for k, v in L.VALUE_LEX.items()}
PLACES, EDUCATION, OCCUPATION = _lex(L.PLACES), _lex(L.EDUCATION), _lex(L.OCCUPATION)


def lex_hits(lex, text, max_gap=0) -> list[str]:
    ft = ftokens(text)
    return [canon for canon, vs in lex if any(phrase_in(v, ft, max_gap) for v in vs)]


def polarity(text: str) -> str | None:
    ft = ftokens(text)
    if any(t in _NEG for t in ft):
        return "N"
    if any(t in _AFF for t in ft):
        return "Y"
    return None


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if fold(t) not in _STOP and t != "?"]


# --------------------------------------------------------------------------- numbers
def _in_range(fid, v, spec):
    lo, hi = L.RANGES.get(fid, (float("-inf"), float("inf")))
    if spec.minimum is not None:
        lo = max(lo, spec.minimum)
    if spec.maximum is not None:
        hi = min(hi, spec.maximum)
    return lo <= v <= hi


def extract_number(spec: FieldSpec, text: str):
    vals = number_values(text)
    if spec.field_id == "monthly_fam_income":
        scaled = [v for v in vals if v["scaled"]]
        pool = scaled or vals
        if not pool:
            return None
        v = max(pool, key=lambda x: x["value"])
        note = f"spoken '{v['raw']}' → {as_int_if_whole(v['value'])}" if v["scaled"] else ""
        return Extraction(as_int_if_whole(v["value"]), 0.85 if v["scaled"] else 0.7, note)
    for v in vals:
        if _in_range(spec.field_id, v["value"], spec):
            val = int(round(v["value"])) if spec.type == "integer" else as_int_if_whole(v["value"])
            return Extraction(val, 0.9)
    return None


def extract_height(text: str):
    t = to_ascii_digits(text).lower()
    m = re.search(r"(\d)\s*(?:'|ft|feet|foot|फुट|फीट|फ़ीट)\s*(\d{1,2})?", t)
    if m:
        ft_, inch = int(m.group(1)), int(m.group(2) or 0)
        return Extraction(round((ft_ * 12 + inch) * 2.54, 1), 0.9, f"{ft_}'{inch}\" → cm")
    for s in re.findall(r"\d+(?:\.\d+)?", t):
        v = float(s)
        if 100 <= v <= 230:
            return Extraction(as_int_if_whole(v), 0.9, "cm")
        if "." in s and 4 <= v < 8:
            ft_, inch = s.split(".")
            inch = int(inch)
            if inch <= 11:
                return Extraction(round((int(ft_) * 12 + inch) * 2.54, 1), 0.75, f"'{s}' read as {ft_}'{inch}\"")
        if re.fullmatch(r"[4-7]\d", s):
            return Extraction(round((int(s[0]) * 12 + int(s[1])) * 2.54, 1), 0.7,
                              f"'{s}' read as {s[0]}'{s[1]}\" (feet-inches spoken without unit)")
        if re.fullmatch(r"[4-7](0\d|1[01])", s):
            return Extraction(round((int(s[0]) * 12 + int(s[1:])) * 2.54, 1), 0.7,
                              f"'{s}' read as {s[0]}'{int(s[1:])}\"")
    return None


def extract_bp(text: str, which: str):
    t = to_ascii_digits(text).lower()
    m = re.search(r"(\d{2,3})\s*(?:/|by|बाय|बटा|over|पर)\s*(\d{2,3})", t)
    nums = [int(m.group(1)), int(m.group(2))] if m else [int(x) for x in re.findall(r"\d{2,3}", t)[:2]]
    if len(nums) < 2:
        return None
    sys_, dia = max(nums), min(nums)
    return Extraction(sys_ if which == "sys" else dia, 0.85 if m else 0.6)


def extract_phone(spec: FieldSpec, text: str):
    t = to_ascii_digits(text)
    t = re.sub(r"\b(?:double|डबल)\s*(\d)", lambda m: m.group(1) * 2, t, flags=re.I)
    t = re.sub(r"\b(?:triple|ट्रिपल)\s*(\d)", lambda m: m.group(1) * 3, t, flags=re.I)
    digits = "".join(digit_strings(t))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if spec.pattern and re.fullmatch(spec.pattern, digits):
        return Extraction(digits, 0.9, "digit groups joined" if len(digit_strings(t)) > 1 else "")
    return Extraction(None, 0.0, f"phone-like digits '{digits}' fail pattern") if digits else None


# --------------------------------------------------------------------------- dates
def _months_in(text):
    ft = ftokens(text)
    for m, names in L.HINDI_MONTHS.items():
        if any(fold(n) in ft for n in names):
            return m
    return None


def _age_at(dob: dt.date, ref: dt.date) -> int:
    return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))


def extract_dob(text: str, age: int | None, ref: dt.date):
    t = to_ascii_digits(text)
    m = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})", t)
    cands: list[tuple[int, int, int]] = []
    note = ""
    if m:
        cands = [(int(m.group(1)), int(m.group(2)), int(m.group(3)))]
    else:
        ds = re.findall(r"\d+", t)
        years = [i for i, d in enumerate(ds) if re.fullmatch(r"(19|20)\d\d", d)]
        if not years:
            # Handle compact spoken 4-6 digit DMYY / DDMMYY tokens such as '3195' -> 03/01/1995
            if len(ds) == 1 and re.fullmatch(r"\d{4,6}", ds[0]):
                s = ds[0]
                yy = int(s[-2:])
                century = 2000 if yy <= (ref.year % 100) else 1900
                year = century + yy
                rem = s[:-2]
                if len(rem) == 2:
                    cands = [(int(rem[0]), int(rem[1]), year)]
                elif len(rem) == 3:
                    cands = [(int(rem[0]), int(rem[1:]), year), (int(rem[:2]), int(rem[2]), year)]
                elif len(rem) == 4:
                    cands = [(int(rem[:2]), int(rem[2:]), year)]
                note = f"'{s}' read with 2-digit year '{yy}'"
            else:
                return None
        else:
            yi = years[-1]
            year, before = int(ds[yi]), ds[:yi]
            month = _months_in(text)
            if month and before:
                cands = [(int(before[-1]), month, year)]
            elif len(before) >= 2:
                cands = [(int(before[-2]), int(before[-1]), year)]
            elif len(before) == 1:
                s = before[0]
                if len(s) == 2:
                    cands = [(int(s[0]), int(s[1]), year)]
                    note = f"'{s} {year}' read as day {s[0]}, month {s[1]} (ASR merged digits)"
                elif len(s) == 3:
                    cands = [(int(s[0]), int(s[1:]), year), (int(s[:2]), int(s[2]), year)]
                    note = f"'{s}' split ambiguously"
                elif len(s) == 4:
                    cands = [(int(s[:2]), int(s[2:]), year)]
    valid = []
    for d, mth, y in cands:
        try:
            valid.append(dt.date(y, mth, d))
        except ValueError:
            pass
    if not valid:
        return None
    if age is not None:
        consistent = [v for v in valid if abs(_age_at(v, ref) - age) <= 1]
        if consistent:
            v = consistent[0]
            conf = 0.8 if not note else 0.65
            return Extraction(v.strftime("%d/%m/%Y"), conf, (note + "; " if note else "") +
                              f"consistent with stated age {age}")
        return Extraction(valid[0].strftime("%d/%m/%Y"), 0.4,
                          (note + "; " if note else "") + f"CONFLICT with stated age {age}")
    return Extraction(valid[0].strftime("%d/%m/%Y"), 0.6 if note else 0.75, note)


# --------------------------------------------------------------------------- free text
def extract_name(text: str, hint: str | None):
    toks = _content_tokens(text)
    if not toks:
        return None
    raw = " ".join(toks[:4])
    latin = title_name(transliterate(raw)) if not all(is_latin(t) for t in toks[:4]) else title_name(raw)
    if hint:
        sim = similarity(latin.split()[0], hint.split()[0])
        if latin[:1].lower() == hint[:1].lower() and sim >= 0.4:
            return Extraction(hint, 0.75, f"ASR '{raw}' (≈{latin}) reconciled with name hint '{hint}' (sim {sim:.2f})")
        return Extraction(latin, 0.4, f"name hint '{hint}' did not match ASR '{raw}' (sim {sim:.2f})")
    return Extraction(latin, 0.5, f"transliterated from ASR '{raw}' — verify spelling")


def extract_address(text: str):
    hits = lex_hits(PLACES, text, max_gap=0)
    if hits:
        return Extraction(hits[0], 0.85)
    toks = _content_tokens(text)
    return Extraction(title_name(transliterate(" ".join(toks))), 0.4, "transliterated, not in gazetteer") if toks else None


def _latin_terms(text):
    return [t for t in tokenize(text) if is_latin(t) and fold(t) not in _STOP]


def extract_categorical_free(text: str, lex):
    latin = [t for t in _latin_terms(text) if t.isupper() or len(t) > 2]
    if latin:
        return Extraction(" ".join(latin), 0.85)
    hits = lex_hits(lex, text, max_gap=0)
    if hits:
        return Extraction(hits[0], 0.8)
    toks = _content_tokens(text)
    return Extraction(transliterate(" ".join(toks)), 0.4, "transliterated free text") if toks else None


def extract_duration(text: str):
    t = to_ascii_digits(text)
    vals = number_values(text)
    unit = None
    ft = ftokens(text)
    for u, names in (("years", ["साल", "वर्ष", "year", "years", "बरस"]),
                     ("months", ["महीने", "महीना", "month", "months"]),
                     ("weeks", ["हफ्ते", "week", "weeks"])):
        if any(fold(n) in ft for n in names):
            unit = u
            break
    if vals and unit:
        return Extraction(f"{as_int_if_whole(vals[0]['value'])} {unit}", 0.8)
    return None


def extract_duration_bucket(text: str):
    d = extract_duration(text)
    if not d:
        return None
    n, unit = d.value.split()
    years = float(n) / (12 if unit == "months" else 52 if unit == "weeks" else 1)
    b = "<5 years" if years < 5 else "5-10 years" if years <= 10 else ">10 years"
    return Extraction(b, 0.8, f"{d.value} → {b}")


# --------------------------------------------------------------------------- dispatcher
def extract(spec: FieldSpec, answer: str, ctx: dict):
    fid = spec.field_id
    if not answer:
        return None
    if fid == "name":
        return extract_name(answer, ctx.get("name_hint"))
    if fid == "foh_name":
        r = extract_name(answer, None)
        return r
    if fid == "address":
        return extract_address(answer)
    if fid == "education":
        return extract_categorical_free(answer, EDUCATION)
    if fid == "occupation":
        return extract_categorical_free(answer, OCCUPATION)
    if fid in ("self_mobile_no", "foh_mobile_no"):
        return extract_phone(spec, answer)
    if fid == "dob":
        return extract_dob(answer, ctx.get("age"), ctx["ref_date"])
    if fid == "height":
        return extract_height(answer)
    if fid == "bp_systolic":
        return extract_bp(answer, "sys")
    if fid == "bp_diastolic":
        return extract_bp(answer, "dia")
    if fid == "tobacco_duration":
        return extract_duration_bucket(answer)
    if fid in ("pmh_duration", "tobacco_alcohol_duration"):
        return extract_duration(answer)
    if fid == "pmh_other_specify":
        ft = ftokens(answer)
        for canon, vs in VALUE_LEX["pmh_conditions"]:
            if canon == "Other":
                for v, raw in zip(vs, L.VALUE_LEX["pmh_conditions"]["Other"]):
                    if phrase_in(v, ft, 0):
                        return Extraction(raw, 0.7)
        return None
    if fid == "family_history_specify":
        if polarity(answer) == "Y" or len(_content_tokens(answer)) > 1:
            toks = _content_tokens(answer)
            toks = [t for t in toks if fold(t) not in _AFF]
            return Extraction(transliterate(" ".join(toks)), 0.5, "free text") if toks else None
        return None
    if fid == "health_insurance_other":
        hits = lex_hits(VALUE_LEX["health_insurance"], answer)
        if "Other" in hits:
            lat = _latin_terms(answer)
            return Extraction(" ".join(lat) or transliterate(answer), 0.6)
        return None

    if spec.type in ("integer", "number"):
        return extract_number(spec, answer)

    if spec.type == "array":
        lex = VALUE_LEX.get(fid)
        hits = lex_hits(lex, answer) if lex else []
        hits = [h for h in spec.values or [] if h in hits]
        if hits:
            return Extraction(hits, 0.85)
        if polarity(answer) == "N":
            return Extraction([], 0.7)
        return None

    if spec.is_binary:
        p = polarity(answer)
        if p is None:
            return None
        val = (p == "Y") if spec.type == "boolean" else p
        return Extraction(val, 0.85)

    if spec.values:  # enumerated string
        lex = VALUE_LEX.get(fid)
        if lex:
            hits = lex_hits(lex, answer)
            if fid == "tobacco_use" and {"Smoked", "Smokeless"} <= set(hits):
                return Extraction("Both", 0.8)
            if hits:
                return Extraction(hits[0], 0.85)
        p = polarity(answer)
        if fid in L.POLARITY_MAP and p:
            return Extraction(L.POLARITY_MAP[fid][p], 0.85, f"yes/no answer '{answer}' → {L.POLARITY_MAP[fid][p]}")
        if p == "N" and fid in L.NEGATIVE_VALUE:
            return Extraction(L.NEGATIVE_VALUE[fid], 0.8, "negative answer")
        if p == "Y" and lex and ctx.get("question"):
            q_hits = lex_hits(lex, ctx["question"])
            if len(q_hits) == 1:
                return Extraction(q_hits[0], 0.7, f"yes answer confirmed '{q_hits[0]}' from question")
        # direct match of a schema value spoken verbatim
        for v in spec.values:
            if fold(v) in ftokens(answer):
                return Extraction(v, 0.8)
        return None

    # free string
    toks = _content_tokens(answer)
    return Extraction(" ".join(toks), 0.5, "verbatim") if toks else None


def infer_sex(turns) -> Extraction | None:
    fem = [prep_phrase(p) for p in L.FEMALE_CUES]
    mal = [prep_phrase(p) for p in L.MALE_CUES]
    f = m = 0
    ev = []
    for t in turns:
        ft = ftokens(t.text)
        if t.speaker == "C":
            for p, raw in zip(fem, L.FEMALE_CUES):
                if phrase_in(p, ft, 0):
                    f += 1; ev.append(raw)
            for p, raw in zip(mal, L.MALE_CUES):
                if phrase_in(p, ft, 0):
                    m += 1; ev.append(raw)
        else:  # responder self-reference: "करती हूँ" / "रहने वाली हूँ" (F) vs "करता हूँ" / "रहने वाला हूँ" (M)
            toks = tokenize(t.text)
            for a, b in zip(toks, toks[1:]):
                if fold(b) in (fold("हूं"), fold("हूँ"), "हु"):
                    if a.endswith(("ती", "वाली", "रही")):
                        f += 1; ev.append(a + " " + b)
                    elif a.endswith(("ता", "वाला", "रहा")):
                        m += 1; ev.append(a + " " + b)
    if f == m:
        return None
    val = "F" if f > m else "M"
    conf = min(0.9, 0.5 + 0.15 * abs(f - m))
    return Extraction(val, conf, "inferred from address terms/grammar: " + ", ".join(dict.fromkeys(ev)))
