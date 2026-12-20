"""Spoken-number parsing for Hindi/Hinglish/English: "तू लेक्स" → 200000,
"डेढ़ लाख" → 150000, "पैंतीस" → 35, "fifty thousand" → 50000."""
from __future__ import annotations

import re

from .normalize import fold, tokenize

_UNITS_RAW = {
    "शून्य": 0, "zero": 0,
    "एक": 1, "one": 1, "दो": 2, "two": 2, "तीन": 3, "three": 3, "थ्री": 3, "चार": 4, "four": 4,
    "पांच": 5, "पाँच": 5, "five": 5, "छह": 6, "छः": 6, "छे": 6, "छै": 6, "six": 6, "सात": 7, "seven": 7,
    "आठ": 8, "eight": 8, "नौ": 9, "nine": 9, "दस": 10, "ten": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13,
    "चौदह": 14, "पंद्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18, "उन्नीस": 19, "बीस": 20, "twenty": 20,
    "पच्चीस": 25, "तीस": 30, "thirty": 30, "पैंतीस": 35, "चालीस": 40, "forty": 40, "पैंतालीस": 45,
    "पचास": 50, "fifty": 50, "पचपन": 55, "साठ": 60, "sixty": 60, "पैंसठ": 65, "सत्तर": 70, "seventy": 70,
    "पचहत्तर": 75, "अस्सी": 80, "eighty": 80, "नब्बे": 90, "ninety": 90,
    "डेढ़": 1.5, "डेढ": 1.5, "ढाई": 2.5, "साढ़े": None,
}
# Words that are numbers only when a multiplier follows ("तू" also means "you").
_AMBIG_RAW = {"तू": 2, "टू": 2, "तु": 2, "फाइव": 5, "वन": 1}
_MULT_RAW = {
    "सौ": 100, "hundred": 100, "हंड्रेड": 100,
    "हजार": 1000, "हज़ार": 1000, "thousand": 1000, "k": 1000, "थाउजेंड": 1000,
    "लाख": 100000, "लाखा": 100000, "लेक्स": 100000, "लेक": 100000, "लैक": 100000, "लैक्स": 100000,
    "लाक": 100000, "lakh": 100000, "lakhs": 100000, "lac": 100000, "lacs": 100000,
    "करोड़": 10000000, "करोड": 10000000, "crore": 10000000,
}
UNITS = {fold(k): v for k, v in _UNITS_RAW.items() if v is not None}
AMBIG = {fold(k): v for k, v in _AMBIG_RAW.items()}
MULT = {fold(k): v for k, v in _MULT_RAW.items()}
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def number_values(text: str) -> list[dict]:
    """Return spoken numbers in order: [{'value': float, 'scaled': bool, 'raw': str}].
    Consecutive number words with a multiplier are combined; plain numbers
    separated by spaces stay separate ("35 1995" → 35, 1995)."""
    toks = tokenize(text)
    out: list[dict] = []
    group: list[tuple[str, float, str]] = []  # (kind, value, raw)

    def flush():
        nonlocal group
        if not group:
            return
        if any(k == "mult" for k, _, _ in group):
            total, cur, raws = 0.0, 0.0, []
            for k, v, r in group:
                raws.append(r)
                if k == "mult":
                    total += (cur or 1) * v
                    cur = 0
                else:
                    cur += v
            total += cur
            out.append({"value": total, "scaled": True, "raw": " ".join(raws)})
        else:
            for k, v, r in group:
                if k == "num":
                    out.append({"value": v, "scaled": False, "raw": r})
        group = []

    for i, t in enumerate(toks):
        f = fold(t)
        nxt = fold(toks[i + 1]) if i + 1 < len(toks) else ""
        if _NUM_RE.fullmatch(t):
            group.append(("num", float(t), t))
        elif f in UNITS:
            group.append(("num", float(UNITS[f]), t))
        elif f in AMBIG and nxt in MULT:
            group.append(("num", float(AMBIG[f]), t))
        elif f in MULT and group:
            group.append(("mult", float(MULT[f]), t))
        elif f in MULT and f != "k":
            group.append(("mult", float(MULT[f]), t))
        else:
            flush()
    flush()
    return out


def digit_strings(text: str) -> list[str]:
    from .normalize import to_ascii_digits
    return re.findall(r"\d+", to_ascii_digits(text))


def as_int_if_whole(x: float):
    return int(x) if float(x).is_integer() else x
