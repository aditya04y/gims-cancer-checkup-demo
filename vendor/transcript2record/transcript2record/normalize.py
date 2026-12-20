"""Text normalisation for noisy Hindi (Devanagari) + English ASR output.

Key idea: ASR spells the same word many ways (बिमारी/बीमारी, वुखार/बुखार,
तंबाको/तंबाकू). We map every token to a *phonetic key* that collapses the
common confusions, then compare keys with a tolerant fuzzy match.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Phonetic folding: long→short vowels, drop nasalisation/nukta/halant,
# merge sibilants, retroflex n, v/b (very common ASR swap).
_FOLD = str.maketrans({
    "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ",
    "ै": "े", "ऐ": "ए", "ौ": "ो", "औ": "ओ", "ॉ": "ो", "ऑ": "ओ",
    "ँ": None, "ं": None, "ः": None, "़": None, "्": None,
    "ष": "स", "श": "स", "ण": "न", "ङ": "न", "ञ": "न", "व": "ब",
    "ऋ": "र", "ृ": "र",
})

_TOKEN_RE = re.compile(
    r"[ऀ-ॣ०-ॿ]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|\?"
)


def to_ascii_digits(text: str) -> str:
    t = (text or "").translate(_DEV_DIGITS)
    return re.sub(r"(?<=\d),(?=\d)", "", t)


def fold(token: str) -> str:
    t = unicodedata.normalize("NFD", token)
    t = t.translate(_FOLD)
    return unicodedata.normalize("NFC", t).lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(to_ascii_digits(text or ""))


def ftokens(text: str) -> list[str]:
    return [fold(t) for t in tokenize(text)]


def is_latin(tok: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", tok))


def token_match(a: str, b: str, thr: float = 0.8) -> bool:
    """a, b are folded tokens."""
    if a == b:
        return True
    if is_latin(a) and is_latin(b):
        return len(a) >= 5 and len(b) >= 5 and a[0] == b[0] and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85
    if len(a) >= 4 and len(b) >= 4:
        return difflib.SequenceMatcher(None, a, b).ratio() >= thr
    return False


def phrase_in(phrase_ftoks: list[str], ftoks: list[str], max_gap: int = 1) -> bool:
    """True if the phrase tokens occur in order, allowing <=max_gap filler tokens
    between consecutive phrase tokens (ASR inserts/garbles small words)."""
    if not phrase_ftoks:
        return False
    n = len(ftoks)
    for start in range(n):
        if not token_match(phrase_ftoks[0], ftoks[start]):
            continue
        pos, ok = start, True
        for p in phrase_ftoks[1:]:
            found = False
            for j in range(pos + 1, min(n, pos + 2 + max_gap)):
                if token_match(p, ftoks[j]):
                    pos, found = j, True
                    break
            if not found:
                ok = False
                break
        if ok:
            return True
    return False


def prep_phrase(phrase: str) -> list[str]:
    return ftokens(phrase)


# ---------------------------------------------------------------------------
# Devanagari → Latin transliteration (for names / free text). Simple, with
# schwa deletion, good enough for "राजवाश" → "Rajvash", "नौइडा" → "Nauida".
# ---------------------------------------------------------------------------
_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh",
    "ज": "j", "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh",
    "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p",
    "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l",
    "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_NUKTA_CONS = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "फ": "f", "ड": "r", "ढ": "rh"}
_VOWELS = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e",
           "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri", "ऑ": "o"}
_MATRAS = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai",
           "ो": "o", "ौ": "au", "ृ": "ri", "ॉ": "o"}


def transliterate(text: str) -> str:
    out_words = []
    for word in re.split(r"\s+", text.strip()):
        if not word:
            continue
        if not re.search(r"[ऀ-ॿ]", word):
            out_words.append(word)
            continue
        w = unicodedata.normalize("NFD", word)
        # units: list of [consonant_str, vowel_str or None(inherent), explicit]
        units: list[list] = []
        i = 0
        while i < len(w):
            ch = w[i]
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if ch in _CONS:
                c = _CONS[ch]
                if nxt == "़":
                    c = _NUKTA_CONS.get(ch, c)
                    i += 1
                    nxt = w[i + 1] if i + 1 < len(w) else ""
                units.append([c, "a", False])
            elif ch in _MATRAS and units:
                units[-1][1], units[-1][2] = _MATRAS[ch], True
            elif ch == "्" and units:  # halant
                units[-1][1], units[-1][2] = "", True
            elif ch in "ँं":  # nasal
                if units:
                    units[-1].append("n")
                else:
                    units.append(["", "n", True])
            elif ch in _VOWELS:
                units.append(["", _VOWELS[ch], True])
            i += 1
        # schwa deletion: final inherent a; medial inherent a between V_C and CV
        for k, u in enumerate(units):
            if u[1] == "a" and not u[2] and u[0]:
                if k == len(units) - 1 and len(units) > 1:
                    u[1] = ""
                elif 0 < k < len(units) - 1:
                    prev_has_v = units[k - 1][1] != ""
                    nxt_u = units[k + 1]
                    if prev_has_v and nxt_u[0] and (nxt_u[2] or k + 1 == len(units) - 1):
                        u[1] = ""
        s = "".join(u[0] + u[1] + (u[3] if len(u) > 3 else "") for u in units)
        out_words.append(s)
    return " ".join(out_words)


def title_name(s: str) -> str:
    return " ".join(p[:1].upper() + p[1:] for p in s.split())


def similarity(a: str, b: str) -> float:
    a, b = a.lower().replace("w", "v"), b.lower().replace("w", "v")
    return difflib.SequenceMatcher(None, a, b).ratio()
