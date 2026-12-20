"""Dialogue structure: diarization repair (Viterbi over speaker roles) and
question→answer segmentation.

Diarization in ASR transcripts is often wrong for short turns ("64" labelled
as the clinician, "और height" labelled as the responder). We treat the
diarizer's label as a *noisy observation* and decode the most likely role
sequence with a 2-state HMM whose emissions come from lexical features
(question-likeness vs answer-likeness) and whose transitions prefer the
Q→A alternation of an interview.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import lexicon as L
from .normalize import fold, ftokens, phrase_in, prep_phrase, token_match
from .transcript import Turn

_INTERROG = [fold(w) for w in L.INTERROGATIVES]
_SECOND = {fold(w) for w in L.SECOND_PERSON}
_FIRST = {fold(w) for w in L.FIRST_PERSON}
_NEG = {fold(w) for w in L.NEG_WORDS}
_AFF = {fold(w) for w in L.AFF_WORDS}
_ALL_CUES = [prep_phrase(p) for spec in L.FIELD_CUES.values() for p in spec.get("cues", [])]
_ALL_VALUES = [prep_phrase(p) for lex in (list(L.VALUE_LEX.values()) + [L.PLACES, L.EDUCATION, L.OCCUPATION])
               for variants in lex.values() for p in variants]


def _content(ft):
    return [t for t in ft if t != "?"]


def has_cue(ft) -> bool:
    return any(phrase_in(p, ft) for p in _ALL_CUES)


def question_score(text: str) -> float:
    ft = ftokens(text)
    n = len(_content(ft))
    q = 0.0
    if "?" in text:
        q += 2
    if any(token_match(t, i) for t in ft for i in _INTERROG):
        q += 1.5
    if any(t in _SECOND for t in ft):
        q += 1
    cue = has_cue(ft)
    if cue:
        q += 1
    if n >= 6:
        q += 0.5
    if ft and ft[0] in (fold("और"), "and") and n <= 4 and cue:
        q += 1   # elliptical follow-up: "और height?"
    return q


def answer_score(text: str) -> float:
    ft = _content(ftokens(text))
    n = len(ft)
    if n == 0:
        return 0.0
    a = 0.0
    interrog = any(token_match(t, i) for t in ft for i in _INTERROG)
    cue = has_cue(ft)
    if sum(t[0].isdigit() for t in ft) / n >= 0.5:
        a += 3
    if n <= 3 and not interrog and not cue:
        a += 1.5
    if any(t in _NEG or t in _AFF for t in ft):
        a += 1
    if any(phrase_in(p, ft, 0) for p in _ALL_VALUES):
        a += 1
    if any(t in _FIRST for t in ft):
        a += 1
    if any(t in _SECOND for t in ft):
        a -= 1
    return a


def repair_diarization(turns: list[Turn], label_trust: float = 0.8) -> None:
    """Viterbi decode roles C/R. Mutates turns (speaker, relabeled)."""
    if not turns:
        return
    states = ["C", "R"]
    trans = {("C", "C"): 0.4, ("C", "R"): 0.6, ("R", "C"): 0.8, ("R", "R"): 0.2}
    lt, lf = math.log(label_trust), math.log(1 - label_trust)

    def emit(t: Turn, s: str) -> float:
        e = question_score(t.text) if s == "C" else answer_score(t.text)
        if t.speaker in ("C", "R"):
            e += lt if t.speaker == s else lf
        return e

    V = [{s: (math.log(0.7 if s == "C" else 0.3) + emit(turns[0], s), None) for s in states}]
    for t in turns[1:]:
        row = {}
        for s in states:
            best = max(states, key=lambda p: V[-1][p][0] + math.log(trans[(p, s)]))
            row[s] = (V[-1][best][0] + math.log(trans[(best, s)]) + emit(t, s), best)
        V.append(row)
    s = max(states, key=lambda x: V[-1][x][0])
    path = [s]
    for k in range(len(V) - 1, 0, -1):
        s = V[k][s][1]
        path.append(s)
    path.reverse()
    for t, s in zip(turns, path):
        if t.speaker != s:
            t.notes.append(f"diarization: {t.speaker}->{s}")
            t.relabeled = True
            t.speaker = s


# ---------------------------------------------------------------------------
@dataclass
class QA:
    q_turn: int                      # index of clinician turn
    question: str
    answer_turns: list[int] = field(default_factory=list)
    answer: str = ""
    embedded: bool = False           # answer recovered from the tail of the question turn


_TAIL_NEG = re.compile(r"(?:कोई\s+)?(?:नहीं|नही)\s*[।.]?\s*$")


def segment(turns: list[Turn]) -> list[QA]:
    """Each clinician turn opens a question; following responder turns are its
    answer. If no responder turn follows, look for an answer that the
    diarizer glued onto the end of the clinician turn ("...कोई नहीं")."""
    qas: list[QA] = []
    for i, t in enumerate(turns):
        if t.speaker != "C":
            continue
        qa = QA(t.idx, t.text)
        j = i + 1
        while j < len(turns) and turns[j].speaker == "R":
            qa.answer_turns.append(turns[j].idx)
            j += 1
        qa.answer = " ".join(turns[k].text for k in qa.answer_turns).strip()
        if not qa.answer:
            toks = t.text.split()
            m = _TAIL_NEG.search(t.text)
            if m and "?" not in t.text and len(toks) >= 4:
                prefix = t.text[:m.start()].split()
                before = prefix[-1] if prefix else ""
                if fold(before) not in (fold("तो"), fold("क्या")):
                    qa.answer, qa.embedded = m.group(0).strip(), True
        qas.append(qa)
    return qas
