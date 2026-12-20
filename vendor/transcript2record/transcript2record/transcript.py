"""Load a diarized transcript (.docx or .txt) into speaker turns.

Expected form (one turn per paragraph/line):
    Clinician: नमस्ते ... आपका नाम क्या है
    Responder: ...
Timestamps like "[00:12]" are stripped; unlabelled lines continue the
previous turn; two-column tables (speaker | text) are also accepted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

CLINICIAN_ALIASES = {"clinician", "doctor", "dr", "interviewer", "physician", "nurse", "asha", "anm",
                     "health worker", "डॉक्टर", "चिकित्सक", "c", "q"}
RESPONDER_ALIASES = {"responder", "respondent", "patient", "participant", "subject", "client", "मरीज",
                     "प्रतिभागी", "r", "p", "a"}

_TS = r"(?:[\[(]?\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?[\])]?\s*[-–]?\s*)?"
LINE_RE = re.compile(rf"^\s*{_TS}([^:：]{{1,30}}?)\s*{_TS}[:：]\s*(.*)$")
GENERIC_SPK = re.compile(r"^(speaker|spk|s)[ _-]?\w+$", re.I)


@dataclass
class Turn:
    idx: int
    raw_speaker: str
    speaker: str          # 'C' clinician, 'R' responder, '?' unknown
    text: str
    relabeled: bool = False
    notes: list[str] = field(default_factory=list)


def _read_lines(path: Path) -> list[str]:
    if path.suffix.lower() == ".docx":
        try:
            import docx  # python-docx
            d = docx.Document(str(path))
            lines = [p.text for p in d.paragraphs]
            for t in d.tables:
                for row in t.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if len(cells) >= 2 and cells[0] and len(cells[0]) <= 30:
                        lines.append(f"{cells[0]}: {' '.join(cells[1:])}")
            return lines
        except ImportError:
            import xml.etree.ElementTree as ET
            import zipfile
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            with zipfile.ZipFile(str(path)) as zf:
                root = ET.fromstring(zf.read("word/document.xml"))
            lines = []
            for p in root.findall(".//w:body/w:p", ns):
                txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                if txt:
                    lines.append(txt)
            for tbl in root.findall(".//w:body/w:tbl", ns):
                for row in tbl.findall("./w:tr", ns):
                    cells = [
                        "".join(t.text or "" for t in c.findall(".//w:t", ns)).strip()
                        for c in row.findall("./w:tc", ns)
                    ]
                    if len(cells) >= 2 and cells[0] and len(cells[0]) <= 30:
                        lines.append(f"{cells[0]}: {' '.join(cells[1:])}")
            return lines
    return path.read_text(encoding="utf-8").splitlines()


def _role(label: str) -> str | None:
    l = label.strip().lower().rstrip(".")
    if l in CLINICIAN_ALIASES:
        return "C"
    if l in RESPONDER_ALIASES:
        return "R"
    if GENERIC_SPK.match(l):
        return "?"
    return None


def load_turns(path: str | Path) -> list[Turn]:
    path = Path(path)
    turns: list[Turn] = []
    for line in _read_lines(path):
        if not line.strip():
            continue
        m = LINE_RE.match(line)
        role = _role(m.group(1)) if m else None
        if m and role is not None:
            turns.append(Turn(len(turns), m.group(1).strip(), role, m.group(2).strip()))
        elif turns:  # continuation line
            turns[-1].text = (turns[-1].text + " " + line.strip()).strip()
        else:
            turns.append(Turn(0, "", "?", line.strip()))
    return turns


def resolve_generic_speakers(turns: list[Turn], question_score) -> None:
    """When labels are SPEAKER_00/SPEAKER_01, call the one that asks more
    questions the clinician."""
    unknown = sorted({t.raw_speaker for t in turns if t.speaker == "?"})
    if not unknown:
        return
    avg = {}
    for spk in unknown:
        ts = [t for t in turns if t.raw_speaker == spk]
        avg[spk] = sum(question_score(t.text) for t in ts) / max(1, len(ts))
    clin = max(avg, key=avg.get)
    for t in turns:
        if t.speaker == "?":
            t.speaker = "C" if t.raw_speaker == clin else "R"
