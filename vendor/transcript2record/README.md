# transcript2record

Turn a diarized Hindi/Hinglish clinician–responder interview transcript (`.docx` or `.txt`) into a JSON record that validates against a form schema. Every value comes with evidence and a confidence score.

The approach is rule-based and deterministic: no model downloads and no network calls. See **METHOD.md** for the algorithm.

## Install

```bash
pip install python-docx jsonschema          # pytest for the tests
```

## Run

```bash
python -m transcript2record examples/Swarnima.docx examples/cancer_checkup_schema.json \
    -o examples/output/swarnima_record.json \
    --meta examples/swarnima_meta.json \
    --gold examples/swarnima_record.json \
    --reference-date 2025-11-25 \
    --emit-json-schema examples/output/cancer_checkup.schema.json
```

**Outputs**

- `swarnima_record.json`: the record.
- `swarnima_record.audit.json`: the repaired turns, and for each field its status, confidence, question/answer turns and notes, plus a `needs_review` list.
- `--emit-json-schema`: the compiled JSON Schema (2020-12).

**Options**

| Option | Purpose |
|---|---|
| `--meta file.json` | Facts not spoken in the audio (participant_code, cr_no, form_date, corrected names). These override extracted values. |
| `--name-hint auto\|none\|<Name>` | `auto` takes the name from the transcript filename (e.g. `Swarnima.docx`) and uses it to correct the ASR spelling of the participant's name. |
| `--no-implicit-negative` | Leave asked-but-unanswered screening questions null instead of N. |
| `--reference-date` | Date used for the age/DOB consistency check. |

**From Python**

```python
from transcript2record import run, Options
record, audit = run("Swarnima.docx", "cancer_checkup_schema.json", meta={"participant_code": "Pt-2"})
```

## Input format

One turn per paragraph or line: `Clinician: …` / `Responder: …`.

- **Speaker labels:** aliases are also accepted (Doctor/Interviewer, Patient/Respondent), and so are generic `SPEAKER_00` / `SPEAKER_01`.
- **Timestamps** such as `[00:12]` are stripped.
- **Unlabelled lines** continue the previous turn.
- **Two-column tables** (speaker | text) in a `.docx` also work.

## Layout

```
transcript2record/
  transcript.py   load .docx/.txt → turns
  normalize.py    phonetic folding, fuzzy phrase match, transliteration
  numbers.py      spoken numbers (हज़ार/लाख/करोड़, डेढ़/ढाई, ASR variants)
  dialogue.py     diarization repair (Viterbi) + Q/A segmentation
  align.py        field ↔ question alignment (cue score + order prior)
  extractors.py   type/field-specific value parsers, sex inference
  lexicon.py      all domain vocabulary (edit this to adapt)
  schema.py       flatten form schema, compile to JSON Schema, validate
  pipeline.py     orchestration, inference rules, show_if cleanup, audit
  evaluate.py     field-level comparison with a reference record
tests/            pytest: Swarnima reference + synthetic interview + parser units
examples/         schema, Swarnima transcript/reference/meta, synthetic transcript, outputs
```

## Tests

```bash
python -m pytest -q
```
