"""Few-Shot Multimodal Document Understanding for Clinical Checkup Forms.

Extracts all 53 structured entity key-value pairs from clinical form photos
using Section-Cropped Leave-One-Out Few-Shot OpenAI Vision prompting
(`gpt-4.1-2025-04-14`, `detail="high"`), with verbatim raw visual evidence,
extraction method metadata, deterministic post-processing, and JSON Schema
Draft 2020-12 validation via `transcript2record.schema`.

Architecture:
Instead of compressing an entire dense form page into a single vision call
(which induces line-shift errors and prior hallucination on small handwriting),
each form is processed across 3 overlapping horizontal section bands:
1. Band 1 (`0.00..0.54`): Header, Demographics, ClinAnthroIndicators (25 keys)
2. Band 2 (`0.26..0.78`): History, RiskFactors (17 keys)
3. Band 3 (`0.55..1.00`): GeneralSymptoms, OralCancer (11 keys)

Zero-Leakage Few-Shot Routing:
- `ManojKumar.jpeg`: 1-shot using `Swarnima.jpeg` (`swarnima_record.json`).
- `Swarnima.jpeg`: 1-shot using `ManojKumar.jpeg` (non-eval photo exemplar).
- `Praveen.jpeg`, `Priyanshi.jpeg`, `Uday.jpeg`: 2-shot (`Swarnima` + `ManojKumar`).
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
TRANSCRIPT2RECORD_ROOT = next(
    (
        p for p in (
            BASE_DIR / "vendor" / "transcript2record",
            BASE_DIR / "transcript2record",
            BASE_DIR.parent / "transcript2record",
        )
        if p.exists()
    ),
    BASE_DIR / "vendor" / "transcript2record",
)
if str(TRANSCRIPT2RECORD_ROOT) not in sys.path:
    sys.path.insert(0, str(TRANSCRIPT2RECORD_ROOT))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from process_audio_dataset import build_clients, parse_llm_json_response
from transcript2record.evaluate import compare as compare_records
from transcript2record.schema import FieldSpec, flatten, load_schema, validate

SCHEMA_PATH = BASE_DIR / "cancer_checkup_schema.json"
PHOTOS_DIR = BASE_DIR / "clinincal photos"
OUTPUT_DIR = BASE_DIR / "clinical_photos_ground_truth"
SWARNIMA_GOLD_PATH = TRANSCRIPT2RECORD_ROOT / "examples" / "swarnima_record.json"
VLM_MODEL = "gpt-4.1-2025-04-14"

SECTION_BANDS: list[dict[str, Any]] = [
    {
        "name": "Band_1A_Header_Demographics",
        "sections": {"Header", "Demographics"},
        "y_range": (0.00, 0.42),
        "notes": (
            "Read handwritten names, addresses, parent/husband names, digits, and units character-by-character "
            "and digit-by-digit BEFORE normalizing `value`. Never substitute common names/places from memory. "
            "If `(DOB:   /   /   )` has nothing handwritten inside the blanks (only printed slashes), set `raw_visual_text: \"[blank]\"` and `value: null`. "
            "CRITICAL FOR MOBILE NUMBERS: (1) Indian mobile numbers have EXACTLY 10 digits matching `^[6-9][0-9]{9}$`; "
            "count every digit left-to-right so thin or touching digits (`9`, `5`, `1`, `4`) are never dropped. "
            "(2) Check strictly which horizontal printed row holds the digits: Row 3 (`3. Address: ___  Mob: ___`) "
            "maps ONLY to `self_mobile_no`; Row 4 (`4. Father's/Husband's Name: ___  Mob: ___`) maps ONLY to `foh_mobile_no`. "
            "If Row 3's `Mob:` blank is empty and digits sit on Row 4's `Mob:` blank, output `self_mobile_no: null` and populate `foh_mobile_no`. "
            "Leave all unmarked fields null."
        ),
    },
    {
        "name": "Band_1B_ClinAnthroIndicators",
        "sections": {"ClinAnthroIndicators"},
        "y_range": (0.20, 0.48),
        "notes": (
            "Read Weight, Height (with exact feet/inches quotes e.g. `5'2\"` or cm), BMI, Pulse, RR, "
            "and BP strictly from the Clinical and Anthropometric Indicators row. Look carefully at curved digits (`5` vs `6`). Leave unmarked fields null."
        ),
    },
    {
        "name": "Band_2_History_RiskFactors",
        "sections": {"History", "RiskFactors"},
        "y_range": (0.30, 0.76),
        "notes": (
            "Align each History question carefully with its own `Y`/`N` and follow-up text (`If yes` "
            "belongs strictly to its parent row!). In Risk Factors, inspect inside and left of every "
            "`[]` checkbox carefully (`tobacco_use`, `physical_activity`, `alcohol_consumption`, "
            "`diet_pattern`, `frequent_fried_processed_food`, `fast_food_habit`). Only mark "
            "`frequent_fried_processed_food` true if its own checkbox is genuinely ticked. "
            "For `fast_food_habit`, set `null` whenever its checkbox is unchecked AND neither `Y` nor `N` "
            "is circled or written (only emit `'Y'` or `'N'` if explicitly marked)."
        ),
    },
    {
        "name": "Band_3_Symptoms_OralCancer",
        "sections": {"GeneralSymptoms", "OralCancer"},
        "y_range": (0.55, 1.00),
        "notes": (
            "Inspect all 7 General Cancer-Related Symptoms and all 4 Oral Cancer items carefully. "
            "Handle crossed-out/overwritten `Y`->`N` as the final intended letter. Do not skip middle rows (check items 1 through 7 sequentially). "
            "If a row is blank or has only an ambiguous diagonal tick/slash mark with neither `Y` nor `N` written, "
            "record the exact stroke/mark in `raw_visual_text` and set `value` to `null`."
        ),
    },
]


def encode_section_crop_data_url(
    image_path: Path,
    y_range: tuple[float, float],
    target_width: int = 1600,
) -> str:
    """Crop a vertical band `(y0, y1)` and upscale cleanly with Lanczos resampling."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        y0 = max(0, int(round(y_range[0] * h)))
        y1 = min(h, int(round(y_range[1] * h)))
        crop = img.crop((0, y0, w, y1))
        cw, ch = crop.size
        if cw < target_width:
            scale = target_width / cw
            crop = crop.resize((target_width, int(round(ch * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_exemplar_entities(
    values: dict[str, Any],
    evidence_overrides: dict[str, tuple[str, str]],
    specs: list[FieldSpec],
) -> dict[str, dict[str, Any]]:
    """Build complete 53-key exemplar payload with raw_visual_text & extraction_type."""
    entities: dict[str, dict[str, Any]] = {}
    for spec in specs:
        fid = spec.field_id
        val = values[fid]
        if fid in evidence_overrides:
            raw_text, method = evidence_overrides[fid]
        elif val is None or val == []:
            raw_text, method = "[blank]", "not_present"
        else:
            raw_text, method = str(val), "handwritten_text"
        entities[fid] = {
            "raw_visual_text": raw_text,
            "extraction_type": method,
            "value": val,
            "confidence": 0.99 if raw_text != "[blank]" else 1.0,
        }
    return entities


def build_exemplars(specs: list[FieldSpec]) -> dict[str, dict[str, Any]]:
    """Construct verified few-shot visual exemplars (Swarnima + ManojKumar)."""
    swarnima_record = json.loads(SWARNIMA_GOLD_PATH.read_text(encoding="utf-8"))
    swarnima_evidence: dict[str, tuple[str, str]] = {
        "participant_code": ("Pt-2", "handwritten_text"),
        "name": ("Swarnima", "handwritten_text"),
        "age": ("30y", "handwritten_text"),
        "dob": ("3/5/1995", "handwritten_text"),
        "sex": ("F", "handwritten_text"),
        "education": ("MBBS", "handwritten_text"),
        "occupation": ("PGJR", "handwritten_text"),
        "marital_status": ("Married", "handwritten_text"),
        "address": ("Noida", "handwritten_text"),
        "self_mobile_no": ("9634551537", "handwritten_text"),
        "foh_name": ("Raja Varshney", "handwritten_text"),
        "monthly_fam_income": ("2 lacs.", "handwritten_text"),
        "health_insurance": ("NO.", "handwritten_text"),
        "weight": ("64kg", "handwritten_text"),
        "height": ("5'2\"", "handwritten_text"),
        "bmi": ("[blank; derived 64 / 1.575^2 = 25.8]", "derived_calculation"),
        "past_medical_history": ("N", "handwritten_text"),
        "ever_screened_cancer": ("Y", "handwritten_text"),
        "screened_cancer_types": ("-> cervical", "handwritten_text"),
        "family_history_cancer": ("NO", "handwritten_text"),
        "consume_tobacco_or_alcohol": ("NO", "handwritten_text"),
        "tobacco_use": ("[checkbox No ticked]", "checkbox"),
        "physical_activity": ("[checkbox Sedentary ticked]", "checkbox"),
        "alcohol_consumption": ("[checkbox Never ticked]", "checkbox"),
        "diet_pattern": ("[checkbox Predominantly vegetarian ticked]", "checkbox"),
        "frequent_fried_processed_food": ("[checkbox unchecked]", "checkbox"),
        "fast_food_habit": ("[checkbox unchecked; Y/N unmarked]", "not_present"),
        "unexplained_weight_loss": ("N", "handwritten_text"),
        "persistent_fever_fatigue": ("N", "handwritten_text"),
        "non_healing_ulcer": ("N", "handwritten_text"),
        "lump_or_swelling": ("N", "handwritten_text"),
        "persistent_pain": ("N", "handwritten_text"),
        "bleeding_any_site": ("N", "handwritten_text"),
        "known_chronic_illness": ("N", "handwritten_text"),
        "difficulty_opening_mouth": ("N", "handwritten_text"),
        "white_or_red_patch_mouth": ("N", "handwritten_text"),
        "mouth_ulcer_over_2_weeks": ("N", "handwritten_text"),
        "difficulty_chewing_swallowing": ("N", "handwritten_text"),
    }

    manoj_record: dict[str, Any] = {
        "form_id": None,
        "cr_no": None,
        "form_date": None,
        "participant_code": None,
        "name": "Manoj Kumar",
        "age": 36,
        "dob": "20/05/1989",
        "sex": "M",
        "education": "MSW",
        "occupation": "MSW in Govt Medical",
        "marital_status": None,
        "address": "Aligarh, UP",
        "self_mobile_no": "8707618568",
        "foh_name": "Nanu Singh",
        "foh_mobile_no": None,
        "monthly_fam_income": 40000,
        "health_insurance": "None",
        "health_insurance_other": None,
        "weight": 63,
        "height": 165.1,
        "bmi": 23.1,
        "pulse": None,
        "rr": None,
        "bp_systolic": None,
        "bp_diastolic": None,
        "past_medical_history": "N",
        "pmh_conditions": [],
        "pmh_other_specify": None,
        "pmh_duration": None,
        "ever_screened_cancer": "N",
        "screened_cancer_types": [],
        "family_history_cancer": "N",
        "family_history_specify": None,
        "consume_tobacco_or_alcohol": "N",
        "tobacco_alcohol_duration": None,
        "tobacco_use": "No",
        "tobacco_duration": None,
        "physical_activity": "Sedentary",
        "alcohol_consumption": "Never",
        "diet_pattern": "Predominantly vegetarian",
        "frequent_fried_processed_food": False,
        "fast_food_habit": "Y",
        "unexplained_weight_loss": "Y",
        "persistent_fever_fatigue": "N",
        "non_healing_ulcer": "N",
        "lump_or_swelling": "N",
        "persistent_pain": "N",
        "bleeding_any_site": "N",
        "known_chronic_illness": "N",
        "difficulty_opening_mouth": "N",
        "white_or_red_patch_mouth": "N",
        "mouth_ulcer_over_2_weeks": "N",
        "difficulty_chewing_swallowing": "N",
    }
    manoj_evidence: dict[str, tuple[str, str]] = {
        "name": ("Manoj Kumar", "handwritten_text"),
        "age": ("36", "handwritten_text"),
        "dob": ("20 / 05 / 1989.", "handwritten_text"),
        "sex": ("M.", "handwritten_text"),
        "education": ("MSW.", "handwritten_text"),
        "occupation": ("MSW in Govt Medical", "handwritten_text"),
        "marital_status": ("Normal. [non-enum note -> null]", "handwritten_text"),
        "address": ("Aligarh; U P", "handwritten_text"),
        "self_mobile_no": ("8707618568.", "handwritten_text"),
        "foh_name": ("Nanu Singh.", "handwritten_text"),
        "monthly_fam_income": ("40,000.", "handwritten_text"),
        "health_insurance": ("None.", "handwritten_text"),
        "weight": ("63.", "handwritten_text"),
        "height": ("5.5\" [5 ft 5 in -> 165.1 cm]", "handwritten_text"),
        "bmi": ("[blank; derived 63 / 1.651^2 = 23.1]", "derived_calculation"),
        "past_medical_history": ("NO", "handwritten_text"),
        "ever_screened_cancer": ("No.", "handwritten_text"),
        "family_history_cancer": ("No.", "handwritten_text"),
        "consume_tobacco_or_alcohol": ("No.", "handwritten_text"),
        "tobacco_use": ("[blue checkmark next to No]", "checkbox"),
        "physical_activity": ("Not . [written next to Regular -> Sedentary]", "handwritten_text"),
        "alcohol_consumption": ("[checkbox Never ticked]", "checkbox"),
        "diet_pattern": ("[checkbox Predominantly vegetarian ticked]", "checkbox"),
        "frequent_fried_processed_food": ("[checkbox unchecked]", "checkbox"),
        "fast_food_habit": ("[checkbox ticked + Y circled]", "circled_or_mark"),
        "unexplained_weight_loss": ("Y.", "handwritten_text"),
        "persistent_fever_fatigue": ("No.", "handwritten_text"),
        "non_healing_ulcer": ("No.", "handwritten_text"),
        "lump_or_swelling": ("No.", "handwritten_text"),
        "persistent_pain": ("No.", "handwritten_text"),
        "bleeding_any_site": ("No.", "handwritten_text"),
        "known_chronic_illness": ("NO.", "handwritten_text"),
        "difficulty_opening_mouth": ("NO.", "handwritten_text"),
        "white_or_red_patch_mouth": ("No.", "handwritten_text"),
        "mouth_ulcer_over_2_weeks": ("NO.", "handwritten_text"),
        "difficulty_chewing_swallowing": ("NO.", "handwritten_text"),
    }

    for ex_name, rec in (("Swarnima", swarnima_record), ("ManojKumar", manoj_record)):
        errs = validate(rec, specs)
        if errs:
            raise ValueError(f"Exemplar {ex_name} failed schema validation: {errs}")

    return {
        "Swarnima": {
            "image_path": PHOTOS_DIR / "Swarnima.jpeg",
            "record": swarnima_record,
            "entities": _build_exemplar_entities(swarnima_record, swarnima_evidence, specs),
        },
        "ManojKumar": {
            "image_path": PHOTOS_DIR / "ManojKumar.jpeg",
            "record": manoj_record,
            "entities": _build_exemplar_entities(manoj_record, manoj_evidence, specs),
        },
    }


def format_schema_spec_prompt(specs: list[FieldSpec]) -> str:
    """Format flattened schema fields into a compact specification block."""
    lines = []
    for spec in specs:
        parts = [f"- {spec.field_id} [{spec.section}] ({spec.type})"]
        parts.append(f'label="{spec.label}"')
        if spec.values:
            parts.append(f"enum={spec.values}")
        if spec.fmt:
            parts.append(f"format={spec.fmt}")
        if spec.pattern:
            parts.append(f"pattern={spec.pattern}")
        if spec.unit:
            parts.append(f"unit={spec.unit}")
        if spec.show_if:
            parts.append(f"show_if={spec.show_if}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_band_system_prompt(band: dict[str, Any], band_specs: list[FieldSpec]) -> str:
    """Create focused system instructions for a single section-cropped band."""
    return (
        "You are an expert clinical Document Understanding system performing high-precision "
        "key-value entity extraction from cropped high-resolution sections of handwritten "
        "intake forms titled 'Cancer Health Check up — Government Institute of Medical Science, G. Noida'.\n\n"
        f"CURRENT BAND: {band['name']} ({len(band_specs)} target schema keys)\n"
        f"BAND FOCUS: {band['notes']}\n\n"
        "OUTPUT FORMAT:\n"
        "Return a JSON object with one top-level key `\"entities\"` containing ALL AND ONLY the "
        f"{len(band_specs)} `field_id` keys listed below. Each key maps to:\n"
        "{\n"
        "  \"raw_visual_text\": exact verbatim handwriting, tick, circle, strike-through, or \"[blank]\" seen,\n"
        "  \"extraction_type\": one of [\"handwritten_text\", \"checkbox\", \"circled_or_mark\", "
        "\"derived_calculation\", \"not_present\"],\n"
        "  \"value\": normalized value strictly conforming to schema type/enum/format (or null),\n"
        "  \"confidence\": float in [0.0, 1.0]\n"
        "}\n\n"
        "GENERAL VISUAL & SCHEMA RULES:\n"
        "- Transcribe handwriting faithfully character-by-character from the image; NEVER substitute "
        "unrelated names, places, or degrees from memory.\n"
        "- If a field on paper is blank, set `raw_visual_text: \"[blank]\"` and `value: null` (or `[]` for array fields, `false` for unticked boolean checkbox).\n"
        "- `marital_status`: map \"Unmarried\" -> \"Single\"; non-enum words (e.g. \"Normal.\") -> `null`.\n"
        "- `health_insurance`: handwritten \"NO\"/\"No\"/\"None\" -> \"None\".\n"
        "- `sex`: \"M\"/\"F\"/\"T\"/\"U\" (e.g. \"male\" -> \"M\", blank -> `null`).\n"
        "- `physical_activity`: [\"Regular\", \"Occasional\", \"Sedentary\"]. Handwritten negation like \"Not .\" -> \"Sedentary\".\n"
        "- Dates (`dob`, `form_date`): strict `DD/MM/YYYY` literal to what is written (e.g. `6 / July / 2006` -> `\"06/07/2006\"`).\n"
        "- `monthly_fam_income`: convert `k`=*1000, `lac`/`lakh`=*100000; ranges like `12-13 lac` -> `1250000`.\n"
        "- `height` in cm (`5'2\"` -> `157.5`, `5.5\"` -> `165.1`, bare cm >= 100 kept as number, incomplete single digit without inches like `5` -> `null`).\n"
        "- `bmi`: compute `round(weight / (height/100)^2, 1)` if weight & height present, else `null`.\n"
        "- Inactive `show_if` children MUST be `[]` (arrays) or `null` (scalars).\n\n"
        "TARGET SCHEMA KEYS FOR THIS BAND:\n"
        + format_schema_spec_prompt(band_specs)
    )


def select_few_shot_names(target_patient: str) -> list[str]:
    """Select strict zero-leakage few-shot exemplar names for a target form."""
    if target_patient == "ManojKumar":
        return ["Swarnima"]
    if target_patient == "Swarnima":
        return ["ManojKumar"]
    return ["Swarnima", "ManojKumar"]


def _normalize_date(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().rstrip(".")
    m = re.fullmatch(r"(\d{1,2})\s*[/-]\s*(\d{1,2})\s*[/-]\s*(\d{4})", s)
    if m:
        yr = int(m.group(3))
        if yr < 1900:
            return None
        return f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{yr:04d}"
    months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    m_text = re.fullmatch(r"(\d{1,2})[\s/-]+([A-Za-z]+)[\s/-]+(\d{4})", s)
    if m_text and m_text.group(2).lower() in months:
        return f"{int(m_text.group(1)):02d}/{months[m_text.group(2).lower()]:02d}/{m_text.group(3)}"
    return s


def _normalize_yn(val: Any) -> str | None:
    if isinstance(val, bool):
        return "Y" if val else "N"
    if not isinstance(val, str):
        return None
    s = val.strip().rstrip(".").upper()
    if s in {"Y", "YES"}:
        return "Y"
    if s in {"N", "NO"}:
        return "N"
    return val


def postprocess_entities(
    raw_entities: dict[str, Any],
    specs: list[FieldSpec],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Normalize extracted entity values, enforce `show_if` & BMI, and build flat record."""
    spec_by_id = {s.field_id: s for s in specs}
    clean_entities: dict[str, dict[str, Any]] = {}
    record: dict[str, Any] = {}

    for fid, spec in spec_by_id.items():
        entry = raw_entities.get(fid)
        if not isinstance(entry, dict):
            entry = {
                "raw_visual_text": "[missing_from_model_output]",
                "extraction_type": "not_present",
                "value": [] if spec.type == "array" else None,
                "confidence": 0.0,
            }
        raw_text = str(entry.get("raw_visual_text", "") or "[blank]")
        method = str(entry.get("extraction_type", "not_present") or "not_present")
        conf = float(entry.get("confidence", 0.5) if entry.get("confidence") is not None else 0.5)
        val = entry.get("value")

        if isinstance(val, str):
            val = val.strip()
            if val == "" or (val.lower() in {"null", "none", "na", "n/a"} and fid != "health_insurance"):
                val = None

        if spec.fmt == "DD/MM/YYYY" and val is not None:
            val = _normalize_date(val)
        elif spec.values == ["Y", "N"] and val is not None:
            val = _normalize_yn(val)
        elif fid == "marital_status" and isinstance(val, str):
            lower = val.lower().rstrip(".")
            if lower in {"unmarried", "single"}:
                val = "Single"
            elif lower == "married":
                val = "Married"
            elif lower == "widowed":
                val = "Widowed"
            elif lower in {"divorced", "separated", "divorced/separated"}:
                val = "Divorced/Separated"
            elif val not in (spec.values or []):
                val = None
        elif fid == "health_insurance" and isinstance(val, str):
            lower = val.lower().rstrip(".")
            if lower in {"no", "none", "nil"}:
                val = "None"
            elif lower == "ayushman":
                val = "Ayushman"
            elif lower == "esic":
                val = "ESIC"
            elif val not in (spec.values or []):
                val = "Other"
        elif fid in {"self_mobile_no", "foh_mobile_no"} and val is not None:
            digits = re.sub(r"\D", "", str(val))
            val = digits if re.fullmatch(r"[6-9][0-9]{9}", digits) else None
        elif spec.type == "array":
            if val is None:
                val = []
            elif isinstance(val, str):
                val = [val]
            elif isinstance(val, list):
                allowed = set(spec.values or [])
                val = [v for v in val if not allowed or v in allowed]
        elif spec.type == "boolean":
            if isinstance(val, str):
                val = val.strip().lower() in {"true", "yes", "y", "1"}
            elif val is None:
                val = False
        elif spec.type in {"integer", "number"} and isinstance(val, str):
            num_str = val.replace(",", "").strip()
            try:
                fval = float(num_str)
                val = int(round(fval)) if spec.type == "integer" else fval
            except ValueError:
                val = None
        elif spec.type == "integer" and isinstance(val, float):
            val = int(round(val))

        if spec.values and spec.type == "string" and val is not None and val not in spec.values:
            val = None

        record[fid] = val
        clean_entities[fid] = {
            "raw_visual_text": raw_text,
            "extraction_type": method,
            "value": val,
            "confidence": round(conf, 3),
        }

    # Derive BMI deterministically from weight (kg) and height (cm)
    w = record.get("weight")
    h = record.get("height")
    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and h > 0:
        derived_bmi = round(float(w) / ((float(h) / 100.0) ** 2), 1)
        record["bmi"] = derived_bmi
        clean_entities["bmi"] = {
            "raw_visual_text": clean_entities["bmi"]["raw_visual_text"]
            if clean_entities["bmi"]["raw_visual_text"] != "[blank]"
            else f"[derived {w} / ({h}/100)^2 = {derived_bmi}]",
            "extraction_type": "derived_calculation",
            "value": derived_bmi,
            "confidence": min(
                clean_entities["weight"]["confidence"],
                clean_entities["height"]["confidence"],
            ),
        }
    else:
        record["bmi"] = None
        clean_entities["bmi"]["value"] = None

    # Enforce show_if conditionals cleanly
    for spec in specs:
        if not spec.show_if:
            continue
        active = True
        for dep_key, dep_expected in spec.show_if.items():
            dep_val = record.get(dep_key)
            if isinstance(dep_expected, list):
                if dep_val not in dep_expected:
                    active = False
            elif isinstance(dep_val, list):
                if dep_expected not in dep_val:
                    active = False
            elif dep_val != dep_expected:
                active = False
        if not active:
            empty_val: Any = [] if spec.type == "array" else None
            record[spec.field_id] = empty_val
            clean_entities[spec.field_id]["value"] = empty_val

    return clean_entities, record


def extract_band_for_form(
    patient_name: str,
    image_path: Path,
    band: dict[str, Any],
    band_specs: list[FieldSpec],
    chosen_exemplars: list[str],
    exemplars: dict[str, dict[str, Any]],
    openai_client: Any,
    model: str,
) -> tuple[dict[str, Any], int]:
    """Run few-shot multimodal extraction for a single cropped form band."""
    band_field_ids = {s.field_id for s in band_specs}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_band_system_prompt(band, band_specs)},
    ]

    for ex_name in chosen_exemplars:
        ex = exemplars[ex_name]
        ex_url = encode_section_crop_data_url(ex["image_path"], band["y_range"])
        ex_band_entities = {
            fid: ex["entities"][fid]
            for fid in band_field_ids
            if fid in ex["entities"]
        }
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ex_url, "detail": "high"}},
                    {
                        "type": "text",
                        "text": (
                            f"Extract the {len(band_specs)} keys for `{band['name']}` from this "
                            f"cropped clinical form section ({ex['image_path'].name}). "
                            f"Return JSON with `\"entities\"`."
                        ),
                    },
                ],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps({"entities": ex_band_entities}, ensure_ascii=False),
            }
        )

    target_url = encode_section_crop_data_url(image_path, band["y_range"])
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": target_url, "detail": "high"}},
                {
                    "type": "text",
                    "text": (
                        f"Now inspect this target cropped section `{band['name']}` from "
                        f"`{image_path.name}` and extract ALL {len(band_specs)} target keys "
                        f"strictly from what is visually visible here."
                    ),
                },
            ],
        }
    )

    resp = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=2500,
    )
    raw_content = resp.choices[0].message.content or "{}"
    parsed = parse_llm_json_response(raw_content)
    band_entities = parsed.get("entities", parsed) if isinstance(parsed, dict) else {}
    tokens = int(getattr(resp.usage, "total_tokens", 0) or 0)
    return band_entities, tokens


def extract_single_form(
    patient_name: str,
    image_path: Path,
    specs: list[FieldSpec],
    exemplars: dict[str, dict[str, Any]],
    openai_client: Any,
    model: str = VLM_MODEL,
) -> dict[str, Any]:
    """Run Section-Cropped Few-Shot Multimodal Document Understanding on one photo."""
    chosen_exemplars = select_few_shot_names(patient_name)
    assert patient_name not in chosen_exemplars, "Data leakage check failed!"

    merged_raw_entities: dict[str, Any] = {}
    band_tokens: dict[str, int] = {}

    for band in SECTION_BANDS:
        band_specs = [s for s in specs if s.section in band["sections"]]
        band_entities, tok = extract_band_for_form(
            patient_name=patient_name,
            image_path=image_path,
            band=band,
            band_specs=band_specs,
            chosen_exemplars=chosen_exemplars,
            exemplars=exemplars,
            openai_client=openai_client,
            model=model,
        )
        band_tokens[band["name"]] = tok
        for spec in band_specs:
            if spec.field_id in band_entities:
                merged_raw_entities[spec.field_id] = band_entities[spec.field_id]

    clean_entities, record = postprocess_entities(merged_raw_entities, specs)
    errors = validate(record, specs)

    return {
        "patient": patient_name,
        "photo_file": str(image_path),
        "model": model,
        "strategy": "section_cropped_few_shot_document_understanding",
        "few_shot_exemplars": chosen_exemplars,
        "usage": {
            "by_band_tokens": band_tokens,
            "total_tokens": sum(band_tokens.values()),
        },
        "schema_validation_errors": errors,
        "entities": clean_entities,
        "record": record,
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    schema = load_schema(SCHEMA_PATH)
    specs = flatten(schema)
    exemplars = build_exemplars(specs)

    _, openai_client, _ = build_clients()
    if openai_client is None:
        raise RuntimeError("OpenAI client could not be initialized. Check OPENAI_API_KEY / .env.")

    photo_files = sorted(PHOTOS_DIR.glob("*.jpeg"))
    if not photo_files:
        raise FileNotFoundError(f"No .jpeg clinical photos found in {PHOTOS_DIR}")

    summary_rows = []
    jsonl_records = []

    print(
        f"Running Section-Cropped Few-Shot Document Understanding ({VLM_MODEL}) "
        f"on {len(photo_files)} clinical photos..."
    )
    print(f"Schema fields: {len(specs)} leaf keys | Bands/form: {len(SECTION_BANDS)} | Output dir: {OUTPUT_DIR}\n")

    for photo_path in photo_files:
        patient = photo_path.stem
        result = extract_single_form(
            patient_name=patient,
            image_path=photo_path,
            specs=specs,
            exemplars=exemplars,
            openai_client=openai_client,
        )

        gt_path = OUTPUT_DIR / f"{patient}_ground_truth.json"
        audit_path = OUTPUT_DIR / f"{patient}_doc_understanding_audit.json"
        gt_path.write_text(json.dumps(result["record"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        audit_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        jsonl_records.append({"patient": patient, "photo_file": photo_path.name, **result["record"]})

        non_null_count = sum(1 for v in result["record"].values() if v is not None and v != [])
        errs = result["schema_validation_errors"]
        summary_rows.append(
            {
                "patient": patient,
                "exemplars": result["few_shot_exemplars"],
                "non_null_or_non_empty": non_null_count,
                "schema_errors": errs,
                "tokens": result["usage"]["total_tokens"],
            }
        )
        print(
            f"  [OK] {patient:<12} | few-shot={result['few_shot_exemplars']} "
            f"| populated={non_null_count}/53 | schema_errors={len(errs)} "
            f"| tokens={result['usage']['total_tokens']}"
        )
        if errs:
            print(f"       Schema errors: {errs}")

    jsonl_path = OUTPUT_DIR / "all_photos_ground_truth.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in jsonl_records) + "\n",
        encoding="utf-8",
    )

    swarnima_vlm_path = OUTPUT_DIR / "Swarnima_ground_truth.json"
    vlm_vs_gold = None
    if swarnima_vlm_path.exists() and SWARNIMA_GOLD_PATH.exists():
        sw_pred = json.loads(swarnima_vlm_path.read_text(encoding="utf-8"))
        sw_gold = json.loads(SWARNIMA_GOLD_PATH.read_text(encoding="utf-8"))
        vlm_vs_gold = compare_records(sw_pred, sw_gold)
        print(
            f"\nVLM Extractor Sanity Check (unseen Swarnima photo vs examples/swarnima_record.json): "
            f"{vlm_vs_gold['exact_match']}/{vlm_vs_gold['fields']} "
            f"({vlm_vs_gold['accuracy']*100:.1f}% exact match)"
        )
        for m in vlm_vs_gold["mismatches"]:
            print(f"  mismatch {m['field']}: vlm={m['pred']!r} vs gold={m['gold']!r}")

    summary_payload = {
        "model": VLM_MODEL,
        "strategy": "section_cropped_few_shot_document_understanding",
        "schema_path": str(SCHEMA_PATH),
        "total_schema_keys": len(specs),
        "documents": summary_rows,
        "swarnima_unseen_vlm_vs_gold": vlm_vs_gold,
    }
    (OUTPUT_DIR / "extraction_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved ground truth JSONs and audits to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
