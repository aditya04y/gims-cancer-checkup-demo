"""Export Clinical Photo Ground Truth, Audio Records, and Evaluation Metrics to Excel (.xlsx).

Produces:
1. Master workbook `/Users/adityayadav/Downloads/soap_conversations_100/all_patient_records.xlsx`:
   - `Evaluation_Metrics`: Per-patient, Macro Mean, Micro Pooled, and Section P/R/F1/Accuracy.
   - `Photo_Ground_Truth`: Wide 53-column table for all 5 photo-extracted GT records.
   - `Audio_Records`: Wide 53-column table for all 5 audio-extracted structured records.
   - `Field_Comparison`: Full 53-key field-by-field comparison across all 6 patients.
2. Per-patient workbooks under `excel_records/{Patient}_record.xlsx` for every patient
   (`Kajal`, `ManojKumar`, `Praveen`, `Priyanshi`, `Swarnima`, `Uday`), each with a clean
   form-style `Record_Detail` sheet and an analytics-ready `Flat_Table` sheet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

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

from evaluate_audio_vs_photo_gt import lenient_field_equal, is_populated
from transcript2record.evaluate import equal as strict_equal
from transcript2record.schema import FieldSpec, flatten, load_schema

SCHEMA_PATH = BASE_DIR / "cancer_checkup_schema.json"
AUDIO_DIR = BASE_DIR / "dataset_diarized_output" / "structured_records"
PHOTO_DIR = BASE_DIR / "clinical_photos_ground_truth"
EVAL_JSON_PATH = PHOTO_DIR / "audio_vs_photo_evaluation.json"
MASTER_XLSX_PATH = BASE_DIR / "all_patient_records.xlsx"
PER_PATIENT_DIR = BASE_DIR / "excel_records"

# Consistent visual styles
HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
SUBHEADER_FILL = PatternFill("solid", fgColor="2E5283")
ZEBRA_FILL = PatternFill("solid", fgColor="F7F9FC")
WHITE_FILL = PatternFill("solid", fgColor="FFFFFF")
MATCH_FILL = PatternFill("solid", fgColor="E6F4EA")
MISMATCH_FILL = PatternFill("solid", fgColor="FCE8E6")
WARN_FILL = PatternFill("solid", fgColor="FEF7E0")
MUTED_FILL = PatternFill("solid", fgColor="F1F3F4")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=13, bold=True, color="1F3A5F")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1E293B")
BODY_FONT = Font(name="Calibri", size=10, color="1E293B")
MATCH_FONT = Font(name="Calibri", size=10, bold=True, color="137333")
MISMATCH_FONT = Font(name="Calibri", size=10, bold=True, color="C5221F")
WARN_FONT = Font(name="Calibri", size=10, bold=True, color="B06000")
MUTED_FONT = Font(name="Calibri", size=10, color="5F6368")

THIN_SIDE = Side(style="thin", color="D0D7DE")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def _format_cell_value(val: Any) -> Any:
    """Convert JSON/Python field values to clean Excel cell values."""
    if val is None:
        return None
    if isinstance(val, list):
        return ", ".join(str(x) for x in val) if val else ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    return val


def _apply_cell_text_protection(cell: Any, field_id: str, val: Any) -> None:
    """Ensure phone numbers, dates, and codes stay exact strings without Excel mangling."""
    if val is not None and (
        field_id in {"self_mobile_no", "foh_mobile_no", "dob", "form_date", "form_id", "cr_no", "participant_code"}
        or isinstance(val, str)
    ):
        cell.number_format = "@"


def _classify_field_status(
    field_id: str,
    photo_rec: dict[str, Any] | None,
    audio_rec: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return `(strict_status, normalized_match_label)` for a single schema key."""
    if photo_rec is None:
        a_val = audio_rec.get(field_id) if audio_rec else None
        return ("Audio Only" if is_populated(a_val) else "Audio Only (Empty)", "-")
    if audio_rec is None:
        p_val = photo_rec.get(field_id)
        return ("Photo GT Only" if is_populated(p_val) else "Photo GT Only (Empty)", "-")

    p_val = photo_rec.get(field_id)
    a_val = audio_rec.get(field_id)
    p_pop = is_populated(p_val)
    a_pop = is_populated(a_val)

    if not p_pop and not a_pop:
        return ("Both Empty", "Yes")
    if p_pop and a_pop:
        if strict_equal(a_val, p_val):
            return ("Exact Match", "Yes")
        norm_ok = "Yes" if lenient_field_equal(field_id, a_val, p_val) else "No"
        return ("Mismatch (Substitution)", norm_ok)
    if a_pop and not p_pop:
        return ("Mismatch (Extra in Audio)", "No")
    return ("Mismatch (Missed in Audio)", "No")


def _style_status_cell(cell: Any, status: str) -> None:
    if status == "Exact Match":
        cell.fill = MATCH_FILL
        cell.font = MATCH_FONT
    elif status.startswith("Mismatch"):
        cell.fill = MISMATCH_FILL
        cell.font = MISMATCH_FONT
    elif "Empty" in status:
        cell.fill = MUTED_FILL
        cell.font = MUTED_FONT
    else:
        cell.fill = WARN_FILL
        cell.font = WARN_FONT


def _autosize_columns(ws: Any, min_width: int = 10, max_width: int = 44) -> None:
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            v = ws.cell(row=row_idx, column=col_idx).value
            if v is None:
                continue
            lines = str(v).splitlines() or [""]
            longest = max(len(line) for line in lines)
            if longest > max_len:
                max_len = longest
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 3))


def _write_wide_records_sheet(
    ws: Any,
    title: str,
    patients: list[str],
    records_by_patient: dict[str, dict[str, Any]],
    specs: list[FieldSpec],
    source_label: str,
) -> None:
    """Write a horizontal table (1 row per patient, 53 schema columns)."""
    ws.cell(row=1, column=1, value=title).font = TITLE_FONT
    ws.cell(row=2, column=1, value=f"Schema: cancer_checkup_schema.json (53 fields) | Source: {source_label}").font = MUTED_FONT

    headers = ["Patient", "Source", "Populated Keys"] + [f"{s.field_id}\n[{s.section}]" for s in specs]
    header_row = 4
    for c_idx, h_text in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=c_idx, value=h_text)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[header_row].height = 30

    for r_offset, patient in enumerate(patients, start=1):
        row_idx = header_row + r_offset
        rec = records_by_patient[patient]
        populated = sum(1 for s in specs if is_populated(rec.get(s.field_id)))
        fill = ZEBRA_FILL if r_offset % 2 == 0 else WHITE_FILL

        row_values: list[tuple[str, Any]] = [
            ("_patient", patient),
            ("_source", source_label),
            ("_populated", f"{populated}/{len(specs)}"),
        ] + [(s.field_id, rec.get(s.field_id)) for s in specs]

        for c_idx, (fid, raw_val) in enumerate(row_values, start=1):
            formatted = raw_val if fid.startswith("_") else _format_cell_value(raw_val)
            cell = ws.cell(row=row_idx, column=c_idx, value=formatted)
            cell.fill = fill
            cell.font = BOLD_FONT if fid == "_patient" else BODY_FONT
            cell.border = CELL_BORDER
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if not fid.startswith("_"):
                _apply_cell_text_protection(cell, fid, formatted)

    ws.freeze_panes = "B5"
    _autosize_columns(ws, min_width=12, max_width=32)


def _write_evaluation_sheet(ws: Any, eval_data: dict[str, Any]) -> None:
    """Write Strict, Clinically Normalized, and Section-wise evaluation metrics tables."""
    ws.cell(row=1, column=1, value="Audio Pipeline vs Photo-Derived Ground Truth Evaluation").font = TITLE_FONT
    ws.cell(
        row=2,
        column=1,
        value=(
            f"Paired Patients ({len(eval_data['paired_patients'])}): {', '.join(eval_data['paired_patients'])} | "
            f"Audio-Only: {', '.join(eval_data['audio_only_unpaired'])} | "
            f"Photo-Only: {', '.join(eval_data['photo_only_unpaired'])} | "
            f"Schema Keys: {eval_data['schema_keys']}"
        ),
    ).font = MUTED_FONT

    row = 4
    for mode_key, section_title in (
        ("strict", "Strict Schema Evaluation (Exact transcript2record Match)"),
        ("clinically_normalized", "Clinically Normalized Evaluation (Free-Text Token Containment)"),
    ):
        ws.cell(row=row, column=1, value=section_title).font = BOLD_FONT
        row += 1
        cols = [
            "Patient / Aggregate", "TP", "FP", "FN", "TN",
            "Precision", "Recall", "F1-Score", "Accuracy", "Discrepancies"
        ]
        for c_idx, h in enumerate(cols, start=1):
            cell = ws.cell(row=row, column=c_idx, value=h)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.border = CELL_BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
        row += 1

        block = eval_data[mode_key]
        for idx, patient in enumerate(eval_data["paired_patients"]):
            r = block["per_patient"][patient]
            vals = [
                patient, r["tp"], r["fp"], r["fn"], r["tn"],
                r["precision"], r["recall"], r["f1"], r["accuracy"],
                len(r["mismatches"]),
            ]
            fill = ZEBRA_FILL if idx % 2 else WHITE_FILL
            for c_idx, val in enumerate(vals, start=1):
                cell = ws.cell(row=row, column=c_idx, value=val)
                cell.fill = fill
                cell.font = BOLD_FONT if c_idx == 1 else BODY_FONT
                cell.border = CELL_BORDER
                if 6 <= c_idx <= 9:
                    cell.number_format = "0.00%"
            row += 1

        mm = block["macro_mean"]
        macro_vals = [
            "MACRO MEAN", None, None, None, None,
            mm["precision"], mm["recall"], mm["f1"], mm["accuracy"], None
        ]
        for c_idx, val in enumerate(macro_vals, start=1):
            cell = ws.cell(row=row, column=c_idx, value=val)
            cell.fill = WARN_FILL
            cell.font = BOLD_FONT
            cell.border = CELL_BORDER
            if 6 <= c_idx <= 9:
                cell.number_format = "0.00%"
        row += 1

        mp = block["micro_pooled"]
        micro_vals = [
            "MICRO POOLED", mp["tp"], mp["fp"], mp["fn"], mp["tn"],
            mp["precision"], mp["recall"], mp["f1"], mp["accuracy"], None
        ]
        for c_idx, val in enumerate(micro_vals, start=1):
            cell = ws.cell(row=row, column=c_idx, value=val)
            cell.fill = SUBHEADER_FILL
            cell.font = HEADER_FONT
            cell.border = CELL_BORDER
            if 6 <= c_idx <= 9:
                cell.number_format = "0.00%"
        row += 2

    # Section-wise strict breakdown
    ws.cell(row=row, column=1, value="Strict Pooled Metrics by Form Section").font = BOLD_FONT
    row += 1
    sec_cols = ["Form Section", "Fields", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1-Score", "Accuracy"]
    for c_idx, h in enumerate(sec_cols, start=1):
        cell = ws.cell(row=row, column=c_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")
    row += 1

    for idx, (sec, sc) in enumerate(eval_data["strict"]["by_section"].items()):
        vals = [
            sec, sc["fields"], sc["tp"], sc["fp"], sc["fn"], sc["tn"],
            sc["precision"], sc["recall"], sc["f1"], sc["accuracy"],
        ]
        fill = ZEBRA_FILL if idx % 2 else WHITE_FILL
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=row, column=c_idx, value=val)
            cell.fill = fill
            cell.font = BOLD_FONT if c_idx == 1 else BODY_FONT
            cell.border = CELL_BORDER
            if 7 <= c_idx <= 10:
                cell.number_format = "0.00%"
        row += 1

    ws.freeze_panes = "B6"
    _autosize_columns(ws, min_width=12, max_width=32)


def _write_field_comparison_sheet(
    ws: Any,
    all_patients: list[str],
    specs: list[FieldSpec],
    photo_records: dict[str, dict[str, Any]],
    photo_audits: dict[str, dict[str, Any]],
    audio_records: dict[str, dict[str, Any]],
) -> None:
    """Write a complete vertical field-by-field comparison sheet across all patients."""
    ws.cell(row=1, column=1, value="All Patients Field-by-Field Clinical Record Comparison").font = TITLE_FONT
    ws.cell(
        row=2,
        column=1,
        value=f"Patients included ({len(all_patients)}): {', '.join(all_patients)} | Keys per patient: {len(specs)}",
    ).font = MUTED_FONT

    headers = [
        "Patient", "Section", "Field ID", "Form Label",
        "Photo Ground Truth", "Photo Raw Visual Evidence", "Photo Confidence",
        "Audio Extracted", "Strict Status", "Normalized Match"
    ]
    header_row = 4
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=c_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")

    row = header_row + 1
    for patient in all_patients:
        p_rec = photo_records.get(patient)
        p_audit = photo_audits.get(patient, {})
        p_entities = p_audit.get("entities", {})
        a_rec = audio_records.get(patient)

        for idx, spec in enumerate(specs):
            fid = spec.field_id
            p_val = p_rec.get(fid) if p_rec else None
            a_val = a_rec.get(fid) if a_rec else None
            ent = p_entities.get(fid, {})
            raw_vis = ent.get("raw_visual_text") if p_rec else None
            conf = ent.get("confidence") if p_rec else None
            strict_status, norm_match = _classify_field_status(fid, p_rec, a_rec)

            fill = ZEBRA_FILL if idx % 2 else WHITE_FILL
            vals = [
                patient,
                spec.section,
                fid,
                spec.label,
                _format_cell_value(p_val) if p_rec else None,
                raw_vis,
                conf,
                _format_cell_value(a_val) if a_rec else None,
                strict_status,
                norm_match,
            ]
            for c_idx, val in enumerate(vals, start=1):
                cell = ws.cell(row=row, column=c_idx, value=val)
                cell.fill = fill
                cell.font = BOLD_FONT if c_idx in {1, 3} else BODY_FONT
                cell.border = CELL_BORDER
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if c_idx in {5, 8}:
                    _apply_cell_text_protection(cell, fid, val)
                elif c_idx == 7 and isinstance(val, (int, float)):
                    cell.number_format = "0.00"
                elif c_idx == 9:
                    _style_status_cell(cell, str(val))
                elif c_idx == 10 and val in {"Yes", "No"}:
                    cell.fill = MATCH_FILL if val == "Yes" else MISMATCH_FILL
                    cell.font = MATCH_FONT if val == "Yes" else MISMATCH_FONT
            row += 1

    ws.auto_filter.ref = f"A{header_row}:J{row - 1}"
    ws.freeze_panes = "D5"
    _autosize_columns(ws, min_width=12, max_width=40)


def write_per_patient_workbook(
    patient: str,
    specs: list[FieldSpec],
    photo_rec: dict[str, Any] | None,
    photo_audit: dict[str, Any] | None,
    audio_rec: dict[str, Any] | None,
    eval_data: dict[str, Any],
    out_path: Path,
) -> None:
    """Create a dedicated Excel workbook for a single patient."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Record_Detail"

    has_photo = photo_rec is not None
    has_audio = audio_rec is not None
    modality_label = (
        "Photo Ground Truth + Audio Pipeline (Paired)"
        if (has_photo and has_audio)
        else ("Photo Ground Truth Only" if has_photo else "Audio Pipeline Only")
    )

    ws.cell(row=1, column=1, value=f"Patient Clinical Record — {patient}").font = TITLE_FONT
    ws.cell(row=2, column=1, value=f"Available Modalities: {modality_label} | Schema Keys: {len(specs)}").font = MUTED_FONT

    start_row = 4
    strict_patient = eval_data.get("strict", {}).get("per_patient", {}).get(patient)
    if strict_patient:
        summary_text = (
            f"Strict Metrics vs Photo GT — Precision: {strict_patient['precision']:.2%} | "
            f"Recall: {strict_patient['recall']:.2%} | F1-Score: {strict_patient['f1']:.2%} | "
            f"Accuracy: {strict_patient['accuracy']:.2%} "
            f"(TP={strict_patient['tp']}, FP={strict_patient['fp']}, "
            f"FN={strict_patient['fn']}, TN={strict_patient['tn']})"
        )
        c = ws.cell(row=3, column=1, value=summary_text)
        c.font = BOLD_FONT
        start_row = 5

    headers = [
        "#", "Section", "Field ID", "Form Label",
        "Photo Ground Truth", "Photo Raw Visual Evidence", "Photo Confidence",
        "Audio Extracted", "Strict Status", "Normalized Match"
    ]
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")

    entities = (photo_audit or {}).get("entities", {})
    for idx, spec in enumerate(specs, start=1):
        row = start_row + idx
        fid = spec.field_id
        p_val = photo_rec.get(fid) if photo_rec else None
        a_val = audio_rec.get(fid) if audio_rec else None
        ent = entities.get(fid, {})
        raw_vis = ent.get("raw_visual_text") if has_photo else None
        conf = ent.get("confidence") if has_photo else None
        strict_status, norm_match = _classify_field_status(fid, photo_rec, audio_rec)
        fill = ZEBRA_FILL if idx % 2 == 0 else WHITE_FILL

        vals = [
            idx,
            spec.section,
            fid,
            spec.label,
            _format_cell_value(p_val) if has_photo else None,
            raw_vis,
            conf,
            _format_cell_value(a_val) if has_audio else None,
            strict_status,
            norm_match,
        ]
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=row, column=c_idx, value=val)
            cell.fill = fill
            cell.font = BOLD_FONT if c_idx == 3 else BODY_FONT
            cell.border = CELL_BORDER
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if c_idx in {5, 8}:
                _apply_cell_text_protection(cell, fid, val)
            elif c_idx == 7 and isinstance(val, (int, float)):
                cell.number_format = "0.00"
            elif c_idx == 9:
                _style_status_cell(cell, str(val))
            elif c_idx == 10 and val in {"Yes", "No"}:
                cell.fill = MATCH_FILL if val == "Yes" else MISMATCH_FILL
                cell.font = MATCH_FONT if val == "Yes" else MISMATCH_FONT

    ws.freeze_panes = f"D{start_row + 1}"
    _autosize_columns(ws, min_width=10, max_width=42)

    # Sheet 2: Horizontal 1-row-per-source sheet for easy CSV/stats import
    ws_flat = wb.create_sheet("Flat_Table")
    flat_headers = ["Patient", "Source"] + [s.field_id for s in specs]
    for c_idx, h in enumerate(flat_headers, start=1):
        cell = ws_flat.cell(row=1, column=c_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")

    source_rows: list[tuple[str, dict[str, Any]]] = []
    if photo_rec is not None:
        source_rows.append(("Photo_Ground_Truth", photo_rec))
    if audio_rec is not None:
        source_rows.append(("Audio_Pipeline", audio_rec))

    for r_idx, (src_name, rec) in enumerate(source_rows, start=2):
        row_vals = [("_patient", patient), ("_source", src_name)] + [(s.field_id, rec.get(s.field_id)) for s in specs]
        for c_idx, (fid, raw_val) in enumerate(row_vals, start=1):
            val = raw_val if fid.startswith("_") else _format_cell_value(raw_val)
            cell = ws_flat.cell(row=r_idx, column=c_idx, value=val)
            cell.font = BODY_FONT
            cell.border = CELL_BORDER
            if not fid.startswith("_"):
                _apply_cell_text_protection(cell, fid, val)

    ws_flat.freeze_panes = "C2"
    _autosize_columns(ws_flat, min_width=12, max_width=32)
    wb.save(out_path)


def main() -> int:
    schema = load_schema(SCHEMA_PATH)
    specs = flatten(schema)
    eval_data = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))

    audio_records: dict[str, dict[str, Any]] = {}
    for p in sorted(AUDIO_DIR.glob("*_record.json")):
        patient = p.stem.removesuffix("_record")
        audio_records[patient] = json.loads(p.read_text(encoding="utf-8"))

    photo_records: dict[str, dict[str, Any]] = {}
    photo_audits: dict[str, dict[str, Any]] = {}
    for p in sorted(PHOTO_DIR.glob("*_ground_truth.json")):
        patient = p.stem.removesuffix("_ground_truth")
        photo_records[patient] = json.loads(p.read_text(encoding="utf-8"))
        audit_path = PHOTO_DIR / f"{patient}_doc_understanding_audit.json"
        if audit_path.exists():
            photo_audits[patient] = json.loads(audit_path.read_text(encoding="utf-8"))

    all_patients = sorted(set(audio_records) | set(photo_records))
    photo_patients = sorted(photo_records)
    audio_patients = sorted(audio_records)

    # 1. Master combined Excel workbook
    master_wb = Workbook()
    ws_eval = master_wb.active
    ws_eval.title = "Evaluation_Metrics"
    _write_evaluation_sheet(ws_eval, eval_data)

    ws_photo = master_wb.create_sheet("Photo_Ground_Truth")
    _write_wide_records_sheet(
        ws_photo,
        "Clinical Photo Ground Truth Records (Few-Shot VLM)",
        photo_patients,
        photo_records,
        specs,
        "Photo_Ground_Truth",
    )

    ws_audio = master_wb.create_sheet("Audio_Records")
    _write_wide_records_sheet(
        ws_audio,
        "Audio Pipeline Extracted Records (Sarvam + GPT)",
        audio_patients,
        audio_records,
        specs,
        "Audio_Pipeline",
    )

    ws_cmp = master_wb.create_sheet("Field_Comparison")
    _write_field_comparison_sheet(
        ws_cmp,
        all_patients,
        specs,
        photo_records,
        photo_audits,
        audio_records,
    )

    master_wb.save(MASTER_XLSX_PATH)
    print(f"[OK] Saved master workbook: {MASTER_XLSX_PATH}")

    # 2. Individual per-patient Excel workbooks
    PER_PATIENT_DIR.mkdir(parents=True, exist_ok=True)
    for patient in all_patients:
        out_path = PER_PATIENT_DIR / f"{patient}_record.xlsx"
        write_per_patient_workbook(
            patient=patient,
            specs=specs,
            photo_rec=photo_records.get(patient),
            photo_audit=photo_audits.get(patient),
            audio_rec=audio_records.get(patient),
            eval_data=eval_data,
            out_path=out_path,
        )
        print(f"[OK] Saved per-patient workbook: {out_path}")

    print(
        f"\nExported 1 master workbook ({len(master_wb.sheetnames)} sheets) "
        f"and {len(all_patients)} per-patient Excel files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
