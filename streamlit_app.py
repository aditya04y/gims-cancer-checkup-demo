"""Streamlit Web Demo for Clinical Hindi Consultation Speech-to-Record & Document Understanding.

Run locally or in VS Code:
    /Users/adityayadav/miniconda3/bin/python3 -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import datetime as dt
import html
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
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

import document_understanding_extractor as due
import evaluate_audio_vs_photo_gt as eav
import export_records_to_excel as exl
import process_audio_dataset as pad
from transcript2record import Options, run as run_t2r
from transcript2record.evaluate import compare as compare_records
from transcript2record.schema import FieldSpec, flatten, load_schema, validate

SCHEMA_PATH = BASE_DIR / "cancer_checkup_schema.json"
AUDIO_FILES_DIR = BASE_DIR / "AudioFiles"
WAV_FILES_DIR = BASE_DIR / "AudioFiles_wav"
PHOTOS_DIR = BASE_DIR / "clinincal photos"
AUDIO_OUTPUT_DIR = BASE_DIR / "dataset_diarized_output"
AUDIO_RECORDS_DIR = AUDIO_OUTPUT_DIR / "structured_records"
PHOTO_GT_DIR = BASE_DIR / "clinical_photos_ground_truth"
EVAL_JSON_PATH = PHOTO_GT_DIR / "audio_vs_photo_evaluation.json"
MASTER_XLSX_PATH = BASE_DIR / "all_patient_records.xlsx"
EXCEL_DIR = BASE_DIR / "excel_records"
SWARNIMA_GOLD_PATH = TRANSCRIPT2RECORD_ROOT / "examples" / "swarnima_record.json"

st.set_page_config(
    page_title="GIMS Cancer Checkup — Multimodal Clinical AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #1F3A5F 0%, #2C5282 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.93rem;
        color: #E2E8F0;
        margin: 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #1F3A5F;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #137333;
        margin-top: 0.25rem;
    }
    .turn-box {
        max-height: 460px;
        overflow-y: auto;
        padding: 0.5rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
    }
    .turn-clinician {
        background: #EEF4FB;
        border-left: 4px solid #1F3A5F;
        padding: 0.55rem 0.75rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
    .turn-respondent {
        background: #ECFDF5;
        border-left: 4px solid #0F766E;
        padding: 0.55rem 0.75rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
    .speaker-tag {
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        display: block;
        margin-bottom: 0.15rem;
    }
    .tag-clinician { color: #1F3A5F; }
    .tag-respondent { color: #0F766E; }
</style>
"""


@st.cache_resource
def get_schema_specs() -> list[FieldSpec]:
    """Load flattened cancer checkup schema fields once per session."""
    return flatten(load_schema(SCHEMA_PATH))


@st.cache_resource
def get_api_clients() -> tuple[Any, Any, Any]:
    """Initialize SarvamAI, OpenAI, and LLMChatAdapter clients cleanly."""
    return pad.build_clients()


def load_workspace_snapshot(specs: list[FieldSpec]) -> dict[str, Any]:
    """Load current audio records, diarized logs, photo ground truth, audits, and evaluation."""
    audio_records: dict[str, dict[str, Any]] = {}
    audio_audits: dict[str, dict[str, Any]] = {}
    diarized: dict[str, dict[str, Any]] = {}

    if AUDIO_RECORDS_DIR.exists():
        for p in sorted(AUDIO_RECORDS_DIR.glob("*_record.json")):
            pid = p.stem.removesuffix("_record")
            audio_records[pid] = json.loads(p.read_text(encoding="utf-8"))
            audit_p = AUDIO_RECORDS_DIR / f"{pid}_record.audit.json"
            if audit_p.exists():
                audio_audits[pid] = json.loads(audit_p.read_text(encoding="utf-8"))

    if AUDIO_OUTPUT_DIR.exists():
        for p in sorted(AUDIO_OUTPUT_DIR.glob("*_diarized.json")):
            pid = p.stem.removesuffix("_diarized")
            diarized[pid] = json.loads(p.read_text(encoding="utf-8"))

    photo_records: dict[str, dict[str, Any]] = {}
    photo_audits: dict[str, dict[str, Any]] = {}
    if PHOTO_GT_DIR.exists():
        for p in sorted(PHOTO_GT_DIR.glob("*_ground_truth.json")):
            pid = p.stem.removesuffix("_ground_truth")
            photo_records[pid] = json.loads(p.read_text(encoding="utf-8"))
            audit_p = PHOTO_GT_DIR / f"{pid}_doc_understanding_audit.json"
            if audit_p.exists():
                photo_audits[pid] = json.loads(audit_p.read_text(encoding="utf-8"))

    photo_files: dict[str, Path] = {}
    if PHOTOS_DIR.exists():
        for p in sorted(PHOTOS_DIR.glob("*.jpeg")):
            photo_files[p.stem] = p

    audio_media: dict[str, Path] = {}
    if WAV_FILES_DIR.exists():
        for p in sorted(WAV_FILES_DIR.glob("*.wav")):
            if not p.stem.endswith("_sample"):
                audio_media[p.stem] = p
    if AUDIO_FILES_DIR.exists():
        for p in sorted(AUDIO_FILES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in pad.SUPPORTED_EXTENSIONS:
                pid = p.name.split(".")[0]
                audio_media.setdefault(pid, p)

    eval_data: dict[str, Any] = {}
    if EVAL_JSON_PATH.exists():
        eval_data = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
    elif audio_records and photo_records:
        paired = sorted(set(audio_records) & set(photo_records))
        if paired:
            strict_res = {p: eav.score_pair(audio_records[p], photo_records[p], specs, normalized=False) for p in paired}
            norm_res = {p: eav.score_pair(audio_records[p], photo_records[p], specs, normalized=True) for p in paired}
            eval_data = {
                "paired_patients": paired,
                "audio_only_unpaired": sorted(set(audio_records) - set(photo_records)),
                "photo_only_unpaired": sorted(set(photo_records) - set(audio_records)),
                "schema_keys": len(specs),
                "strict": {"per_patient": strict_res, **eav._aggregate_metrics(strict_res)},
                "clinically_normalized": {"per_patient": norm_res, **eav._aggregate_metrics(norm_res)},
            }

    all_patients = sorted(set(audio_records) | set(photo_records))
    return {
        "all_patients": all_patients,
        "audio_records": audio_records,
        "audio_audits": audio_audits,
        "diarized": diarized,
        "photo_records": photo_records,
        "photo_audits": photo_audits,
        "photo_files": photo_files,
        "audio_media": audio_media,
        "eval_data": eval_data,
    }


def _format_val(val: Any) -> str:
    """Format JSON field value consistently for dataframe display."""
    if val is None:
        return ""
    if isinstance(val, list):
        return ", ".join(str(x) for x in val)
    return str(val)


def build_patient_comparison_df(
    specs: list[FieldSpec],
    photo_rec: dict[str, Any] | None,
    photo_audit: dict[str, Any] | None,
    audio_rec: dict[str, Any] | None,
) -> pd.DataFrame:
    """Create a 53-row comparison DataFrame for one patient."""
    entities = (photo_audit or {}).get("entities", {})
    rows = []
    for spec in specs:
        fid = spec.field_id
        p_val = photo_rec.get(fid) if photo_rec is not None else None
        a_val = audio_rec.get(fid) if audio_rec is not None else None
        ent = entities.get(fid, {})
        status, norm_ok = exl._classify_field_status(fid, photo_rec, audio_rec)
        rows.append(
            {
                "Section": spec.section,
                "Field ID": fid,
                "Form Label": spec.label,
                "Photo Ground Truth": _format_val(p_val) if photo_rec is not None else "-",
                "Visual Evidence": ent.get("raw_visual_text", "") if photo_rec is not None else "-",
                "Conf": f"{ent['confidence']:.2f}" if isinstance(ent.get("confidence"), (int, float)) else "-",
                "Audio Extracted": _format_val(a_val) if audio_rec is not None else "-",
                "Strict Status": status,
                "Normalized Match": norm_ok,
            }
        )
    return pd.DataFrame(rows)


def style_comparison_df(df: pd.DataFrame) -> Any:
    """Apply subtle green/red/grey status highlights to a comparison DataFrame."""
    def _highlight_status(val: Any) -> str:
        s = str(val)
        if s == "Exact Match" or s == "Yes":
            return "background-color: #E6F4EA; color: #137333; font-weight: 600;"
        if s.startswith("Mismatch") or s == "No":
            return "background-color: #FCE8E6; color: #C5221F; font-weight: 600;"
        if "Empty" in s:
            return "background-color: #F1F3F4; color: #5F6368;"
        return "background-color: #FEF7E0; color: #B06000;"

    subset_cols = [c for c in ("Strict Status", "Normalized Match") if c in df.columns]
    return df.style.map(_highlight_status, subset=subset_cols)


def build_excel_bytes_for_patient(
    patient: str,
    specs: list[FieldSpec],
    photo_rec: dict[str, Any] | None,
    photo_audit: dict[str, Any] | None,
    audio_rec: dict[str, Any] | None,
    eval_data: dict[str, Any],
) -> bytes:
    """Generate a single-patient .xlsx workbook in memory for immediate download."""
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        exl.write_per_patient_workbook(
            patient=patient,
            specs=specs,
            photo_rec=photo_rec,
            photo_audit=photo_audit,
            audio_rec=audio_rec,
            eval_data=eval_data,
            out_path=tmp_path,
        )
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def load_oriented_image(image_path: Path) -> Image.Image:
    """Open an image and apply EXIF orientation cleanly."""
    with Image.open(image_path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def render_kpi_row(items: list[tuple[str, str, str]]) -> None:
    """Render clean metric cards across columns."""
    cols = st.columns(len(items))
    for col, (label, val, sub) in zip(cols, items):
        col.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(val)}</div>'
            f'<div class="kpi-delta">{html.escape(sub)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def render_turns_html(turns: list[dict[str, str]]) -> str:
    """Render diarized conversation turns with CLINICIAN / RESPONDENT styling."""
    blocks = ['<div class="turn-box">']
    for t in turns:
        spk = str(t.get("speaker", "UNKNOWN")).upper()
        txt = html.escape(str(t.get("text", "")))
        if spk == "CLINICIAN":
            blocks.append(
                f'<div class="turn-clinician">'
                f'<span class="speaker-tag tag-clinician">CLINICIAN</span>{txt}</div>'
            )
        else:
            blocks.append(
                f'<div class="turn-respondent">'
                f'<span class="speaker-tag tag-respondent">{html.escape(spk)}</span>{txt}</div>'
            )
    blocks.append("</div>")
    return "".join(blocks)


def render_benchmark_tab(data: dict[str, Any], specs: list[FieldSpec]) -> None:
    """Tab 1: End-to-End Evaluation Metrics, Plots & Section Breakdown."""
    eval_data = data.get("eval_data", {})
    if not eval_data:
        st.warning("Evaluation JSON not found yet. Run `evaluate_audio_vs_photo_gt.py` first.")
        return

    mode_choice = st.radio(
        "Evaluation Mode",
        ["Strict Schema Match (Primary)", "Clinically Normalized (Token Containment)"],
        horizontal=True,
    )
    mode_key = "strict" if mode_choice.startswith("Strict") else "clinically_normalized"
    block = eval_data[mode_key]
    mm = block["macro_mean"]
    mp = block["micro_pooled"]

    render_kpi_row([
        ("Macro Mean Precision", f"{mm['precision']*100:.2f}%", f"Micro Pooled: {mp['precision']*100:.2f}%"),
        ("Macro Mean Recall", f"{mm['recall']*100:.2f}%", f"Micro Pooled: {mp['recall']*100:.2f}%"),
        ("Macro Mean F1-Score", f"{mm['f1']*100:.2f}%", f"Micro Pooled: {mp['f1']*100:.2f}%"),
        ("Macro Mean Accuracy", f"{mm['accuracy']*100:.2f}%", f"Across {eval_data['schema_keys']} schema keys"),
    ])

    st.write("")
    c1, c2 = st.columns(2)

    paired = eval_data["paired_patients"]
    per_patient_rows = []
    for p in paired:
        r = block["per_patient"][p]
        per_patient_rows.append({
            "Patient": p,
            "TP": r["tp"],
            "FP": r["fp"],
            "FN": r["fn"],
            "TN": r["tn"],
            "Precision (%)": round(r["precision"] * 100, 2),
            "Recall (%)": round(r["recall"] * 100, 2),
            "F1-Score (%)": round(r["f1"] * 100, 2),
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "Mismatches": len(r["mismatches"]),
        })
    df_patients = pd.DataFrame(per_patient_rows)

    with c1:
        st.subheader("Per-Patient Performance vs Photo Ground Truth")
        fig_p = go.Figure()
        palette = {
            "Precision (%)": "#1F3A5F",
            "Recall (%)": "#2E6F95",
            "F1-Score (%)": "#0F766E",
            "Accuracy (%)": "#52796F",
        }
        for metric_col, color in palette.items():
            fig_p.add_trace(
                go.Bar(
                    name=metric_col.replace(" (%)", ""),
                    x=df_patients["Patient"],
                    y=df_patients[metric_col],
                    marker_color=color,
                    text=[f"{v:.0f}%" for v in df_patients[metric_col]],
                    textposition="outside",
                    textfont=dict(size=10),
                    cliponaxis=False,
                )
            )
        fig_p.update_layout(
            barmode="group",
            bargap=0.2,
            bargroupgap=0.08,
            yaxis=dict(title="Score (%)", range=[0, 110]),
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            height=370,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_p, width="stretch")

    with c2:
        st.subheader("Strict Performance by Form Section")
        sec_rows = []
        for sec, sc in eval_data["strict"]["by_section"].items():
            sec_rows.append({
                "Section": sec,
                "F1 (%)": round(sc["f1"] * 100, 2),
                "Accuracy (%)": round(sc["accuracy"] * 100, 2),
                "Precision (%)": round(sc["precision"] * 100, 2),
                "Recall (%)": round(sc["recall"] * 100, 2),
                "Fields": sc["fields"],
            })
        df_sec = pd.DataFrame(sec_rows).sort_values("F1 (%)", ascending=True)
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Bar(
                name="F1-Score (%)",
                y=df_sec["Section"],
                x=df_sec["F1 (%)"],
                orientation="h",
                marker_color="#1F3A5F",
                text=[f"{v:.1f}%" for v in df_sec["F1 (%)"]],
                textposition="outside",
            )
        )
        fig_s.add_trace(
            go.Bar(
                name="Accuracy (%)",
                y=df_sec["Section"],
                x=df_sec["Accuracy (%)"],
                orientation="h",
                marker_color="#0F766E",
                text=[f"{v:.1f}%" for v in df_sec["Accuracy (%)"]],
                textposition="outside",
            )
        )
        fig_s.update_layout(
            barmode="group",
            xaxis=dict(title="Score (%)", range=[0, 112]),
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            height=370,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_s, width="stretch")

    st.subheader("Detailed Evaluation Summary Table")
    st.dataframe(df_patients, width="stretch", hide_index=True)

    # Unseen Swarnima VLM ground-truth extraction sanity check
    if "Swarnima" in data["photo_records"] and SWARNIMA_GOLD_PATH.exists():
        sw_gold = json.loads(SWARNIMA_GOLD_PATH.read_text(encoding="utf-8"))
        sw_cmp = compare_records(data["photo_records"]["Swarnima"], sw_gold)
        st.info(
            f"**Document Understanding Sanity Check (Unseen `Swarnima.jpeg` vs official `swarnima_record.json`)**: "
            f"**{sw_cmp['exact_match']}/{sw_cmp['fields']} ({sw_cmp['accuracy']*100:.2f}% exact match)** using 1-shot `ManojKumar.jpeg` with zero leakage."
        )


def render_patient_explorer_tab(data: dict[str, Any], specs: list[FieldSpec]) -> None:
    """Tab 2: Audio Player + Diarized Transcript + Clinical Photo + 53-Key Comparison."""
    all_patients = data["all_patients"]
    if not all_patients:
        st.warning("No patient records found in workspace.")
        return

    top_c1, top_c2, top_c3 = st.columns([1.8, 2.2, 3.2])
    selected = top_c1.selectbox(
        "Select Patient",
        all_patients,
        index=all_patients.index("Swarnima") if "Swarnima" in all_patients else 0,
    )
    photo_rec = data["photo_records"].get(selected)
    photo_audit = data["photo_audits"].get(selected)
    audio_rec = data["audio_records"].get(selected)
    diar = data["diarized"].get(selected)
    eval_data = data.get("eval_data", {})

    modality_val, modality_sub = (
        ("Paired", "Audio + Clinical Photo")
        if (photo_rec and audio_rec)
        else (("Photo Only", "Clinical Form GT") if photo_rec else ("Audio Only", "Consultation STT"))
    )
    top_c2.metric("Modality Coverage", modality_val, delta=modality_sub, delta_color="off")

    strict_patient = eval_data.get("strict", {}).get("per_patient", {}).get(selected)
    if strict_patient:
        top_c3.metric(
            f"{selected} Strict Agreement",
            f"F1 {strict_patient['f1']*100:.1f}% | Acc {strict_patient['accuracy']*100:.1f}%",
            delta=f"P {strict_patient['precision']*100:.1f}% · R {strict_patient['recall']*100:.1f}% · {len(strict_patient['mismatches'])} diffs",
        )
    else:
        populated_cnt = sum(
            1 for v in (photo_rec or audio_rec or {}).values() if v not in (None, [])
        )
        top_c3.metric("Populated Schema Keys", f"{populated_cnt} / {len(specs)}")

    col_audio, col_photo = st.columns(2)
    with col_audio:
        st.subheader("Consultation Audio & Diarized Transcript")
        media_path = data["audio_media"].get(selected)
        if media_path and media_path.exists():
            if media_path.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg"}:
                st.audio(str(media_path))
            else:
                st.video(str(media_path))
        else:
            st.caption("No consultation audio file linked for this patient.")

        if diar:
            turns = diar.get("turns", [])
            st.caption(
                f"Model: `{diar.get('asr_model', 'saaras:v4')}` (`{diar.get('asr_mode', 'codemix')}`) | "
                f"Duration: `{diar.get('duration_seconds', '-')}s` | Total Turns: `{len(turns)}`"
            )
            st.markdown(render_turns_html(turns), unsafe_allow_html=True)
        else:
            st.info("No audio transcript available (Photo-only subject).")

    with col_photo:
        st.subheader("Clinical Form Photo & Document Understanding Bands")
        photo_path = data["photo_files"].get(selected)
        if photo_path and photo_path.exists():
            show_bands = st.toggle("Inspect 4 Section Crops Sent to VLM", value=False, key=f"bands_{selected}")
            if not show_bands:
                img = load_oriented_image(photo_path)
                st.image(img, caption=f"{photo_path.name} (EXIF-normalized)", width="stretch")
            else:
                band_cols = st.columns(2)
                for i, band in enumerate(due.SECTION_BANDS):
                    with Image.open(photo_path) as im:
                        oriented = ImageOps.exif_transpose(im).convert("RGB")
                        w, h = oriented.size
                        y0 = int(band["y_range"][0] * h)
                        y1 = int(band["y_range"][1] * h)
                        crop = oriented.crop((0, y0, w, y1))
                    band_cols[i % 2].image(
                        crop,
                        caption=f"{band['name']} ({', '.join(sorted(band['sections']))})",
                        width="stretch",
                    )
            if photo_audit:
                st.caption(
                    f"Model: `{photo_audit.get('model')}` | "
                    f"Leave-One-Out Few-Shot Exemplars: `{photo_audit.get('few_shot_exemplars')}` | "
                    f"Schema Validation Errors: `{len(photo_audit.get('schema_validation_errors', []))}`"
                )
        else:
            st.info("No clinical paper form photo available (Audio-only subject).")

    st.divider()
    st.subheader(f"All 53 Structured Keys — {selected}")

    f1, f2 = st.columns(2)
    section_filter = f1.selectbox("Filter Section", ["All"] + list(dict.fromkeys(s.section for s in specs)))
    status_filter = f2.selectbox("Filter Status", ["All", "Mismatches Only", "Exact Match Only"])

    df_cmp = build_patient_comparison_df(specs, photo_rec, photo_audit, audio_rec)
    if section_filter != "All":
        df_cmp = df_cmp[df_cmp["Section"] == section_filter]
    if status_filter == "Mismatches Only":
        df_cmp = df_cmp[df_cmp["Strict Status"].str.startswith("Mismatch")]
    elif status_filter == "Exact Match Only":
        df_cmp = df_cmp[df_cmp["Strict Status"] == "Exact Match"]

    st.dataframe(style_comparison_df(df_cmp), width="stretch", height=520, hide_index=True)

    d1, d2, d3 = st.columns(3)
    xlsx_bytes = build_excel_bytes_for_patient(selected, specs, photo_rec, photo_audit, audio_rec, eval_data)
    d1.download_button(
        "Download Excel (.xlsx)",
        data=xlsx_bytes,
        file_name=f"{selected}_record.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    if photo_rec is not None:
        d2.download_button(
            "Download Photo GT (.json)",
            data=json.dumps(photo_rec, indent=2, ensure_ascii=False),
            file_name=f"{selected}_ground_truth.json",
            mime="application/json",
            width="stretch",
        )
    if audio_rec is not None:
        d3.download_button(
            "Download Audio (.json)",
            data=json.dumps(audio_rec, indent=2, ensure_ascii=False),
            file_name=f"{selected}_record.json",
            mime="application/json",
            width="stretch",
        )


def render_live_audio_tab(data: dict[str, Any], specs: list[FieldSpec]) -> None:
    """Tab 3: Live Audio Consultation -> Sarvam STT -> Role Diarization -> Schema JSON."""
    st.subheader("Live End-to-End Audio Consultation Pipeline")
    st.caption(
        "Upload any consultation audio/video (`.mp4`, `.mpeg`, `.m4a`, `.wav`, `.mp3`) or test an existing sample live through "
        "16 kHz WAV preprocessing -> Sarvam AI `saaras:v4` -> `CLINICIAN`/`RESPONDENT` attribution -> `transcript2record`."
    )

    c1, c2 = st.columns([2, 1])
    uploaded = c1.file_uploader(
        "Upload Consultation Audio / Video",
        type=["wav", "mp3", "mp4", "mpeg", "m4a", "aac", "flac", "ogg"],
    )
    existing_audio = sorted(data["audio_media"].keys())
    fallback_choice = c2.selectbox("Or Run on Workspace Sample", ["(Use Uploaded File)"] + existing_audio)

    run_btn = st.button("Run Live Audio -> Schema Record Pipeline", type="primary")
    if run_btn:
        sarvam_client, _, llm_pipeline = get_api_clients()
        if sarvam_client is None:
            st.error("SarvamAI client not initialized. Check SARVAM_API_KEY in `.env` or environment.")
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            if uploaded is not None:
                patient_id = Path(uploaded.name).stem.split(".")[0] or "LivePatient"
                src_path = tmp_root / uploaded.name
                src_path.write_bytes(uploaded.read())
            elif fallback_choice != "(Use Uploaded File)":
                patient_id = fallback_choice
                src_path = data["audio_media"][fallback_choice]
            else:
                st.warning("Upload an audio/video file or choose a workspace sample first.")
                return

            with st.status(f"Processing consultation for **{patient_id}**...", expanded=True) as status:
                t0 = time.time()
                st.write("1/4 Transcribing & acoustically diarizing via Sarvam AI `saaras:v4`...")
                wav_dir = tmp_root / "wav"
                wav_dir.mkdir(exist_ok=True)
                sarvam_dir = tmp_root / "sarvam_json"
                sarvam_dir.mkdir(exist_ok=True)
                stt_res = pad.audio2transcript_agent(
                    str(src_path),
                    sarvam_client=sarvam_client,
                    wav_dir=str(wav_dir),
                    sarvam_json_dir=str(sarvam_dir),
                )

                st.write("2/4 Attributing clinical roles (`CLINICIAN` / `RESPONDENT`)...")
                diar_res = pad.diarization_agent(
                    transcript=stt_res["transcript"],
                    llm_pipeline=llm_pipeline,
                    diarized_entries=stt_res["diarized_entries"],
                )
                diar_txt_path = tmp_root / f"{patient_id}_diarized.txt"
                diar_txt_path.write_text(diar_res["text"], encoding="utf-8")

                st.write("3/4 Extracting & validating 53-key Cancer Checkup schema (`transcript2record`)...")
                rec, audit = run_t2r(
                    str(diar_txt_path),
                    str(SCHEMA_PATH),
                    opts=Options(reference_date=dt.date(2025, 11, 25), name_hint=patient_id),
                )
                rec = pad.llm_refine_needs_review_fields(
                    rec, audit, specs, diar_res["text"], llm_pipeline, validate
                )
                errs = validate(rec, specs)

                st.write("4/4 Preparing downloadable structured JSON & Excel workbook...")
                elapsed = time.time() - t0
                status.update(label=f"Completed **{patient_id}** in {elapsed:.1f}s ({len(errs)} schema errors)", state="complete")

            st.session_state["live_audio_result"] = {
                "patient": patient_id,
                "duration": stt_res["duration_seconds"],
                "turns": diar_res["turns"],
                "record": rec,
                "errors": errs,
                "elapsed": elapsed,
            }

    res = st.session_state.get("live_audio_result")
    if res:
        st.success(
            f"**{res['patient']}** — Processed in `{res['elapsed']:.1f}s` | Duration `{res['duration']}s` | "
            f"Turns `{len(res['turns'])}` | Schema Validation Errors `{len(res['errors'])}`"
        )
        col_l, col_r = st.columns([1, 1.3])
        with col_l:
            st.markdown("#### Role-Attributed Dialogue")
            st.markdown(render_turns_html(res["turns"]), unsafe_allow_html=True)
        with col_r:
            st.markdown("#### Extracted 53-Key Schema Record")
            df_live = pd.DataFrame([
                {
                    "Section": s.section,
                    "Field ID": s.field_id,
                    "Label": s.label,
                    "Extracted Value": _format_val(res["record"].get(s.field_id)),
                }
                for s in specs
            ])
            st.dataframe(df_live, width="stretch", height=460, hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Live JSON",
            data=json.dumps(res["record"], indent=2, ensure_ascii=False),
            file_name=f"{res['patient']}_live_audio_record.json",
            mime="application/json",
            width="stretch",
        )
        d2.download_button(
            "Download Live Excel (.xlsx)",
            data=build_excel_bytes_for_patient(res["patient"], specs, None, None, res["record"], {}),
            file_name=f"{res['patient']}_live_audio_record.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )


def render_live_photo_tab(data: dict[str, Any], specs: list[FieldSpec]) -> None:
    """Tab 4: Live Few-Shot Multimodal Document Understanding on Clinical Form Photos."""
    st.subheader("Live Few-Shot Document Understanding (`gpt-4.1-2025-04-14`)")
    st.caption(
        "Upload a handwritten GIMS clinical form photo (or run live on any workspace photo using zero-leakage "
        "4-band section-cropped few-shot exemplars)."
    )

    c1, c2 = st.columns([2, 1])
    uploaded_img = c1.file_uploader("Upload Clinical Checkup Form Photo", type=["jpg", "jpeg", "png"])
    existing_photos = sorted(data["photo_files"].keys())
    photo_choice = c2.selectbox("Or Select Workspace Form Photo", ["(Use Uploaded Photo)"] + existing_photos)

    run_btn = st.button("Run 4-Band Few-Shot Document Understanding", type="primary")
    if run_btn:
        _, openai_client, _ = get_api_clients()
        if openai_client is None:
            st.error("OpenAI client not initialized. Check OPENAI_API_KEY in `.env` or environment.")
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            if uploaded_img is not None:
                patient_id = Path(uploaded_img.name).stem or "UploadedForm"
                img_path = tmp_root / uploaded_img.name
                img_path.write_bytes(uploaded_img.read())
            elif photo_choice != "(Use Uploaded Photo)":
                patient_id = photo_choice
                img_path = data["photo_files"][photo_choice]
            else:
                st.warning("Upload a photo or select an existing clinical photo first.")
                return

            with st.status(f"Running 4-band few-shot extraction on **{patient_id}**...", expanded=True) as status:
                t0 = time.time()
                exemplars = due.build_exemplars(specs)
                result = due.extract_single_form(
                    patient_name=patient_id,
                    image_path=img_path,
                    specs=specs,
                    exemplars=exemplars,
                    openai_client=openai_client,
                    model=due.VLM_MODEL,
                )
                elapsed = time.time() - t0
                status.update(
                    label=f"Completed **{patient_id}** in {elapsed:.1f}s ({len(result['schema_validation_errors'])} schema errors)",
                    state="complete",
                )

            st.session_state["live_photo_result"] = {
                **result,
                "image_bytes": img_path.read_bytes(),
                "elapsed": elapsed,
            }

    res = st.session_state.get("live_photo_result")
    if res:
        st.success(
            f"**{res['patient']}** — Few-shot exemplars `{res['few_shot_exemplars']}` | "
            f"Tokens `{res['usage']['total_tokens']}` | Time `{res['elapsed']:.1f}s` | "
            f"Schema Validation Errors `{len(res['schema_validation_errors'])}`"
        )
        col_img, col_tbl = st.columns([1, 1.4])
        with col_img:
            with Image.open(io.BytesIO(res["image_bytes"])) as im:
                st.image(ImageOps.exif_transpose(im).convert("RGB"), caption=res["patient"], width="stretch")
        with col_tbl:
            rows = []
            for s in specs:
                ent = res["entities"].get(s.field_id, {})
                rows.append({
                    "Section": s.section,
                    "Field ID": s.field_id,
                    "Raw Visual Evidence": ent.get("raw_visual_text", ""),
                    "Method": ent.get("extraction_type", ""),
                    "Normalized Value": _format_val(res["record"].get(s.field_id)),
                    "Conf": round(float(ent.get("confidence", 0.0)), 2),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", height=520, hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Photo GT JSON",
            data=json.dumps(res["record"], indent=2, ensure_ascii=False),
            file_name=f"{res['patient']}_ground_truth.json",
            mime="application/json",
            width="stretch",
        )
        audio_match = data["audio_records"].get(res["patient"])
        d2.download_button(
            "Download Photo GT Excel (.xlsx)",
            data=build_excel_bytes_for_patient(res["patient"], specs, res["record"], res, audio_match, data.get("eval_data", {})),
            file_name=f"{res['patient']}_record.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    specs = get_schema_specs()
    data = load_workspace_snapshot(specs)

    with st.sidebar:
        st.markdown("### 🏥 Pipeline Snapshot")
        st.write(f"- **Schema Keys:** `{len(specs)}` leaf fields")
        st.write(f"- **Audio Records:** `{len(data['audio_records'])}` patients")
        st.write(f"- **Photo Ground Truths:** `{len(data['photo_records'])}` forms")
        paired_cnt = len(data.get("eval_data", {}).get("paired_patients", []))
        st.write(f"- **Paired Evaluation:** `{paired_cnt}` patients")

        st.divider()
        st.markdown("### 📥 Master Exports")
        if MASTER_XLSX_PATH.exists():
            st.download_button(
                "Master Workbook (.xlsx)",
                data=MASTER_XLSX_PATH.read_bytes(),
                file_name="all_patient_records.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        csv_path = PHOTO_GT_DIR / "audio_vs_photo_evaluation.csv"
        if csv_path.exists():
            st.download_button(
                "Evaluation Metrics (.csv)",
                data=csv_path.read_bytes(),
                file_name="audio_vs_photo_evaluation.csv",
                mime="text/csv",
                width="stretch",
            )
        if st.button("Refresh Workspace Files", width="stretch"):
            st.rerun()

        st.divider()
        st.markdown(
            "**Stack:**\n"
            "- STT: Sarvam `saaras:v4` (`codemix`)\n"
            "- Diarization: `CLINICIAN` / `RESPONDENT`\n"
            "- Schema: `transcript2record`\n"
            "- Vision GT: 4-band Few-Shot `gpt-4.1`"
        )

    st.markdown(
        '<div class="hero-card">'
        '<div class="hero-title">Clinical Hindi Consultation Speech-to-Record &amp; Document Understanding</div>'
        '<div class="hero-sub">GIMS Greater Noida Cancer Health Checkup · Bilingual Audio Pipeline + Few-Shot Multimodal Form Ground Truth + Quantitative Benchmark</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Evaluation & Overview",
        "🩺 Patient Multimodal Explorer",
        "🎙️ Live Audio Pipeline",
        "📷 Live Photo Document Understanding",
    ])
    with tab1:
        render_benchmark_tab(data, specs)
    with tab2:
        render_patient_explorer_tab(data, specs)
    with tab3:
        render_live_audio_tab(data, specs)
    with tab4:
        render_live_photo_tab(data, specs)


if __name__ == "__main__":
    main()
