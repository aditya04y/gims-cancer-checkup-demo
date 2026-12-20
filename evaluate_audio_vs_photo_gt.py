"""Evaluate Audio-Pipeline Structured Records vs Photo-Extracted Ground Truth.

Compares audio-extracted structured JSON records under
`dataset_diarized_output/structured_records/{patient}_record.json` against the
few-shot Document Understanding photo ground truth under
`clinical_photos_ground_truth/{patient}_ground_truth.json`.

Computes per-patient, macro-mean, micro-pooled, and per-section metrics:
- Precision = TP / (TP + FP)
- Recall    = TP / (TP + FN)
- F1-score  = 2 * Precision * Recall / (Precision + Recall)
- Accuracy  = (TP + TN) / Total Schema Keys (53)

Where, for each schema key k in cancer_checkup_schema.json:
- `populated(v)` is True iff v is neither None nor empty list [].
- TP: both pred[k] & gold[k] populated and equal(pred[k], gold[k]).
- TN: both pred[k] & gold[k] unpopulated (both null or both []).
- Substitutions (pred != gold, both populated): 1 FP + 1 FN.
- Insertions (pred populated, gold unpopulated): 1 FP.
- Deletions (pred unpopulated, gold populated): 1 FN.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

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

from transcript2record.evaluate import compare as compare_records, equal as strict_equal
from transcript2record.schema import FieldSpec, flatten, load_schema

SCHEMA_PATH = BASE_DIR / "cancer_checkup_schema.json"
AUDIO_RECORDS_DIR = BASE_DIR / "dataset_diarized_output" / "structured_records"
PHOTO_GT_DIR = BASE_DIR / "clinical_photos_ground_truth"


def is_populated(val: Any) -> bool:
    """Return True if a schema field holds a non-empty extracted value."""
    if val is None:
        return False
    if isinstance(val, list) and len(val) == 0:
        return False
    if isinstance(val, str) and val.strip() == "":
        return False
    return True


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[.,;]+$", "", s.strip())).lower()


def lenient_field_equal(field_id: str, pred_val: Any, gold_val: Any) -> bool:
    """Clinically normalized equality (token containment for free-text names/degrees)."""
    if strict_equal(pred_val, gold_val):
        return True
    if not (isinstance(pred_val, str) and isinstance(gold_val, str)):
        return False
    p = _norm_text(pred_val)
    g = _norm_text(gold_val)
    if p == g:
        return True
    # Free-text demographics: first-name vs full-name, "MBBS" vs "MBBS graduate", etc.
    if field_id in {"name", "education", "occupation", "address", "foh_name"}:
        p_toks = set(re.findall(r"[a-z0-9]+", p))
        g_toks = set(re.findall(r"[a-z0-9]+", g))
        if p_toks and g_toks and (p_toks.issubset(g_toks) or g_toks.issubset(p_toks)):
            return True
    return False


def score_pair(
    pred: dict[str, Any],
    gold: dict[str, Any],
    specs: list[FieldSpec],
    *,
    normalized: bool = False,
) -> dict[str, Any]:
    """Compute TP, FP, FN, TN, Precision, Recall, F1, Accuracy over all 53 keys."""
    tp = fp = fn = tn = 0
    substitutions = 0
    insertions = 0
    deletions = 0
    mismatches: list[dict[str, Any]] = []
    section_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "fields": 0}
    )

    for spec in specs:
        fid = spec.field_id
        sec = spec.section
        p_val = pred.get(fid)
        g_val = gold.get(fid)
        p_pop = is_populated(p_val)
        g_pop = is_populated(g_val)
        section_counts[sec]["fields"] += 1

        if not p_pop and not g_pop:
            tn += 1
            section_counts[sec]["tn"] += 1
        elif p_pop and g_pop:
            matched = (
                lenient_field_equal(fid, p_val, g_val)
                if normalized
                else strict_equal(p_val, g_val)
            )
            if matched:
                tp += 1
                section_counts[sec]["tp"] += 1
            else:
                fp += 1
                fn += 1
                substitutions += 1
                section_counts[sec]["fp"] += 1
                section_counts[sec]["fn"] += 1
                mismatches.append(
                    {
                        "field_id": fid,
                        "section": sec,
                        "error_type": "substitution",
                        "audio_pred": p_val,
                        "photo_gt": g_val,
                    }
                )
        elif p_pop and not g_pop:
            fp += 1
            insertions += 1
            section_counts[sec]["fp"] += 1
            mismatches.append(
                {
                    "field_id": fid,
                    "section": sec,
                    "error_type": "insertion_extra_in_audio",
                    "audio_pred": p_val,
                    "photo_gt": g_val,
                }
            )
        else:  # not p_pop and g_pop
            fn += 1
            deletions += 1
            section_counts[sec]["fn"] += 1
            mismatches.append(
                {
                    "field_id": fid,
                    "section": sec,
                    "error_type": "deletion_missed_in_audio",
                    "audio_pred": p_val,
                    "photo_gt": g_val,
                }
            )

    total = len(specs)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    # Cross-check strict exact match count against transcript2record.evaluate.compare()
    official_cmp = compare_records(pred, gold)
    if not normalized:
        assert (tp + tn) == official_cmp["exact_match"], (
            f"Exact match sanity check mismatch: {tp + tn} vs {official_cmp['exact_match']}"
        )

    return {
        "fields": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "pred_populated": tp + fp,
        "gold_populated": tp + fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "section_counts": dict(section_counts),
        "mismatches": mismatches,
    }


def _aggregate_metrics(per_patient: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute Macro-Mean and Micro-Pooled P, R, F1, Accuracy."""
    n = len(per_patient)
    macro_p = sum(r["precision"] for r in per_patient.values()) / n
    macro_r = sum(r["recall"] for r in per_patient.values()) / n
    macro_f1 = sum(r["f1"] for r in per_patient.values()) / n
    macro_acc = sum(r["accuracy"] for r in per_patient.values()) / n

    tot_tp = sum(r["tp"] for r in per_patient.values())
    tot_fp = sum(r["fp"] for r in per_patient.values())
    tot_fn = sum(r["fn"] for r in per_patient.values())
    tot_tn = sum(r["tn"] for r in per_patient.values())
    tot_fields = sum(r["fields"] for r in per_patient.values())

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    micro_acc = (tot_tp + tot_tn) / tot_fields if tot_fields > 0 else 0.0

    # Pooled per-section metrics
    sec_pool: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "fields": 0}
    )
    for res in per_patient.values():
        for sec, sc in res["section_counts"].items():
            for k, v in sc.items():
                sec_pool[sec][k] += v

    section_summary: dict[str, dict[str, Any]] = {}
    for sec, sc in sec_pool.items():
        stp, sfp, sfn, stn, sf = sc["tp"], sc["fp"], sc["fn"], sc["tn"], sc["fields"]
        sp = stp / (stp + sfp) if (stp + sfp) > 0 else 1.0 if sfn == 0 else 0.0
        sr = stp / (stp + sfn) if (stp + sfn) > 0 else 1.0 if sfp == 0 else 0.0
        sf1 = (2 * sp * sr / (sp + sr)) if (sp + sr) > 0 else 0.0
        sacc = (stp + stn) / sf if sf > 0 else 0.0
        section_summary[sec] = {
            **sc,
            "precision": sp,
            "recall": sr,
            "f1": sf1,
            "accuracy": sacc,
        }

    return {
        "macro_mean": {
            "precision": macro_p,
            "recall": macro_r,
            "f1": macro_f1,
            "accuracy": macro_acc,
        },
        "micro_pooled": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "tn": tot_tn,
            "total_fields": tot_fields,
            "precision": micro_p,
            "recall": micro_r,
            "f1": micro_f1,
            "accuracy": micro_acc,
        },
        "by_section": section_summary,
    }


def _find_paired_subjects() -> tuple[list[str], list[str], list[str]]:
    """Identify paired subjects and single-modality-only subjects cleanly."""
    audio_map = {
        p.stem.removesuffix("_record"): p
        for p in sorted(AUDIO_RECORDS_DIR.glob("*_record.json"))
    }
    photo_map = {
        p.stem.removesuffix("_ground_truth"): p
        for p in sorted(PHOTO_GT_DIR.glob("*_ground_truth.json"))
    }
    paired = sorted(set(audio_map) & set(photo_map))
    audio_only = sorted(set(audio_map) - set(photo_map))
    photo_only = sorted(set(photo_map) - set(audio_map))
    return paired, audio_only, photo_only


def main() -> int:
    schema = load_schema(SCHEMA_PATH)
    specs = flatten(schema)
    paired, audio_only, photo_only = _find_paired_subjects()
    if not paired:
        raise RuntimeError(
            f"No paired audio vs photo GT records found in {AUDIO_RECORDS_DIR} & {PHOTO_GT_DIR}"
        )

    strict_results: dict[str, dict[str, Any]] = {}
    lenient_results: dict[str, dict[str, Any]] = {}

    for patient in paired:
        pred = json.loads((AUDIO_RECORDS_DIR / f"{patient}_record.json").read_text(encoding="utf-8"))
        gold = json.loads((PHOTO_GT_DIR / f"{patient}_ground_truth.json").read_text(encoding="utf-8"))
        strict_results[patient] = score_pair(pred, gold, specs, normalized=False)
        lenient_results[patient] = score_pair(pred, gold, specs, normalized=True)

    strict_agg = _aggregate_metrics(strict_results)
    lenient_agg = _aggregate_metrics(lenient_results)

    print("=" * 84)
    print("AUDIO EXTRACTION vs PHOTO-DERIVED GROUND TRUTH EVALUATION")
    print("=" * 84)
    print(f"Paired patients ({len(paired)}): {paired}")
    print(f"Audio-only (unpaired): {audio_only} | Photo-only (unpaired): {photo_only}")
    print(f"Schema keys per document: {len(specs)}\n")

    print("--- STRICT SCHEMA EVALUATION (Exact transcript2record Match) ---")
    header = (
        f"{'Patient':<12} | {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} | "
        f"{'Precision':>9} {'Recall':>8} {'F1-Score':>8} {'Accuracy':>8}"
    )
    print(header)
    print("-" * len(header))
    for patient in paired:
        r = strict_results[patient]
        print(
            f"{patient:<12} | {r['tp']:>3} {r['fp']:>3} {r['fn']:>3} {r['tn']:>3} | "
            f"{r['precision']*100:>8.2f}% {r['recall']*100:>7.2f}% "
            f"{r['f1']*100:>7.2f}% {r['accuracy']*100:>7.2f}%"
        )
    print("-" * len(header))
    mm = strict_agg["macro_mean"]
    mp = strict_agg["micro_pooled"]
    print(
        f"{'Macro Mean':<12} | {'-':>3} {'-':>3} {'-':>3} {'-':>3} | "
        f"{mm['precision']*100:>8.2f}% {mm['recall']*100:>7.2f}% "
        f"{mm['f1']*100:>7.2f}% {mm['accuracy']*100:>7.2f}%"
    )
    print(
        f"{'Micro Pool':<12} | {mp['tp']:>3} {mp['fp']:>3} {mp['fn']:>3} {mp['tn']:>3} | "
        f"{mp['precision']*100:>8.2f}% {mp['recall']*100:>7.2f}% "
        f"{mp['f1']*100:>7.2f}% {mp['accuracy']*100:>7.2f}%"
    )

    print("\n--- CLINICALLY NORMALIZED VIEW (Free-Text Token Containment Match) ---")
    lmm = lenient_agg["macro_mean"]
    lmp = lenient_agg["micro_pooled"]
    print(
        f"Macro Mean : Precision={lmm['precision']*100:.2f}% | Recall={lmm['recall']*100:.2f}% | "
        f"F1={lmm['f1']*100:.2f}% | Accuracy={lmm['accuracy']*100:.2f}%"
    )
    print(
        f"Micro Pool : Precision={lmp['precision']*100:.2f}% | Recall={lmp['recall']*100:.2f}% | "
        f"F1={lmp['f1']*100:.2f}% | Accuracy={lmp['accuracy']*100:.2f}%"
    )

    print("\n--- STRICT METRICS BY FORM SECTION (Pooled Across Paired Patients) ---")
    for sec, sc in strict_agg["by_section"].items():
        print(
            f"  {sec:<22}: P={sc['precision']*100:6.2f}% | R={sc['recall']*100:6.2f}% | "
            f"F1={sc['f1']*100:6.2f}% | Acc={sc['accuracy']*100:6.2f}% "
            f"(TP={sc['tp']}, FP={sc['fp']}, FN={sc['fn']}, TN={sc['tn']})"
        )

    print("\n--- FIELD-LEVEL DISCREPANCIES (STRICT) ---")
    for patient in paired:
        print(f"\n[{patient}] ({len(strict_results[patient]['mismatches'])} discrepancies):")
        for m in strict_results[patient]["mismatches"]:
            print(
                f"  - {m['field_id']} ({m['section']}, {m['error_type']}): "
                f"audio={m['audio_pred']!r} vs photo_gt={m['photo_gt']!r}"
            )

    eval_json = {
        "paired_patients": paired,
        "audio_only_unpaired": audio_only,
        "photo_only_unpaired": photo_only,
        "schema_keys": len(specs),
        "strict": {
            "per_patient": strict_results,
            **strict_agg,
        },
        "clinically_normalized": {
            "per_patient": lenient_results,
            **lenient_agg,
        },
    }
    json_out = PHOTO_GT_DIR / "audio_vs_photo_evaluation.json"
    csv_out = PHOTO_GT_DIR / "audio_vs_photo_evaluation.csv"
    json_out.write_text(json.dumps(eval_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "patient_or_aggregate",
                "mode",
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "recall",
                "f1_score",
                "accuracy",
            ]
        )
        for mode_label, res_map, agg in (
            ("strict", strict_results, strict_agg),
            ("normalized", lenient_results, lenient_agg),
        ):
            for p in paired:
                r = res_map[p]
                writer.writerow(
                    [
                        p,
                        mode_label,
                        r["tp"],
                        r["fp"],
                        r["fn"],
                        r["tn"],
                        round(r["precision"], 6),
                        round(r["recall"], 6),
                        round(r["f1"], 6),
                        round(r["accuracy"], 6),
                    ]
                )
            m_row = agg["macro_mean"]
            writer.writerow(
                [
                    "MACRO_MEAN",
                    mode_label,
                    "",
                    "",
                    "",
                    "",
                    round(m_row["precision"], 6),
                    round(m_row["recall"], 6),
                    round(m_row["f1"], 6),
                    round(m_row["accuracy"], 6),
                ]
            )
            p_row = agg["micro_pooled"]
            writer.writerow(
                [
                    "MICRO_POOLED",
                    mode_label,
                    p_row["tp"],
                    p_row["fp"],
                    p_row["fn"],
                    p_row["tn"],
                    round(p_row["precision"], 6),
                    round(p_row["recall"], 6),
                    round(p_row["f1"], 6),
                    round(p_row["accuracy"], 6),
                ]
            )

    print(f"\nSaved evaluation report to {json_out} and {csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
