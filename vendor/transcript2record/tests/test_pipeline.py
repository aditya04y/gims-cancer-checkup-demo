import datetime as dt
import json
from pathlib import Path

import pytest

from transcript2record import Options, run
from transcript2record.evaluate import compare
from transcript2record.extractors import extract_dob, extract_height
from transcript2record.numbers import number_values
from transcript2record.schema import flatten, load_schema, validate

EX = Path(__file__).resolve().parents[1] / "examples"
SCHEMA = EX / "cancer_checkup_schema.json"
REF = dt.date(2025, 11, 25)


def test_swarnima_matches_reference():
    gold = json.loads((EX / "swarnima_record.json").read_text())
    meta = json.loads((EX / "swarnima_meta.json").read_text())
    rec, audit = run(EX / "Swarnima.docx", SCHEMA, meta, Options(reference_date=REF))
    assert audit["validation_errors"] == []
    assert list(rec) == list(gold)                       # same keys, same order
    res = compare(rec, gold)
    wrong = {m["field"] for m in res["mismatches"]}
    # diet never answered in the audio; fast food: asked-but-unanswered → N by policy
    assert wrong <= {"diet_pattern", "fast_food_habit"}, wrong


def test_reference_record_is_schema_valid():
    specs = flatten(load_schema(SCHEMA))
    assert validate(json.loads((EX / "swarnima_record.json").read_text()), specs) == []


def test_synthetic_generic_speakers():
    rec, audit = run(EX / "ramesh_synthetic.txt", SCHEMA, None, Options(reference_date=REF, name_hint=None))
    assert audit["validation_errors"] == []
    exp = {
        "name": "Ramesh Kumar", "age": 45, "dob": "12/08/1980", "sex": "M", "education": "10th",
        "occupation": "Farmer", "marital_status": "Married", "address": "Dadri",
        "self_mobile_no": "9876543210", "monthly_fam_income": 25000, "health_insurance": "Ayushman",
        "weight": 72, "height": 170.2, "bp_systolic": 130, "bp_diastolic": 86, "pulse": 78,
        "past_medical_history": "Y", "pmh_conditions": ["Diabetes"], "pmh_duration": "5 years",
        "ever_screened_cancer": "N", "screened_cancer_types": [], "family_history_cancer": "N",
        "consume_tobacco_or_alcohol": "Y", "tobacco_use": "Smokeless", "tobacco_duration": ">10 years",
        "physical_activity": "Occasional", "unexplained_weight_loss": "N", "difficulty_opening_mouth": "Y",
    }
    bad = {k: (v, rec[k]) for k, v in exp.items() if rec[k] != v}
    assert not bad, bad
    assert rec["bmi"] == round(72 / 1.702 ** 2, 1)


@pytest.mark.parametrize("text,val", [("एक मेने में तू लेक्स", 200000), ("डेढ़ लाख", 150000),
                                      ("पच्चीस हजार", 25000), ("2 lacs", 200000), ("fifty thousand", 50000)])
def test_spoken_amounts(text, val):
    assert max(v["value"] for v in number_values(text) if v["scaled"]) == val


@pytest.mark.parametrize("text,cm", [("52", 157.5), ("5 फुट 7", 170.2), ("5'2\"", 157.5), ("162", 162), ("5.10", 177.8)])
def test_height(text, cm):
    assert extract_height(text).value == cm


def test_dob_merged_digits_and_age_check():
    assert extract_dob("35 1995", 30, REF).value == "03/05/1995"
    assert extract_dob("3 मई 1995", None, REF).value == "03/05/1995"
    assert "CONFLICT" in extract_dob("12/08/1980", 30, REF).note
