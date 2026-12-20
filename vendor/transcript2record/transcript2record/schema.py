"""Form-schema handling: flatten the custom form schema into an ordered list of
output fields, compile it to a strict JSON Schema (draft 2020-12, including
show_if conditionals), and validate records."""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from jsonschema import Draft202012Validator


@dataclass
class FieldSpec:
    field_id: str
    section: str
    label: str
    type: str
    values: list | None = None
    pattern: str | None = None
    fmt: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    required: bool = False
    show_if: dict | None = None
    parent: str | None = None
    unit: str | None = None
    derived_from: list | None = None
    order: int = 0
    raw: dict = field(default_factory=dict)

    @property
    def is_binary(self) -> bool:
        return self.type == "boolean" or (self.values is not None and set(self.values) == {"Y", "N"})


def load_schema(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flatten(schema: dict) -> list[FieldSpec]:
    """Depth-first, schema order. Object-typed fields (e.g. bp) are containers:
    only their children are emitted (bp_systolic, bp_diastolic)."""
    out: list[FieldSpec] = []

    def visit(f: dict, parent: str | None):
        if f.get("type") != "object":
            out.append(FieldSpec(
                field_id=f["field_id"], section=f.get("section", ""), label=f.get("label_en", ""),
                type=f.get("type", "string"), values=f.get("values"), pattern=f.get("pattern"),
                fmt=f.get("format"), minimum=f.get("min"), maximum=f.get("max"),
                required=bool(f.get("required", False)), show_if=f.get("show_if"), parent=parent,
                unit=f.get("unit"), derived_from=f.get("derived_from"), order=len(out), raw=f))
        for c in f.get("children", []) or []:
            visit(c, f["field_id"])

    for f in schema["fields"]:
        visit(f, None)
    return out


_JS_TYPE = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean", "array": "array"}


def _prop(spec: FieldSpec) -> dict:
    t = _JS_TYPE.get(spec.type, "string")
    p: dict = {"description": spec.label}
    if t == "array":
        p["type"] = "array"
        p["uniqueItems"] = True
        if spec.values:
            p["items"] = {"type": "string", "enum": spec.values}
        return p
    p["type"] = [t] if spec.required else [t, "null"]
    if spec.values:
        p["enum"] = list(spec.values) + ([] if spec.required else [None])
    if spec.pattern:
        p["pattern"] = spec.pattern
    if spec.fmt == "DD/MM/YYYY":
        p["pattern"] = r"^(0[1-9]|[12][0-9]|3[01])/(0[1-9]|1[0-2])/\d{4}$"
    if spec.minimum is not None:
        p["minimum"] = spec.minimum
    if spec.maximum is not None:
        p["maximum"] = spec.maximum
    return p


def build_json_schema(specs: list[FieldSpec], title: str = "record") -> dict:
    by_id = {s.field_id: s for s in specs}
    js = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        "type": "object",
        "properties": {s.field_id: _prop(s) for s in specs},
        "required": [s.field_id for s in specs],
        "additionalProperties": False,
        "allOf": [],
    }
    for s in specs:
        if not s.show_if:
            continue
        conds = {}
        for pid, val in s.show_if.items():
            pspec = by_id.get(pid)
            vals = val if isinstance(val, list) else [val]
            if pspec and pspec.type == "array":
                conds[pid] = {"type": "array", "contains": {"enum": vals}}
            else:
                conds[pid] = {"enum": vals}
        hidden = {"maxItems": 0} if s.type == "array" else {"type": "null"}
        js["allOf"].append({
            "if": {"properties": conds, "required": list(conds)},
            "else": {"properties": {s.field_id: hidden}},
        })
    return js


def validate(record: dict, specs: list[FieldSpec]) -> list[str]:
    js = build_json_schema(specs)
    errors = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
              for e in Draft202012Validator(js).iter_errors(record)]
    # Semantic checks the JSON Schema cannot express
    for s in specs:
        v = record.get(s.field_id)
        if s.fmt == "DD/MM/YYYY" and isinstance(v, str):
            try:
                dt.datetime.strptime(v, "%d/%m/%Y")
            except ValueError:
                errors.append(f"{s.field_id}: invalid calendar date {v}")
    w, h, b = record.get("weight"), record.get("height"), record.get("bmi")
    if all(isinstance(x, (int, float)) for x in (w, h, b)) and h:
        exp = w / (h / 100) ** 2
        if abs(exp - b) > 0.2:
            errors.append(f"bmi: {b} inconsistent with weight/height ({exp:.1f})")
    return errors
