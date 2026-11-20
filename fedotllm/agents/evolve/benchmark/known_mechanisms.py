"""Stable registry of benchmark defects that cannot count as novel findings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REGISTRY_PATH = Path(__file__).with_name("known_mechanisms.json")


def load_known_mechanisms(path: Path = REGISTRY_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported known-mechanism registry schema")
    rows = payload.get("mechanisms")
    if not isinstance(rows, list) or not rows:
        raise ValueError("known-mechanism registry must contain mechanisms")
    required = {"case_id", "contract_id", "file_path", "mechanism", "proposed_change"}
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in rows:
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise ValueError("invalid known-mechanism registry row")
        case_id = str(raw["case_id"])
        if case_id in seen:
            raise ValueError(f"duplicate known mechanism: {case_id}")
        seen.add(case_id)
        result.append(
            {
                "case_id": case_id,
                "contract_id": str(raw["contract_id"]),
                "file_path": str(raw["file_path"]),
                "line": 0,
                "mechanism": str(raw["mechanism"]),
                "proposed_change": str(raw["proposed_change"]),
                "history_kind": "known_benchmark_defect",
            }
        )
    return result


def observed_contract_id(lead: dict[str, Any]) -> str:
    if lead.get("contract_id"):
        return str(lead["contract_id"]).strip()
    for entry in lead.get("evidence") or ():
        text = str(entry)
        if text.startswith("observed contract id:"):
            return text.partition(":")[2].strip()
    return ""


def _same_description(lead: dict, reference: dict, *, registry_entry=False) -> bool:
    # A verbatim registry sentence reveals the answer even if its path was
    # dropped. Historical shorthand can recur in independent source files.
    if not registry_entry and reference.get("file_path") != lead.get("file_path"):
        return False
    for key in ("mechanism", "proposed_change"):
        known = " ".join(str(reference.get(key) or "").casefold().split())
        value = " ".join(str(lead.get(key) or "").casefold().split())
        if known and (value == known or registry_entry and known in value):
            return True
    return False


def benchmark_case(lead: dict, registry: list[dict]) -> dict | None:
    contract = observed_contract_id(lead)
    for case in registry:
        if lead.get("case_id") == case["case_id"] or contract == case["contract_id"]:
            return case
    return next(
        (
            case
            for case in registry
            if _same_description(lead, case, registry_entry=True)
        ),
        None,
    )


def scout_visible_hypotheses(history: list[dict]) -> list[dict]:
    """Withhold evaluator cases and unlabelled copies of their historical wording."""
    if not history:
        return []
    registry = load_known_mechanisms()
    withheld, ordinary = [], []
    for row in history:
        if row.get("history_kind") == "known_benchmark_defect" or benchmark_case(
            row, registry
        ):
            withheld.append(row)
        else:
            ordinary.append(row)
    return [
        row
        for row in ordinary
        if not any(_same_description(row, item) for item in withheld)
    ]


def combined_known_mechanisms(findings_path: Path | None) -> list[dict[str, Any]]:
    """Combine immutable benchmark cases with append-only confirmed memory."""

    from fedotllm.agents.evolve.storage.replay import (
        confirmed_hypotheses_from_findings,
    )

    rows = [
        *load_known_mechanisms(),
        *confirmed_hypotheses_from_findings(findings_path),
    ]
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        identity = str(row.get("contract_id") or "").strip()
        if not identity:
            identity = json.dumps(
                {
                    "file_path": row.get("file_path"),
                    "mechanism": row.get("mechanism"),
                    "proposed_change": row.get("proposed_change"),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        if identity in seen:
            continue
        seen.add(identity)
        result.append(row)
    return result
