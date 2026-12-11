"""Persistent local roster for employee directory maintenance."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path

from attrition_model import (
    BASE_DIR,
    FEATURES,
    TARGET,
    rescale_monthly_incomes,
)

ACTIVE_STATUS = "Active"
INACTIVE_STATUS = "Not active"
WORKING_STATUSES = (ACTIVE_STATUS, INACTIVE_STATUS)

ROSTER_PATH = Path(
    os.environ.get(
        "PEOPLEPULSE_EMPLOYEE_ROSTER_PATH",
        str(BASE_DIR / "data" / "employee_roster.json"),
    )
)


def load_employee_roster(
    source_records: list[dict], path: Path | None = None
) -> list[dict]:
    roster_path = path or ROSTER_PATH
    if not roster_path.exists():
        records = [
            {
                **record,
                "IsManaged": False,
                "WorkingStatus": (
                    INACTIVE_STATUS if record[TARGET] == 1 else ACTIVE_STATUS
                ),
            }
            for record in source_records
        ]
        _validate_records(records)
        save_employee_roster(records, roster_path)
        return records

    try:
        with roster_path.open("r", encoding="utf-8") as source:
            records = json.load(source)
    except json.JSONDecodeError as error:
        raise ValueError(f"Employee roster is not valid JSON: {roster_path}") from error

    if not isinstance(records, list):
        raise ValueError("Employee roster must contain a list of records.")
    changed = False
    legacy_roster = False
    for record in records:
        if not isinstance(record, dict) or not {
            "RecordID",
            "EmployeeID",
            "EmployeeName",
            TARGET,
            "IsManaged",
            *FEATURES,
        }.issubset(record):
            raise ValueError("Employee roster contains an incomplete record.")
        if "WorkingStatus" not in record:
            legacy_roster = True
            record["WorkingStatus"] = (
                INACTIVE_STATUS
                if record[TARGET] == 1
                else ACTIVE_STATUS
            )
            changed = True
    if legacy_roster and rescale_monthly_incomes(records):
        changed = True
    if legacy_roster:
        existing_record_ids = {record["RecordID"] for record in records}
        for source_record in source_records:
            if source_record["RecordID"] not in existing_record_ids:
                records.append(
                    {
                        **source_record,
                        "IsManaged": False,
                        "WorkingStatus": (
                            INACTIVE_STATUS
                            if source_record[TARGET] == 1
                            else ACTIVE_STATUS
                        ),
                    }
                )
                existing_record_ids.add(source_record["RecordID"])
                changed = True
    if rescale_monthly_incomes(records):
        changed = True
    _validate_records(records)
    if changed:
        save_employee_roster(records, roster_path)
    return records


def create_employee_record(
    records: list[dict],
    employee_id: str,
    employee_name: str,
    features: dict,
) -> dict:
    if any(
        record["EmployeeID"].casefold() == employee_id.casefold()
        for record in records
    ):
        raise ValueError("An employee with this ID already exists.")

    return {
        "RecordID": f"managed-{uuid.uuid4().hex}",
        "EmployeeID": employee_id,
        "EmployeeName": employee_name,
        **features,
        TARGET: None,
        "IsManaged": True,
        "WorkingStatus": ACTIVE_STATUS,
    }


def update_employee_status(
    records: list[dict], record_id: str, working_status: str
) -> list[dict]:
    if working_status not in WORKING_STATUSES:
        raise ValueError("Choose a valid working status.")
    if not any(record["RecordID"] == record_id for record in records):
        raise KeyError(record_id)
    return [
        {**record, "WorkingStatus": working_status}
        if record["RecordID"] == record_id
        else record
        for record in records
    ]


def save_employee_roster(records: list[dict], path: Path | None = None) -> None:
    roster_path = path or ROSTER_PATH
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=roster_path.parent,
            prefix=f".{roster_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(records, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        os.replace(temporary_path, roster_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_records(records) -> None:
    if not isinstance(records, list):
        raise ValueError("Employee roster must contain a list of records.")
    record_ids = set()
    employee_ids = set()
    required = {
        "RecordID",
        "EmployeeID",
        "EmployeeName",
        TARGET,
        "IsManaged",
        "WorkingStatus",
        *FEATURES,
    }
    for record in records:
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("Employee roster contains an incomplete record.")
        record_id = record["RecordID"]
        employee_id = record["EmployeeID"]
        if not isinstance(record_id, str) or not isinstance(employee_id, str):
            raise ValueError("Employee roster IDs must be text.")
        if record["WorkingStatus"] not in WORKING_STATUSES:
            raise ValueError("Employee roster contains an invalid working status.")
        if record_id in record_ids or employee_id.casefold() in employee_ids:
            raise ValueError("Employee roster contains duplicate IDs.")
        record_ids.add(record_id)
        employee_ids.add(employee_id.casefold())
