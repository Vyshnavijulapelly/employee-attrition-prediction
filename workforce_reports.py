"""Standard-library CSV and PDF exports for aggregate workforce reports."""

from __future__ import annotations

import csv
import io
import textwrap


def build_csv_report(
    summary: dict,
    metrics: dict,
    departments: list[dict],
    age_groups: list[dict],
    job_roles: list[dict],
    salary_groups: list[dict],
) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["PeoplePulse aggregate workforce report"])
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Employees", summary["total"]])
    writer.writerow(["Attrition cases", summary["leavers"]])
    writer.writerow(["Attrition rate", f"{summary['attrition_rate']:.6f}"])
    writer.writerow(["Average age", _number(summary["average_age"])])
    writer.writerow(["Average monthly income", _number(summary["average_income"])])
    writer.writerow(["Median monthly income", _number(summary["median_income"])])
    writer.writerow([])
    writer.writerow(["Model metric", "Value"])
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        writer.writerow([metric.replace("_", " ").title(), f"{metrics[metric]:.6f}"])
    writer.writerow([])
    writer.writerow(
        ["Group type", "Group", "Employees", "Attrition cases", "Attrition rate"]
    )
    for group_type, groups in (
        ("Department", departments),
        ("Age group", age_groups),
        ("Job role", job_roles),
        ("Monthly income quartile", salary_groups),
    ):
        for item in groups:
            writer.writerow(
                [
                    group_type,
                    item["label"],
                    item["count"],
                    item["leavers"],
                    f"{item['attrition_rate']:.6f}",
                ]
            )
    return output.getvalue()


def _number(value) -> str:
    return "" if value is None else f"{value:.2f}"


def _pdf_literal(value: str) -> str:
    encoded = value.encode("cp1252", errors="replace")
    escaped = []
    for byte in encoded:
        if byte in (40, 41, 92):
            escaped.append("\\" + chr(byte))
        elif byte < 32 or byte > 126:
            escaped.append(f"\\{byte:03o}")
        else:
            escaped.append(chr(byte))
    return "".join(escaped)


def build_pdf_report(
    summary: dict,
    metrics: dict,
    risk_counts: dict[str, int],
    departments: list[dict],
) -> bytes:
    lines = [
        "PEOPLEPULSE - AGGREGATE WORKFORCE REPORT",
        "",
        f"Employees analyzed: {summary['total']}",
        f"Attrition cases: {summary['leavers']} ({summary['attrition_rate']:.1%})",
        f"Average age: {_number(summary['average_age'])}",
        f"Average monthly income: {_number(summary['average_income'])}",
        f"Median monthly income: {_number(summary['median_income'])}",
        "",
        "MODEL PERFORMANCE (HELD-OUT TEST SET)",
        f"Accuracy: {metrics['accuracy']:.3f}    Precision: {metrics['precision']:.3f}",
        f"Recall: {metrics['recall']:.3f}    F1: {metrics['f1']:.3f}",
        f"ROC AUC: {metrics['roc_auc']:.3f}",
        "",
        "MODEL-ESTIMATED RISK BANDS",
        f"High: {risk_counts['High']}    Medium: {risk_counts['Medium']}    Low: {risk_counts['Low']}",
        "",
        "DEPARTMENT SUMMARY",
    ]
    for item in departments[:8]:
        lines.append(
            f"{item['label']}: {item['attrition_rate']:.1%} attrition "
            f"({item['leavers']}/{item['count']} records)"
        )
    lines.extend(
        [
            "",
            "This aggregate report is descriptive. Model estimates are not findings "
            "about employees and must not be used as the sole basis for employment action.",
        ]
    )
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=82) or [""])

    commands = []
    y = 752
    for index, line in enumerate(wrapped):
        size = 14 if index == 0 else 10
        commands.append(
            f"BT /F1 {size} Tf 48 {y} Td ({_pdf_literal(line)}) Tj ET"
        )
        y -= 17 if index == 0 else 14
    content = ("\n".join(commands) + "\n").encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n"
        + content
        + b"endstream",
    ]

    document = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{object_number} 0 obj\n".encode("ascii"))
        document.extend(body)
        document.extend(b"\nendobj\n")

    xref_offset = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    document.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        document.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    document.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(document)
