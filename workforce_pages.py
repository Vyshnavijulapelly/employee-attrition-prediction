"""Local, transparent workforce summaries used by the dashboard pages."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from attrition_model import TARGET

LOW_RISK_CEILING = 0.35
DEFAULT_HIGH_RISK_THRESHOLD = 0.65


def build_employee_records(
    frame: list[dict], model, high_risk_threshold: float
) -> list[dict]:
    records = []
    for row in frame:
        record = dict(row)
        probability = model.predict_probability(row)
        record["probability"] = probability
        record["risk_tier"] = risk_tier(probability, high_risk_threshold)
        record["display_name"] = row.get("EmployeeName") or f"Employee {row['EmployeeID']}"
        records.append(record)
    return records


def risk_tier(probability: float, high_risk_threshold: float) -> str:
    if probability >= high_risk_threshold:
        return "High"
    if probability >= LOW_RISK_CEILING:
        return "Medium"
    return "Low"


def _attrition_summary(rows: list[dict], label: str) -> dict:
    leavers = sum(row[TARGET] == 1 for row in rows)
    incomes = [float(row["MonthlyIncome"]) for row in rows if row["MonthlyIncome"] is not None]
    ages = [float(row["Age"]) for row in rows if row["Age"] is not None]
    return {
        "label": label,
        "count": len(rows),
        "leavers": leavers,
        "attrition_rate": leavers / len(rows) if rows else 0.0,
        "average_income": sum(incomes) / len(incomes) if incomes else None,
        "average_age": sum(ages) / len(ages) if ages else None,
    }


def _summarize_by(rows: list[dict], key_function) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[key_function(row)].append(row)
    summaries = [
        _attrition_summary(group, label)
        for label, group in groups.items()
    ]
    return sorted(
        summaries,
        key=lambda item: (-item["attrition_rate"], item["label"].casefold()),
    )


def _age_group(age) -> str:
    if age is None:
        return "Unknown"
    if age < 25:
        return "Under 25"
    if age < 35:
        return "25–34"
    if age < 45:
        return "35–44"
    if age < 55:
        return "45–54"
    return "55+"


def _quartile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    interpolation = position - lower
    return values[lower] * (1 - interpolation) + values[upper] * interpolation


def _income_group(income, thresholds: tuple[float, float, float]) -> str:
    if income is None:
        return "Unknown"
    if income <= thresholds[0]:
        return "Q1 · lowest"
    if income <= thresholds[1]:
        return "Q2"
    if income <= thresholds[2]:
        return "Q3"
    return "Q4 · highest"


def analytics_summary(frame: list[dict]) -> dict:
    total = len(frame)
    leavers = sum(row[TARGET] == 1 for row in frame)
    incomes = sorted(
        float(row["MonthlyIncome"])
        for row in frame
        if row["MonthlyIncome"] is not None
    )
    income_thresholds = (
        tuple(_quartile(incomes, fraction) for fraction in (0.25, 0.5, 0.75))
        if incomes
        else (0.0, 0.0, 0.0)
    )
    return {
        "total": total,
        "leavers": leavers,
        "retained": total - leavers,
        "attrition_rate": leavers / total if total else 0.0,
        "average_age": (
            sum(float(row["Age"]) for row in frame if row["Age"] is not None)
            / sum(row["Age"] is not None for row in frame)
            if any(row["Age"] is not None for row in frame)
            else None
        ),
        "average_income": sum(incomes) / len(incomes) if incomes else None,
        "median_income": median(incomes) if incomes else None,
        "departments": _summarize_by(
            frame, lambda row: str(row["Department"] or "Unknown")
        ),
        "age_groups": _summarize_by(frame, lambda row: _age_group(row["Age"])),
        "job_roles": _summarize_by(
            frame, lambda row: str(row["JobRole"] or "Unknown")
        ),
        "salary_groups": _summarize_by(
            frame,
            lambda row: _income_group(row["MonthlyIncome"], income_thresholds),
        ),
        "trend_available": False,
    }


RETENTION_ACTIONS = {
    "OverTime": (
        "Review team workload, overtime frequency, staffing coverage, and recovery time.",
        "Use voluntary team-level check-ins; do not single out individuals.",
    ),
    "JobSatisfaction": (
        "Offer confidential listening sessions and review role clarity and growth pathways.",
        "Treat survey results as group signals, not diagnoses of employees.",
    ),
    "WorkLifeBalance": (
        "Review scheduling flexibility, workload peaks, and access to leave.",
        "Prioritize team-wide improvements rather than personal risk labels.",
    ),
    "MonthlyIncome": (
        "Review compensation ranges for internal equity and market alignment.",
        "Use formal compensation processes and qualified human review.",
    ),
    "BusinessTravel": (
        "Review travel frequency and consider remote alternatives where practical.",
        "Ask teams about travel burden before changing assignments.",
    ),
    "YearsAtCompany": (
        "Review onboarding, mentorship, and development opportunities across tenure groups.",
        "Offer support broadly; tenure alone is not evidence an employee will leave.",
    ),
    "DistanceFromHome": (
        "Consider flexible work options or commuting support where operationally suitable.",
        "Avoid inferring personal circumstances from commute distance.",
    ),
    "NumCompaniesWorked": (
        "Review career progression and onboarding support for different experience levels.",
        "Do not treat prior employment history as a negative individual signal.",
    ),
    "StockOptionLevel": (
        "Review whether employees understand the total rewards package and eligibility rules.",
        "Assess benefits through equitable, organization-wide policies.",
    ),
    "Department": (
        "Review workload, management support, and resourcing at a department level.",
        "Investigate context before attributing differences to employees.",
    ),
    "JobRole": (
        "Compare role expectations, development paths, and workload across job families.",
        "Use role-level findings to improve work design, not screen individuals.",
    ),
}


def retention_recommendations(importance: list[dict], limit: int = 6) -> list[dict]:
    recommendations = []
    for item in importance:
        action = RETENTION_ACTIONS.get(item["feature"])
        if action is None:
            continue
        recommendations.append(
            {
                "feature": item["feature"],
                "importance": item["importance"],
                "action": action[0],
                "guardrail": action[1],
            }
        )
        if len(recommendations) == limit:
            break
    return recommendations


def answer_local_question(
    query: str, rows: list[dict], importance: list[dict]
) -> str:
    question = query.casefold()
    if not question.strip():
        return "Ask about the overall attrition rate, department patterns, risk tiers, or model signals."

    historical_rows = [row for row in rows if not row.get("IsManaged")]
    summary = analytics_summary(historical_rows)
    if "department" in question:
        departments = summary["departments"]
        if not departments:
            return "There is no department data to summarize."
        if any(word in question for word in ("highest", "top", "most")):
            top = departments[0]
            return (
                f"{top['label']} has the highest observed attrition rate "
                f"({top['attrition_rate']:.1%}, {top['leavers']} of {top['count']} records). "
                "This is an association in the supplied data, not a cause."
            )
        return "; ".join(
            f"{item['label']}: {item['attrition_rate']:.1%} ({item['count']} records)"
            for item in departments
        )

    if any(word in question for word in ("why", "reason", "signal", "factor", "leave")):
        signals = [
            item["feature"]
            for item in importance
            if item["feature"] not in {"Age", "MaritalStatus"}
        ][:3]
        if not signals:
            return "The current model has no non-sensitive global signals to summarize."
        return (
            "The strongest model-associated signals are "
            + ", ".join(signals)
            + ". These are associations, not causes; use them to review workplace "
            "conditions at a group level."
        )

    if "risk" in question or "high-risk" in question or "high risk" in question:
        tiers = {
            tier: sum(
                row.get("risk_tier") == tier
                and row.get("WorkingStatus", "Active") == "Active"
                for row in rows
            )
            for tier in ("High", "Medium", "Low")
        }
        return (
            f"Current risk bands: {tiers['High']} high, {tiers['Medium']} medium, "
            f"and {tiers['Low']} low. Risk bands are model estimates, not findings "
            "about any employee."
        )

    if any(word in question for word in ("income", "salary", "pay")):
        if summary["average_income"] is None:
            return "Monthly income data is unavailable."
        return (
            f"Average monthly income in this dataset is "
            f"{summary['average_income']:,.0f}; the median is "
            f"{summary['median_income']:,.0f}. These are descriptive statistics."
        )

    if any(word in question for word in ("overall", "rate", "how many", "total")):
        return (
            f"The dataset contains {summary['total']} records, with "
            f"{summary['leavers']} labeled as attrition "
            f"({summary['attrition_rate']:.1%})."
        )

    return (
        "I can answer questions about overall attrition, departments, risk bands, "
        "monthly income, or model-associated signals. Responses use local data "
        "only and do not establish causation."
    )
