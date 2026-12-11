import hmac
import io
import math
import os
import secrets
import sys
import threading
from datetime import timedelta
from functools import wraps
from getpass import getpass
from urllib.parse import urlsplit

from flask import (
    Flask,
    abort,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)

from attrition_model import (
    CHART_DIR,
    form_fields,
    parse_employee_input,
    predict_employee,
    train_and_evaluate,
)
from employee_store import (
    ACTIVE_STATUS,
    WORKING_STATUSES,
    create_employee_record,
    load_employee_roster,
    save_employee_roster,
    update_employee_status,
)
from workforce_pages import (
    DEFAULT_HIGH_RISK_THRESHOLD,
    LOW_RISK_CEILING,
    analytics_summary,
    answer_local_question,
    build_employee_records,
    retention_recommendations,
)
from workforce_reports import build_csv_report, build_pdf_report

AUTH_USERNAME = os.environ.get("PEOPLEPULSE_USERNAME", "")
AUTH_PASSWORD = os.environ.get("PEOPLEPULSE_PASSWORD", "")
SECRET_KEY = os.environ.get("PEOPLEPULSE_SECRET_KEY", "")

if not AUTH_USERNAME or not AUTH_PASSWORD or not SECRET_KEY:
    if __name__ == "__main__" and sys.stdin.isatty():
        print("Configure a local PeoplePulse login for this run.", file=sys.stderr)
        AUTH_USERNAME = AUTH_USERNAME or input("Login username: ").strip()
        AUTH_PASSWORD = AUTH_PASSWORD or getpass("Login password (12+ characters): ")
        if not SECRET_KEY:
            SECRET_KEY = secrets.token_urlsafe(48)
            print(
                "A temporary session key was generated; sessions will expire when the app stops.",
                file=sys.stderr,
            )
    else:
        raise RuntimeError(
            "Authentication is not configured. Set PEOPLEPULSE_USERNAME, "
            "PEOPLEPULSE_PASSWORD, and PEOPLEPULSE_SECRET_KEY, or run "
            "'python app.py' in an interactive terminal for local setup."
        )

if not AUTH_USERNAME:
    raise RuntimeError("PEOPLEPULSE_USERNAME cannot be empty.")
if len(AUTH_PASSWORD) < 12:
    raise RuntimeError("PEOPLEPULSE_PASSWORD must be at least 12 characters.")
if len(SECRET_KEY) < 32:
    raise RuntimeError(
        "Set PEOPLEPULSE_SECRET_KEY to a randomly generated value of at least 32 characters."
    )

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("PEOPLEPULSE_COOKIE_SECURE", "").casefold()
    in {"1", "true", "yes"},
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)
dashboard = train_and_evaluate()
employee_roster = load_employee_roster(dashboard["frame"])
employee_roster_lock = threading.RLock()
NAV_ITEMS = [
    {"key": "overview", "label": "Overview", "endpoint": "index", "icon": "◫"},
    {"key": "analytics", "label": "Analytics", "endpoint": "analytics", "icon": "▥"},
    {"key": "employees", "label": "Employee Management", "endpoint": "employees", "icon": "♙"},
    {"key": "predictor", "label": "Risk Predictor", "endpoint": "risk_predictor", "icon": "⌁"},
    {"key": "high_risk", "label": "High-Risk Employees", "endpoint": "high_risk", "icon": "⚑"},
    {"key": "insights", "label": "AI Insights", "endpoint": "ai_insights", "icon": "✦"},
    {"key": "retention", "label": "Retention Center", "endpoint": "retention", "icon": "♡"},
    {"key": "performance", "label": "Model Performance", "endpoint": "model_performance", "icon": "▤"},
    {"key": "reports", "label": "Reports", "endpoint": "reports", "icon": "⇩"},
    {"key": "assistant", "label": "AI Assistant", "endpoint": "assistant", "icon": "◌"},
    {"key": "settings", "label": "Settings", "endpoint": "settings", "icon": "⚙"},
]


def _csrf_token() -> str:
    token = session.get("_csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.context_processor
def provide_csrf_token():
    return {
        "csrf_token": _csrf_token,
        "current_username": AUTH_USERNAME,
        "navigation_items": NAV_ITEMS,
        "page_title": next(
            (
                item["label"]
                for item in NAV_ITEMS
                if item["endpoint"] == request.endpoint
            ),
            "Employee Profile",
        ),
    }


def _valid_csrf_token() -> bool:
    supplied = request.form.get("csrf_token", "")
    expected = session.get("_csrf_token", "")
    return bool(supplied and expected) and hmac.compare_digest(supplied, expected)


def _safe_return_path(candidate: str | None) -> str:
    if not candidate or "\\" in candidate:
        return url_for("index")
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc or not candidate.startswith("/") or candidate.startswith("//"):
        return url_for("index")
    return candidate


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("authenticated") is not True:
            destination = (
                request.full_path.rstrip("?")
                if request.method == "GET"
                else url_for("index")
            )
            return redirect(url_for("login", next=destination))
        return view(*args, **kwargs)

    return wrapped


def _risk_threshold() -> float:
    return float(session.get("high_risk_threshold", DEFAULT_HIGH_RISK_THRESHOLD))


def _employee_records(include_inactive: bool = False) -> list[dict]:
    with employee_roster_lock:
        roster = [dict(record) for record in employee_roster]
    if not include_inactive:
        roster = [
            record
            for record in roster
            if record["WorkingStatus"] == ACTIVE_STATUS
        ]
    return build_employee_records(
        roster,
        dashboard["model"],
        _risk_threshold(),
    )


def _form_fields(submitted=None) -> list[dict]:
    fields = form_fields(dashboard["defaults"])
    if submitted is not None:
        for field in fields:
            value = submitted.get(field["name"])
            if value is not None:
                field["value"] = value
    return fields


def _parse_page(value: str | None) -> int:
    try:
        page = int(value or "1")
    except ValueError as error:
        raise ValueError("Page must be a positive whole number.") from error
    if page < 1:
        raise ValueError("Page must be a positive whole number.")
    return page


@app.route("/login", methods=["GET", "POST"])
def login():
    destination = _safe_return_path(
        request.args.get("next") or request.form.get("next")
    )
    if session.get("authenticated") is True:
        return redirect(destination)

    error = None
    if request.method == "POST":
        if not _valid_csrf_token():
            abort(400, description="The login form expired. Please try again.")
        username_matches = hmac.compare_digest(
            request.form.get("username", "").encode("utf-8"),
            AUTH_USERNAME.encode("utf-8"),
        )
        password_matches = hmac.compare_digest(
            request.form.get("password", "").encode("utf-8"),
            AUTH_PASSWORD.encode("utf-8"),
        )
        if username_matches and password_matches:
            session.clear()
            session.permanent = True
            session["authenticated"] = True
            _csrf_token()
            return redirect(destination)
        error = "The username or password is incorrect."

    return render_template(
        "login.html",
        error=error,
        next_url=destination,
    )


@app.post("/logout")
@login_required
def logout():
    if not _valid_csrf_token():
        abort(400, description="The logout form expired. Please try again.")
    session.clear()
    return redirect(url_for("login"))


@app.get("/charts/<path:filename>")
@login_required
def charts(filename: str):
    if filename not in {"overview.svg", "importance.svg", "roc.svg"}:
        abort(404)
    return send_from_directory(
        str(CHART_DIR),
        filename,
        mimetype="image/svg+xml",
    )


@app.get("/")
@login_required
def index():
    records = _employee_records()
    risk_counts = {
        tier: sum(record["risk_tier"] == tier for record in records)
        for tier in ("High", "Medium", "Low")
    }
    return render_template(
        "index.html",
        active_page="overview",
        summary=analytics_summary(dashboard["frame"]),
        dashboard=dashboard,
        risk_counts=risk_counts,
    )


@app.get("/analytics")
@login_required
def analytics():
    return render_template(
        "analytics.html",
        active_page="analytics",
        summary=analytics_summary(dashboard["frame"]),
        is_demo=dashboard["is_demo"],
    )


@app.get("/employees")
@login_required
def employees():
    records = _employee_records(include_inactive=True)
    query = request.args.get("q", "").strip()[:100]
    department = request.args.get("department", "").strip()
    tier = request.args.get("tier", "").strip().title()
    working_status = request.args.get("working_status", "").strip()
    if tier and tier not in {"High", "Medium", "Low"}:
        abort(400, description="Choose a valid risk tier.")
    if working_status and working_status not in WORKING_STATUSES:
        abort(400, description="Choose a valid working status.")

    filtered = records
    if query:
        folded_query = query.casefold()
        filtered = [
            record
            for record in filtered
            if any(
                folded_query in str(record.get(field) or "").casefold()
                for field in (
                    "EmployeeID",
                    "EmployeeName",
                    "Department",
                    "JobRole",
                )
            )
        ]
    if department:
        filtered = [
            record
            for record in filtered
            if str(record["Department"] or "Unknown") == department
        ]
    if tier:
        filtered = [record for record in filtered if record["risk_tier"] == tier]
    if working_status:
        filtered = [
            record
            for record in filtered
            if record["WorkingStatus"] == working_status
        ]

    try:
        page = _parse_page(request.args.get("page"))
    except ValueError as error:
        abort(400, description=str(error))
    page_size = 25
    page_count = max(1, math.ceil(len(filtered) / page_size))
    if page > page_count:
        abort(404)
    start = (page - 1) * page_size
    return render_template(
        "employees.html",
        active_page="employees",
        records=filtered[start : start + page_size],
        query=query,
        selected_department=department,
        selected_tier=tier,
        selected_working_status=working_status,
        departments=sorted(
            {str(record["Department"] or "Unknown") for record in records}
        ),
        page=page,
        page_count=page_count,
        result_count=len(filtered),
        status={
            "added": "Employee added to the active directory.",
            "updated": "Employee working status updated.",
        }.get(request.args.get("status", "")),
    )


@app.route("/employees/add", methods=["GET", "POST"])
@login_required
def add_employee():
    error = None
    submitted = request.form if request.method == "POST" else None
    if submitted is not None:
        if not _valid_csrf_token():
            abort(400, description="The employee form expired. Please try again.")
        employee_id = request.form.get("EmployeeID", "").strip()
        employee_name = request.form.get("EmployeeName", "").strip()
        try:
            if not employee_id:
                raise ValueError("Employee ID is required.")
            if len(employee_id) > 80:
                raise ValueError("Employee ID must be 80 characters or fewer.")
            if not employee_name:
                raise ValueError("Employee name is required.")
            if len(employee_name) > 100:
                raise ValueError("Employee name must be 100 characters or fewer.")
            features = parse_employee_input(request.form, dashboard["defaults"])
            with employee_roster_lock:
                record = create_employee_record(
                    employee_roster,
                    employee_id,
                    employee_name,
                    features,
                )
                updated_roster = [*employee_roster, record]
                save_employee_roster(updated_roster)
                employee_roster[:] = updated_roster
        except ValueError as exception:
            error = str(exception)
        else:
            return redirect(url_for("employees", status="added"))

    return render_template(
        "employee_add.html",
        active_page="employees",
        form_fields=_form_fields(submitted),
        employee_id=request.form.get("EmployeeID", ""),
        employee_name=request.form.get("EmployeeName", ""),
        error=error,
    )


@app.post("/employees/<record_id>/status")
@login_required
def set_employee_status(record_id: str):
    if not _valid_csrf_token():
        abort(400, description="The status form expired. Please try again.")
    working_status = request.form.get("working_status", "")
    if working_status not in WORKING_STATUSES:
        abort(400, description="Choose a valid working status.")
    with employee_roster_lock:
        try:
            updated_roster = update_employee_status(
                employee_roster,
                record_id,
                working_status,
            )
        except KeyError:
            abort(404)
        save_employee_roster(updated_roster)
        employee_roster[:] = updated_roster
    return redirect(url_for("employees", status="updated"))


@app.get("/employees/<record_id>")
@login_required
def employee_profile(record_id: str):
    record = next(
        (
            item
            for item in _employee_records(include_inactive=True)
            if item["RecordID"] == record_id
        ),
        None,
    )
    if record is None:
        abort(404)
    explanation = dashboard["model"].feature_contributions(record)
    return render_template(
        "employee_profile.html",
        active_page="employees",
        employee=record,
        explanation=explanation,
    )


@app.get("/risk-predictor")
@app.post("/risk-predictor")
@login_required
def risk_predictor():
    return _render_predictor()


@app.post("/predict")
@login_required
def predict():
    return _render_predictor()


def _render_predictor():
    result = None
    error = None
    submitted = request.form if request.method == "POST" else None
    if submitted is not None:
        if not _valid_csrf_token():
            abort(400, description="The prediction form expired. Please try again.")
        try:
            employee = parse_employee_input(submitted, dashboard["defaults"])
            result = predict_employee(dashboard["model"], employee)
        except ValueError as exception:
            error = str(exception)
    return render_template(
        "risk_predictor.html",
        active_page="predictor",
        form_fields=_form_fields(submitted),
        result=result,
        error=error,
    )


@app.get("/high-risk")
@login_required
def high_risk():
    tier = request.args.get("tier", "").strip().title()
    if tier and tier not in {"High", "Medium", "Low"}:
        abort(400, description="Choose a valid risk tier.")
    all_records = sorted(
        _employee_records(),
        key=lambda record: record["probability"],
        reverse=True,
    )
    risk_counts = {
        band: sum(record["risk_tier"] == band for record in all_records)
        for band in ("High", "Medium", "Low")
    }
    records = all_records
    if tier:
        records = [record for record in records if record["risk_tier"] == tier]
    try:
        page = _parse_page(request.args.get("page"))
    except ValueError as error:
        abort(400, description=str(error))
    page_size = 25
    page_count = max(1, math.ceil(len(records) / page_size))
    if page > page_count:
        abort(404)
    start = (page - 1) * page_size
    return render_template(
        "high_risk.html",
        active_page="high_risk",
        all_records=all_records,
        records=records[start : start + page_size],
        risk_counts=risk_counts,
        selected_tier=tier,
        high_threshold=_risk_threshold(),
        low_threshold=LOW_RISK_CEILING,
        page=page,
        page_count=page_count,
    )


@app.get("/ai-insights")
@login_required
def ai_insights():
    records = _employee_records(include_inactive=True)
    records.sort(key=lambda record: record["probability"], reverse=True)
    record_id = request.args.get("employee_id")
    if record_id:
        employee = next(
            (record for record in records if record["RecordID"] == record_id),
            None,
        )
        if employee is None:
            abort(404)
    else:
        employee = records[0]
    visible_employees = records[:100]
    if employee not in visible_employees:
        visible_employees.append(employee)
    return render_template(
        "ai_insights.html",
        active_page="insights",
        employee=employee,
        employees=visible_employees,
        explanation=dashboard["model"].feature_contributions(employee),
        importance=dashboard["importance"],
    )


@app.get("/retention")
@login_required
def retention():
    return render_template(
        "retention.html",
        active_page="retention",
        recommendations=retention_recommendations(dashboard["importance"]),
    )


@app.get("/model-performance")
@login_required
def model_performance():
    return render_template(
        "model_performance.html",
        active_page="performance",
        dashboard=dashboard,
    )


@app.get("/reports")
@login_required
def reports():
    return render_template(
        "reports.html",
        active_page="reports",
        summary=analytics_summary(dashboard["frame"]),
        dashboard=dashboard,
    )


@app.get("/reports/download.csv")
@login_required
def download_csv_report():
    summary = analytics_summary(dashboard["frame"])
    report = build_csv_report(
        summary,
        dashboard["metrics"],
        summary["departments"],
        summary["age_groups"],
        summary["job_roles"],
        summary["salary_groups"],
    )
    response = make_response(report)
    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = (
        "attachment; filename=peoplepulse-analytics.csv"
    )
    return response


@app.get("/reports/download.pdf")
@login_required
def download_pdf_report():
    records = _employee_records()
    summary = analytics_summary(dashboard["frame"])
    risk_counts = {
        tier: sum(record["risk_tier"] == tier for record in records)
        for tier in ("High", "Medium", "Low")
    }
    pdf = build_pdf_report(
        summary,
        dashboard["metrics"],
        risk_counts,
        summary["departments"],
    )
    return send_file(
        io.BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="peoplepulse-analytics.pdf",
    )


@app.get("/assistant")
@app.post("/assistant")
@login_required
def assistant():
    answer = None
    error = None
    examples = {
        "department": "Which department has the highest attrition rate?",
        "risk": "How many records are high risk?",
        "signals": "What signals are associated with attrition?",
    }
    query = examples.get(request.args.get("example", ""), "")
    if request.method == "POST":
        if not _valid_csrf_token():
            abort(400, description="The assistant form expired. Please try again.")
        query = request.form.get("question", "").strip()
        if len(query) > 500:
            error = "Keep your question under 500 characters."
        else:
            answer = answer_local_question(
                query,
                _employee_records(include_inactive=True),
                dashboard["importance"],
            )
    return render_template(
        "assistant.html",
        active_page="assistant",
        question=query,
        answer=answer,
        error=error,
    )


@app.get("/settings")
@app.post("/settings")
@login_required
def settings():
    error = None
    saved = False
    threshold = _risk_threshold()
    if request.method == "POST":
        if not _valid_csrf_token():
            abort(400, description="The settings form expired. Please try again.")
        raw_threshold = request.form.get("high_risk_threshold", "")
        try:
            new_threshold_percent = float(raw_threshold)
        except ValueError:
            error = "Enter a valid risk threshold."
        else:
            if (
                not math.isfinite(new_threshold_percent)
                or not LOW_RISK_CEILING * 100
                < new_threshold_percent
                <= 95
            ):
                error = "High-risk threshold must be above 35% and no more than 95%."
            else:
                new_threshold = new_threshold_percent / 100
                session["high_risk_threshold"] = new_threshold
                threshold = new_threshold
                saved = True
    return render_template(
        "settings.html",
        active_page="settings",
        username=AUTH_USERNAME,
        high_risk_threshold=threshold,
        error=error,
        saved=saved,
    )


@app.get("/profile")
@login_required
def profile():
    return redirect(url_for("settings"))


if __name__ == "__main__":
    app.run(
        debug=os.environ.get("FLASK_DEBUG", "").casefold() == "true",
        use_reloader=False,
    )
