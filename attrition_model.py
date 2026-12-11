"""Pure-Python data preparation, logistic regression, evaluation, and charts."""

from __future__ import annotations

import csv
import html
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "employee_data.csv"
CHART_DIR = BASE_DIR / "generated"
TARGET = "Attrition"
MONTHLY_INCOME_MIN = 50000
MONTHLY_INCOME_MAX = 200000

NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome",
    "DistanceFromHome",
    "YearsAtCompany",
    "JobSatisfaction",
    "WorkLifeBalance",
    "NumCompaniesWorked",
    "StockOptionLevel",
]
CATEGORICAL_FEATURES = [
    "Department",
    "JobRole",
    "OverTime",
    "BusinessTravel",
    "MaritalStatus",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
NUMERIC_BOUNDS = {
    "Age": (1, 80),
    "MonthlyIncome": (MONTHLY_INCOME_MIN, MONTHLY_INCOME_MAX),
    "DistanceFromHome": (1, 300),
    "YearsAtCompany": (0, 60),
    "JobSatisfaction": (1, 4),
    "WorkLifeBalance": (1, 4),
    "NumCompaniesWorked": (0, 20),
    "StockOptionLevel": (0, 3),
}

CATEGORY_OPTIONS = {
    "Department": ["Research & Development", "Sales", "Human Resources"],
    "JobRole": [
        "Research Scientist",
        "Laboratory Technician",
        "Sales Executive",
        "Sales Representative",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Human Resources",
        "Research Director",
    ],
    "OverTime": ["Yes", "No"],
    "BusinessTravel": ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
    "MaritalStatus": ["Single", "Married", "Divorced"],
}


def rescale_monthly_incomes(rows: list[dict]) -> bool:
    """Map out-of-range observed incomes linearly into the supported interval."""
    incomes = [
        float(row["MonthlyIncome"])
        for row in rows
        if row.get("MonthlyIncome") is not None
    ]
    if not incomes:
        return False
    source_min = min(incomes)
    source_max = max(incomes)
    if (
        source_min >= MONTHLY_INCOME_MIN
        and source_max <= MONTHLY_INCOME_MAX
    ):
        return False
    if source_min == source_max:
        midpoint = (MONTHLY_INCOME_MIN + MONTHLY_INCOME_MAX) // 2
        for row in rows:
            if row.get("MonthlyIncome") is not None:
                row["MonthlyIncome"] = midpoint
        return True

    source_range = source_max - source_min
    target_range = MONTHLY_INCOME_MAX - MONTHLY_INCOME_MIN
    for row in rows:
        income = row.get("MonthlyIncome")
        if income is not None:
            row["MonthlyIncome"] = round(
                MONTHLY_INCOME_MIN
                + (float(income) - source_min) / source_range * target_range
            )
    return True


def _weighted_choice(rng: random.Random, values: list[str], weights: list[float]) -> str:
    return rng.choices(values, weights=weights, k=1)[0]


def make_demo_data(rows: int = 900, random_state: int = 42) -> list[dict]:
    """Create reproducible synthetic records using only the Python standard library."""
    rng = random.Random(random_state)
    departments = [
        _weighted_choice(
            rng, CATEGORY_OPTIONS["Department"], [0.65, 0.30, 0.05]
        )
        for _ in range(rows)
    ]
    department_roles = {
        "Research & Development": [
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Research Director",
        ],
        "Sales": ["Sales Executive", "Sales Representative", "Manager"],
        "Human Resources": ["Human Resources", "Manager"],
    }

    frame = []
    for row_index, department in enumerate(departments, start=1):
        age = rng.randint(20, 60)
        years_at_company = min(int(rng.gammavariate(2.2, 3.0)), age - 18)
        monthly_income = max(1800, int(rng.lognormvariate(8.65, 0.48)))
        overtime = _weighted_choice(rng, CATEGORY_OPTIONS["OverTime"], [0.30, 0.70])
        travel = _weighted_choice(
            rng, CATEGORY_OPTIONS["BusinessTravel"], [0.72, 0.18, 0.10]
        )
        marital_status = _weighted_choice(
            rng, CATEGORY_OPTIONS["MaritalStatus"], [0.32, 0.48, 0.20]
        )
        distance = rng.randint(1, 29)
        satisfaction = rng.randint(1, 4)
        work_life_balance = rng.randint(1, 4)
        companies = min(_poisson(rng, 2.2) + 1, 9)
        stock_options = rng.randint(0, 3)
        log_odds = (
            -2.05
            + 1.05 * (overtime == "Yes")
            + 0.68 * (travel == "Travel_Frequently")
            + 0.58 * (marital_status == "Single")
            + 0.38 * (distance >= 20)
            + 0.42 * (satisfaction <= 2)
            + 0.32 * (work_life_balance <= 2)
            + 0.28 * (companies >= 4)
            + 0.35 * (years_at_company <= 2)
            - 0.42 * (stock_options >= 2)
            - 0.000035 * (monthly_income - 6000)
        )
        probability = 1.0 / (1.0 + math.exp(-log_odds))
        frame.append(
            {
                "RecordID": str(row_index),
                "EmployeeID": f"DEMO-{row_index:04d}",
                "EmployeeName": f"Demo Employee {row_index:04d}",
                "Age": age,
                "MonthlyIncome": monthly_income,
                "DistanceFromHome": distance,
                "YearsAtCompany": years_at_company,
                "JobSatisfaction": satisfaction,
                "WorkLifeBalance": work_life_balance,
                "NumCompaniesWorked": companies,
                "StockOptionLevel": stock_options,
                "Department": department,
                "JobRole": rng.choice(department_roles[department]),
                "OverTime": overtime,
                "BusinessTravel": travel,
                "MaritalStatus": marital_status,
                TARGET: int(rng.random() < probability),
            }
        )
    rescale_monthly_incomes(frame)
    return frame


def _poisson(rng: random.Random, mean: float) -> int:
    limit = math.exp(-mean)
    product = 1.0
    count = 0
    while product > limit:
        count += 1
        product *= rng.random()
    return count - 1


def load_data() -> tuple[list[dict], bool]:
    """Read the supplied CSV, or create clearly identified synthetic demo records."""
    if DATA_PATH.exists():
        with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            columns = reader.fieldnames or []
            missing = [column for column in FEATURES + [TARGET] if column not in columns]
            if missing:
                raise ValueError(
                    "The employee CSV is missing required columns: "
                    + ", ".join(missing)
                )
            frame = []
            id_column = next(
                (
                    column
                    for column in ("EmployeeID", "EmployeeNumber", "EmployeeId", "ID")
                    if column in columns
                ),
                None,
            )
            name_column = next(
                (
                    column
                    for column in ("EmployeeName", "Name")
                    if column in columns
                ),
                None,
            )
            for row_number, raw in enumerate(reader, start=2):
                target = _parse_target(raw.get(TARGET), row_number)
                if target is None:
                    continue
                record_index = len(frame) + 1
                employee_id = (
                    (raw.get(id_column) or "").strip()
                    if id_column
                    else f"EMP-{record_index:04d}"
                )
                record = {
                    "RecordID": str(record_index),
                    "EmployeeID": employee_id or f"EMP-{record_index:04d}",
                    "EmployeeName": (
                        (raw.get(name_column) or "").strip() or None
                        if name_column
                        else None
                    ),
                    TARGET: target,
                }
                for column in NUMERIC_FEATURES:
                    raw_value = (raw.get(column) or "").strip()
                    if not raw_value:
                        record[column] = None
                        continue
                    try:
                        number = float(raw_value)
                    except ValueError as error:
                        raise ValueError(
                            f"Row {row_number}: {column} must be a number."
                        ) from error
                    if not math.isfinite(number):
                        raise ValueError(
                            f"Row {row_number}: {column} must be a finite number."
                        )
                    record[column] = number
                for column in CATEGORICAL_FEATURES:
                    value = (raw.get(column) or "").strip()
                    record[column] = value or None
                frame.append(record)
        is_demo = False
    else:
        frame = make_demo_data()
        is_demo = True

    rescale_monthly_incomes(frame)
    if not frame:
        raise ValueError("The dataset must contain employee rows with valid attrition labels.")
    if len({row[TARGET] for row in frame}) != 2:
        raise ValueError("The dataset must contain both attrition classes (Yes and No).")
    return frame, is_demo


def _parse_target(value: str | None, row_number: int) -> int | None:
    normalized = (value or "").strip().casefold()
    if not normalized:
        return None
    labels = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    if normalized not in labels:
        raise ValueError(
            f"Row {row_number}: Attrition must be Yes/No or 1/0. "
            f"Invalid value: {value!r}."
        )
    return labels[normalized]


def _mode(values: list[str | None]) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return ""
    counts = Counter(present)
    return min(counts, key=lambda value: (-counts[value], value))


class LogisticRegressionModel:
    """Small batch-gradient logistic regression model for this app's fixed schema."""

    def __init__(self, iterations: int = 350, learning_rate: float = 0.15) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.numeric_medians: dict[str, float] = {}
        self.numeric_means: dict[str, float] = {}
        self.numeric_scales: dict[str, float] = {}
        self.category_modes: dict[str, str] = {}
        self.category_values: dict[str, list[str]] = {}
        self.weights: list[float] = []
        self.baseline_features: list[float] = []

    def fit(self, rows: list[dict], labels: list[int]) -> "LogisticRegressionModel":
        if not rows or len(rows) != len(labels):
            raise ValueError("Training data must contain matching rows and labels.")

        for column in NUMERIC_FEATURES:
            values = [float(row[column]) for row in rows if row[column] is not None]
            self.numeric_medians[column] = median(values) if values else 0.0
            filled = [float(row[column]) if row[column] is not None else self.numeric_medians[column] for row in rows]
            mean = sum(filled) / len(filled)
            variance = sum((value - mean) ** 2 for value in filled) / len(filled)
            self.numeric_means[column] = mean
            self.numeric_scales[column] = math.sqrt(variance) or 1.0

        for column in CATEGORICAL_FEATURES:
            self.category_modes[column] = _mode([row[column] for row in rows])
            self.category_values[column] = sorted(
                {str(row[column]) for row in rows if row[column] is not None}
            )

        encoded = [self._encode(row) for row in rows]
        sample_count = len(rows)
        self.baseline_features = [
            sum(features[index] for features in encoded) / sample_count
            for index in range(len(encoded[0]))
        ]
        self.weights = [0.0] * (len(encoded[0]) + 1)
        regularization = 0.01

        for _ in range(self.iterations):
            gradients = [0.0] * len(self.weights)
            for features, label in zip(encoded, labels):
                probability = self._sigmoid(
                    self.weights[0]
                    + sum(weight * value for weight, value in zip(self.weights[1:], features))
                )
                error = probability - label
                gradients[0] += error
                for index, value in enumerate(features, start=1):
                    gradients[index] += error * value
            scale = self.learning_rate / sample_count
            self.weights[0] -= scale * gradients[0]
            for index in range(1, len(self.weights)):
                gradient = gradients[index] / sample_count
                self.weights[index] -= self.learning_rate * (
                    gradient + regularization * self.weights[index]
                )
        return self

    def predict_probability(self, row: dict) -> float:
        return self._sigmoid(self.decision_function(row))

    def decision_function(self, row: dict) -> float:
        if not self.weights:
            raise RuntimeError("The model must be fitted before making predictions.")
        features = self._encode(row)
        return self.weights[0] + sum(
            weight * value for weight, value in zip(self.weights[1:], features)
        )

    def feature_contributions(self, row: dict) -> dict:
        """Return grouped linear Shapley contributions relative to training means."""
        score = self.decision_function(row)
        baseline_score = self.weights[0] + sum(
            weight * value
            for weight, value in zip(self.weights[1:], self.baseline_features)
        )
        encoded = self._encode(row)
        contributions = []
        position = 0
        for column in NUMERIC_FEATURES:
            contribution = self.weights[position + 1] * (
                encoded[position] - self.baseline_features[position]
            )
            contributions.append(
                {
                    "feature": column,
                    "contribution": contribution,
                    "sensitive": column in {"Age", "MaritalStatus"},
                }
            )
            position += 1
        for column in CATEGORICAL_FEATURES:
            end = position + len(self.category_values[column])
            contribution = sum(
                self.weights[index + 1]
                * (encoded[index] - self.baseline_features[index])
                for index in range(position, end)
            )
            contributions.append(
                {
                    "feature": column,
                    "contribution": contribution,
                    "sensitive": column in {"Age", "MaritalStatus"},
                }
            )
            position = end
        contributions.sort(
            key=lambda item: abs(item["contribution"]), reverse=True
        )
        return {
            "baseline_log_odds": baseline_score,
            "baseline_probability": self._sigmoid(baseline_score),
            "log_odds": score,
            "probability": self._sigmoid(score),
            "contributions": contributions,
        }

    def _encode(self, row: dict) -> list[float]:
        values = []
        for column in NUMERIC_FEATURES:
            raw_value = row.get(column)
            number = self.numeric_medians.get(column, 0.0) if raw_value is None else float(raw_value)
            values.append(
                (number - self.numeric_means.get(column, 0.0))
                / self.numeric_scales.get(column, 1.0)
            )
        for column in CATEGORICAL_FEATURES:
            value = row.get(column)
            if value is None:
                value = self.category_modes.get(column, "")
            values.extend(
                1.0 if value == category else 0.0
                for category in self.category_values.get(column, [])
            )
        return values

    @staticmethod
    def _sigmoid(value: float) -> float:
        value = max(-35.0, min(35.0, value))
        return 1.0 / (1.0 + math.exp(-value))


def _stratified_split(
    labels: list[int], test_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    buckets = {label: [] for label in set(labels)}
    for index, label in enumerate(labels):
        buckets[label].append(index)
    train_indices = []
    test_indices = []
    for indices in buckets.values():
        rng.shuffle(indices)
        if len(indices) < 2:
            raise ValueError("At least two employees in each attrition class are required.")
        test_count = max(1, min(len(indices) - 1, round(len(indices) * test_fraction)))
        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def _cross_validation_score(rows: list[dict], labels: list[int]) -> float:
    fold_count = 3
    rng = random.Random(42)
    folds = [[] for _ in range(fold_count)]
    for label in sorted(set(labels)):
        indices = [index for index, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        if len(indices) < fold_count:
            raise ValueError("At least three employees in each class are needed for cross-validation.")
        for position, index in enumerate(indices):
            folds[position % fold_count].append(index)

    scores = []
    for validation_indices in folds:
        validation_set = set(validation_indices)
        train_rows = [row for index, row in enumerate(rows) if index not in validation_set]
        train_labels = [value for index, value in enumerate(labels) if index not in validation_set]
        model = LogisticRegressionModel().fit(train_rows, train_labels)
        predictions = [
            int(model.predict_probability(rows[index]) >= 0.5)
            for index in validation_indices
        ]
        scores.append(_f1(
            [labels[index] for index in validation_indices],
            predictions,
        ))
    return sum(scores) / len(scores)


def _f1(actual: list[int], predicted: list[int]) -> float:
    true_positive = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    false_positive = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    false_negative = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    denominator = 2 * true_positive + false_positive + false_negative
    return 2 * true_positive / denominator if denominator else 0.0


def _metrics(actual: list[int], predicted: list[int]) -> tuple[dict, list[list[int]]]:
    true_positive = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    true_negative = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    false_positive = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    false_negative = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return (
        {
            "accuracy": (true_positive + true_negative) / len(actual),
            "precision": precision,
            "recall": recall,
            "f1": _f1(actual, predicted),
        },
        [[true_negative, false_positive], [false_negative, true_positive]],
    )


def _roc_curve(
    actual: list[int], probabilities: list[float]
) -> tuple[list[dict[str, float]], float]:
    positive_count = sum(actual)
    negative_count = len(actual) - positive_count
    if not positive_count or not negative_count:
        raise ValueError("ROC analysis requires both classes in the test set.")

    points = [{"false_positive_rate": 0.0, "true_positive_rate": 0.0}]
    for threshold in sorted(set(probabilities), reverse=True):
        predicted = [probability >= threshold for probability in probabilities]
        true_positive = sum(
            label == 1 and prediction
            for label, prediction in zip(actual, predicted)
        )
        false_positive = sum(
            label == 0 and prediction
            for label, prediction in zip(actual, predicted)
        )
        points.append(
            {
                "false_positive_rate": false_positive / negative_count,
                "true_positive_rate": true_positive / positive_count,
            }
        )
    area = sum(
        (right["false_positive_rate"] - left["false_positive_rate"])
        * (left["true_positive_rate"] + right["true_positive_rate"])
        / 2
        for left, right in zip(points, points[1:])
    )
    return points, area


def train_and_evaluate() -> dict:
    frame, is_demo = load_data()
    labels = [row[TARGET] for row in frame]
    class_counts = Counter(labels)
    if min(class_counts.values()) < 4:
        raise ValueError("At least four employees are needed in each attrition class.")

    train_indices, test_indices = _stratified_split(labels, 0.25, 42)
    train_rows = [frame[index] for index in train_indices]
    train_labels = [labels[index] for index in train_indices]
    test_rows = [frame[index] for index in test_indices]
    test_labels = [labels[index] for index in test_indices]

    cv_score = _cross_validation_score(train_rows, train_labels)
    model = LogisticRegressionModel().fit(train_rows, train_labels)
    probabilities = [model.predict_probability(row) for row in test_rows]
    predictions = [int(probability >= 0.5) for probability in probabilities]
    metrics, matrix = _metrics(test_labels, predictions)
    roc_points, metrics["roc_auc"] = _roc_curve(test_labels, probabilities)

    importance = []
    rng = random.Random(42)
    baseline_f1 = _f1(test_labels, predictions)
    for feature in FEATURES:
        shuffled_scores = []
        for _ in range(3):
            shuffled_rows = [dict(row) for row in test_rows]
            feature_values = [row[feature] for row in shuffled_rows]
            rng.shuffle(feature_values)
            for row, value in zip(shuffled_rows, feature_values):
                row[feature] = value
            shuffled_predictions = [
                int(model.predict_probability(row) >= 0.5) for row in shuffled_rows
            ]
            shuffled_scores.append(_f1(test_labels, shuffled_predictions))
        importance.append(
            {
                "feature": feature,
                "importance": max(0.0, baseline_f1 - sum(shuffled_scores) / len(shuffled_scores)),
            }
        )
    importance.sort(key=lambda item: item["importance"], reverse=True)
    importance = importance[:8]

    create_charts(frame, importance, roc_points)
    defaults = {}
    for column in NUMERIC_FEATURES:
        values = [float(row[column]) for row in frame if row[column] is not None]
        defaults[column] = int(round(median(values)))
    for column in CATEGORICAL_FEATURES:
        defaults[column] = _mode([row[column] for row in frame])

    return {
        "frame": frame,
        "model": model,
        "best_model": "Logistic Regression",
        "candidate_scores": {"Logistic Regression": cv_score},
        "metrics": metrics,
        "confusion_matrix": matrix,
        "importance": importance,
        "defaults": defaults,
        "is_demo": is_demo,
        "positive_rate": sum(labels) / len(labels),
        "test_count": len(test_rows),
        "probabilities": probabilities,
        "test_labels": test_labels,
        "test_predictions": predictions,
        "roc_points": roc_points,
    }


def create_charts(
    frame: list[dict],
    importance: list[dict],
    roc_points: list[dict[str, float]],
) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    stay_count = sum(row[TARGET] == 0 for row in frame)
    leave_count = sum(row[TARGET] == 1 for row in frame)
    departments = sorted({str(row["Department"]) for row in frame if row["Department"]})
    department_rates = []
    for department in departments:
        department_rows = [row for row in frame if row["Department"] == department]
        rate = sum(row[TARGET] for row in department_rows) / len(department_rows)
        department_rates.append((department, rate))

    overview = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" role="img">',
        '<rect width="760" height="300" fill="#ffffff"/>',
        '<text x="35" y="28" font-size="16" font-family="sans-serif">Employee outcomes</text>',
    ]
    max_count = max(stay_count, leave_count, 1)
    for index, (label, count, color) in enumerate(
        [("Stayed", stay_count, "#2d8a75"), ("Left", leave_count, "#e8795a")]
    ):
        y = 55 + index * 45
        bar_width = 250 * count / max_count
        overview.extend(
            [
                f'<text x="35" y="{y + 18}" font-size="13" font-family="sans-serif">{label}</text>',
                f'<rect x="105" y="{y}" width="{bar_width:.1f}" height="26" rx="4" fill="{color}"/>',
                f'<text x="{115 + bar_width:.1f}" y="{y + 18}" font-size="12" font-family="sans-serif">{count}</text>',
            ]
        )
    overview.append(
        '<text x="405" y="28" font-size="16" font-family="sans-serif">Attrition rate by department (%)</text>'
    )
    for index, (department, rate) in enumerate(department_rates):
        y = 55 + index * 48
        width = 230 * rate
        overview.extend(
            [
                f'<text x="405" y="{y + 18}" font-size="12" font-family="sans-serif">{html.escape(department)}</text>',
                f'<rect x="555" y="{y}" width="{width:.1f}" height="26" rx="4" fill="#6875d9"/>',
                f'<text x="{565 + width:.1f}" y="{y + 18}" font-size="12" font-family="sans-serif">{rate * 100:.1f}%</text>',
            ]
        )
    overview.append("</svg>")
    (CHART_DIR / "overview.svg").write_text("\n".join(overview), encoding="utf-8")

    sorted_importance = list(reversed(importance))
    height = max(100, 44 * len(sorted_importance) + 55)
    importance_svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img">',
        f'<rect width="760" height="{height}" fill="#ffffff"/>',
    ]
    maximum = max((item["importance"] for item in sorted_importance), default=0.0) or 1.0
    for index, item in enumerate(sorted_importance):
        y = 32 + index * 44
        value = item["importance"]
        width = 420 * value / maximum
        importance_svg.extend(
            [
                f'<text x="12" y="{y + 18}" font-size="12" font-family="sans-serif">{html.escape(item["feature"])}</text>',
                f'<rect x="230" y="{y}" width="{width:.1f}" height="26" rx="4" fill="#6875d9"/>',
                f'<text x="{240 + width:.1f}" y="{y + 18}" font-size="11" font-family="sans-serif">{value:.3f}</text>',
            ]
        )
    importance_svg.append("</svg>")
    (CHART_DIR / "importance.svg").write_text(
        "\n".join(importance_svg), encoding="utf-8"
    )

    plot_x = 74
    plot_y = 20
    plot_width = 620
    plot_height = 230
    curve = " ".join(
        (
            "M" if index == 0 else "L"
        )
        + f" {plot_x + point['false_positive_rate'] * plot_width:.1f}"
        + f" {plot_y + (1 - point['true_positive_rate']) * plot_height:.1f}"
        for index, point in enumerate(roc_points)
    )
    roc_svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" role="img">',
        '<rect width="760" height="300" fill="#ffffff"/>',
        f'<path d="M {plot_x} {plot_y} V {plot_y + plot_height} H {plot_x + plot_width}" fill="none" stroke="#b8bac8" stroke-width="1"/>',
        f'<path d="M {plot_x} {plot_y + plot_height} L {plot_x + plot_width} {plot_y}" fill="none" stroke="#d7d8e1" stroke-dasharray="5 5"/>',
        f'<path d="{curve}" fill="none" stroke="#6864cf" stroke-width="3"/>',
        f'<text x="{plot_x + plot_width / 2:.1f}" y="286" text-anchor="middle" font-size="12" font-family="sans-serif">False positive rate</text>',
        f'<text x="18" y="{plot_y + plot_height / 2:.1f}" transform="rotate(-90 18 {plot_y + plot_height / 2:.1f})" text-anchor="middle" font-size="12" font-family="sans-serif">True positive rate</text>',
        "</svg>",
    ]
    (CHART_DIR / "roc.svg").write_text("\n".join(roc_svg), encoding="utf-8")


def form_fields(defaults: dict) -> list[dict]:
    labels = {
        "Age": "Age",
        "MonthlyIncome": "Monthly income",
        "DistanceFromHome": "Distance from home (km)",
        "YearsAtCompany": "Years at company",
        "JobSatisfaction": "Job satisfaction (1-4)",
        "WorkLifeBalance": "Work-life balance (1-4)",
        "NumCompaniesWorked": "Previous companies",
        "StockOptionLevel": "Stock option level (0-3)",
        "Department": "Department",
        "JobRole": "Job role",
        "OverTime": "Works overtime",
        "BusinessTravel": "Business travel",
        "MaritalStatus": "Marital status",
    }
    fields = []
    for name in FEATURES:
        field = {"name": name, "label": labels[name], "value": defaults[name]}
        if name in CATEGORY_OPTIONS:
            field["options"] = CATEGORY_OPTIONS[name]
        else:
            field["min"], field["max"] = NUMERIC_BOUNDS[name]
        fields.append(field)
    return fields


def parse_employee_input(form, defaults: dict) -> dict:
    values = {}
    for name in FEATURES:
        raw_value = form.get(name, "").strip()
        if not raw_value:
            raise ValueError(f"Please provide a value for {name}.")
        if name in CATEGORY_OPTIONS:
            if raw_value not in CATEGORY_OPTIONS[name]:
                raise ValueError(f"Choose a valid option for {name}.")
            values[name] = raw_value
        else:
            try:
                value = float(raw_value)
            except ValueError as error:
                raise ValueError(f"{name} must be a number.") from error
            minimum, maximum = NUMERIC_BOUNDS[name]
            if not math.isfinite(value) or not value.is_integer() or not minimum <= value <= maximum:
                raise ValueError(
                    f"{name} must be a whole number between "
                    f"{minimum} and {maximum}."
                )
            values[name] = int(value)
    return values


def predict_employee(model: LogisticRegressionModel, employee: dict) -> dict:
    probability = model.predict_probability(employee)
    prediction = int(probability >= 0.5)
    return {
        "prediction": "Higher attrition risk" if prediction else "Lower attrition risk",
        "probability": probability,
    }
