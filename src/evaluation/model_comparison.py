"""Phase 10 final model comparison, visualization, and reporting utilities.

Evaluates the four frozen PhishGuard models (Decision Tree baseline, Tuned
Decision Tree, ANN baseline, Tuned ANN) on the held-out test partition using
identical features and verified zero domain overlap with training.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from pydantic import BaseModel, Field

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.metrics import compute_classification_metrics  # noqa: E402

PREDECLARED_SELECTION_RULE: str = (
    "Rank models by highest Macro F1-score (primary), then highest phishing-class recall "
    "(secondary, to minimize missed phishing URLs), then lowest prediction latency (tertiary)."
)


class ModelEvaluationResult(BaseModel):
    """Test-set evaluation metrics for a single frozen model."""

    model_key: str
    model_name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    phishing_precision: float
    phishing_recall: float
    phishing_f1: float
    legitimate_precision: float
    legitimate_recall: float
    confusion_matrix: list[list[int]] = Field(
        description="[[TP_phish, FN_phish], [FP_phish, TN_legit]] for labels (0, 1)"
    )
    false_positives: int = Field(description="Legitimate (1) predicted as Phishing (0)")
    false_negatives: int = Field(description="Phishing (0) predicted as Legitimate (1)")
    prediction_time_seconds: float
    total_samples: int


class FinalComparisonReport(BaseModel):
    """Consolidated Phase 10 evaluation report across all four models."""

    timestamp_utc: str
    train_samples: int
    test_samples: int
    train_domains: int
    test_domains: int
    domain_overlap_count: int
    selection_rule: str
    recommended_model_key: str
    recommended_model_name: str
    models: list[ModelEvaluationResult]


def verify_zero_domain_overlap(
    train_domains: set[str],
    test_domains: set[str],
) -> int:
    """Verify training and testing domains are strictly disjoint."""
    overlap = train_domains.intersection(test_domains)
    if overlap:
        sample = sorted(overlap)[:5]
        raise RuntimeError(
            f"Domain leakage detected! {len(overlap)} overlapping domains between "
            f"train and test partitions (examples: {sample})."
        )
    return 0


def evaluate_model_on_test(
    model_key: str,
    model_name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: Any | None = None,
) -> ModelEvaluationResult:
    """Evaluate a frozen model (with optional saved scaler) on X_test, y_test."""
    t0 = time.perf_counter()
    X_eval = scaler.transform(X_test) if scaler is not None else X_test
    y_pred = model.predict(X_eval)
    pred_time = time.perf_counter() - t0

    metrics = compute_classification_metrics(y_test, y_pred)
    cm = metrics.confusion_matrix
    # labels=(0, 1): 0=phishing (positive), 1=legitimate (negative)
    # cm[0][1] = true phishing predicted legitimate (FN)
    # cm[1][0] = true legitimate predicted phishing (FP)
    false_negatives = int(cm[0][1])
    false_positives = int(cm[1][0])

    phish_cls = metrics.per_class["phishing"]
    legit_cls = metrics.per_class["legitimate"]

    return ModelEvaluationResult(
        model_key=model_key,
        model_name=model_name,
        accuracy=metrics.accuracy,
        precision_macro=metrics.precision_macro,
        recall_macro=metrics.recall_macro,
        f1_macro=metrics.f1_macro,
        f1_weighted=metrics.f1_weighted,
        phishing_precision=phish_cls.precision,
        phishing_recall=phish_cls.recall,
        phishing_f1=phish_cls.f1_score,
        legitimate_precision=legit_cls.precision,
        legitimate_recall=legit_cls.recall,
        confusion_matrix=cm,
        false_positives=false_positives,
        false_negatives=false_negatives,
        prediction_time_seconds=round(pred_time, 6),
        total_samples=metrics.total_samples,
    )


def select_recommended_model(
    results: list[ModelEvaluationResult],
) -> ModelEvaluationResult:
    """Select the recommended model using the predeclared Macro F1 + phishing recall rule."""
    if not results:
        raise ValueError("Model results list cannot be empty.")
    return max(
        results,
        key=lambda r: (
            r.f1_macro,
            r.phishing_recall,
            -r.prediction_time_seconds,
        ),
    )


def generate_comparison_bar_chart(
    results: list[ModelEvaluationResult],
    output_path: Path,
) -> Path:
    """Save a grouped bar chart comparing key test metrics across the 4 models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r.model_name for r in results]
    metric_specs = [
        ("Accuracy", [r.accuracy for r in results], "#2563eb"),
        ("Macro F1", [r.f1_macro for r in results], "#16a34a"),
        ("Phishing Precision", [r.phishing_precision for r in results], "#d97706"),
        ("Phishing Recall", [r.phishing_recall for r in results], "#dc2626"),
    ]

    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 6))
    for idx, (label, values, color) in enumerate(metric_specs):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color, alpha=0.9)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    min_val = min(min(v) for _, v, _ in metric_specs)
    ax.set_ylim(max(0.0, min_val - 0.02), min(1.02, 1.015))
    ax.set_ylabel("Score")
    ax.set_title("PhishGuard Phase 10 — Held-Out Test Set Model Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_confusion_matrices_figure(
    results: list[ModelEvaluationResult],
    output_path: Path,
) -> Path:
    """Save a 2x2 grid of confusion matrices for all four evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes_flat = axes.ravel()
    class_labels = ["Phishing (0)", "Legitimate (1)"]

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        cm = np.asarray(res.confusion_matrix, dtype=np.int64)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{res.model_name}\n(Macro F1={res.f1_macro:.4f})", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_labels, fontsize=8.5)
        ax.set_yticklabels(class_labels, fontsize=8.5)
        ax.set_xlabel("Predicted Label", fontsize=9)
        ax.set_ylabel("True Label", fontsize=9)

        thresh = cm.max() / 2.0
        cell_tags = [["TP", "FN"], ["FP", "TN"]]
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > thresh else "black"
                ax.text(
                    c,
                    r,
                    f"{cell_tags[r][c]}\n{cm[r, c]:,}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(results), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        "PhishGuard Phase 10 — Held-Out Test Confusion Matrices (0=Phishing, 1=Legitimate)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_evaluation_json_and_csv(
    report: FinalComparisonReport,
    json_path: Path,
    csv_path: Path,
) -> tuple[Path, Path]:
    """Persist final Phase 10 evaluation results to JSON and CSV."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_key",
        "model_name",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "phishing_precision",
        "phishing_recall",
        "phishing_f1",
        "legitimate_precision",
        "legitimate_recall",
        "false_positives",
        "false_negatives",
        "prediction_time_seconds",
        "total_samples",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in report.models:
            row = {k: getattr(m, k) for k in fieldnames}
            writer.writerow(row)

    return json_path, csv_path


def generate_markdown_report(
    report: FinalComparisonReport,
    output_path: Path,
) -> Path:
    """Write a concise Phase 10 final evaluation and model recommendation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rec = next(m for m in report.models if m.model_key == report.recommended_model_key)

    table_rows = [
        "| Model | Accuracy | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | "
        "Phish Prec | Phish Rec | FP | FN | Pred Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report.models:
        marker = " **(Recommended)**" if m.model_key == report.recommended_model_key else ""
        table_rows.append(
            f"| {m.model_name}{marker} | {m.accuracy:.4f} | {m.precision_macro:.4f} | "
            f"{m.recall_macro:.4f} | {m.f1_macro:.4f} | {m.f1_weighted:.4f} | "
            f"{m.phishing_precision:.4f} | {m.phishing_recall:.4f} | "
            f"{m.false_positives:,} | {m.false_negatives:,} | {m.prediction_time_seconds:.4f} |"
        )

    cm_rows = []
    for m in report.models:
        cm = m.confusion_matrix
        cm_rows.append(
            f"- **{m.model_name}**: `[[TP={cm[0][0]:,}, FN={cm[0][1]:,}], "
            f"[FP={cm[1][0]:,}, TN={cm[1][1]:,}]]`"
        )

    content = "\n".join([
        "# PhishGuard — Phase 10 Final Model Comparison Report",
        "",
        f"**Generated (UTC)**: `{report.timestamp_utc}`",
        "",
        "## 1. Methodology & Evaluation Protocol",
        "",
        f"- **Test Partition**: `data/processed/test.csv` ({report.test_samples:,} URLs across "
        f"{report.test_domains:,} domains).",
        f"- **Training Partition**: `data/processed/train.csv` ({report.train_samples:,} URLs "
        f"across {report.train_domains:,} domains).",
        f"- **Domain Overlap Verification**: `{report.domain_overlap_count}` overlapping domains "
        "(strictly disjoint unseen-domain evaluation).",
        "- **Feature Schema**: Identical 9 static URL features (`schema v1.0.0`) extracted "
        "without network, DNS, or webpage access.",
        "- **Preprocessing Isolation**: Each ANN model uses its own saved `StandardScaler` fitted "
        "strictly on `train.csv`. No scalers or models were fitted on `test.csv`.",
        "- **Label Convention**: `0 = phishing` (positive class), `1 = legitimate` "
        "(negative class). "
        "False Positives (FP) are legitimate URLs flagged as phishing; False Negatives (FN) are "
        "phishing URLs missed as legitimate.",
        "",
        "## 2. Consolidated Held-Out Test Comparison",
        "",
        *table_rows,
        "",
        "### Confusion Matrices (`rows=true [0, 1], cols=pred [0, 1]`)",
        "",
        *cm_rows,
        "",
        "### Generated Visuals & Artifacts",
        "",
        "- Model Comparison Bar Chart: `artifacts/reports/model_comparison_chart.png`",
        "- Combined Confusion Matrices: `artifacts/reports/confusion_matrices.png`",
        "- Structured Results: `artifacts/reports/final_evaluation_results.json` and "
        "`artifacts/reports/final_evaluation_results.csv`",
        "",
        "## 3. Model Recommendation",
        "",
        f"- **Predeclared Selection Rule**: {report.selection_rule}",
        f"- **Recommended Model**: **{rec.model_name}** (`{rec.model_key}`)",
        f"- **Justification**: Achieved Macro F1 of `{rec.f1_macro:.4f}`, accuracy of "
        f"`{rec.accuracy:.4f}`, phishing recall of `{rec.phishing_recall:.4f}` "
        f"({rec.false_negatives:,} missed phishing URLs), phishing precision of "
        f"`{rec.phishing_precision:.4f}` ({rec.false_positives:,} false positives), "
        f"and test inference time of `{rec.prediction_time_seconds:.4f}s`.",
        "",
        "## 4. Limitations & Governance Notes",
        "",
        "1. **Prior Baseline Decision Tree Evaluation**: The Phase 6 baseline Decision Tree "
        "test partition was previously evaluated earlier in the project lifecycle. Neither "
        "previous nor current test results were used to adjust any model configurations.",
        "2. **Static URL Scope**: Only 9 lexical/structural URL features are used; content-based "
        "phishing (e.g., compromised legitimate domains with clean URLs) cannot be detected "
        "without external context.",
        "3. **Dataset Domain Distribution**: Performance reflects unseen domains from the "
        "PhiUSIIL dataset distribution and should be monitored against emerging URL patterns.",
        "",
    ])
    output_path.write_text(content, encoding="utf-8")
    return output_path
