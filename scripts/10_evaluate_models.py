"""Phase 10 execution script: Final held-out test comparison across all 4 models.

Evaluates:
1. Decision Tree Baseline (Phase 6)
2. Tuned Decision Tree (Phase 7)
3. ANN Baseline (Phase 8)
4. Tuned ANN (Phase 9)

Strictly applies frozen models and saved scalers to data/processed/test.csv
after verifying zero domain overlap with data/processed/train.csv.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

from src.config import (
    METADATA_DIR,
    MODELS_DIR,
    PREPROCESSORS_DIR,
    REPORTS_DIR,
    TEST_DATASET_FILE,
    TRAIN_DATASET_FILE,
)
from src.evaluation.model_comparison import (
    PREDECLARED_SELECTION_RULE,
    FinalComparisonReport,
    evaluate_model_on_test,
    generate_comparison_bar_chart,
    generate_confusion_matrices_figure,
    generate_markdown_report,
    save_evaluation_json_and_csv,
    select_recommended_model,
    verify_zero_domain_overlap,
)
from src.models.ann import load_ann_artifacts
from src.models.ann_tuning import load_tuned_ann_artifacts
from src.models.decision_tree import (
    load_decision_tree_artifacts,
    prepare_features_and_targets,
)
from src.models.decision_tree_tuning import load_tuned_decision_tree_artifacts


def _load_validated_records(csv_path: Path) -> list[dict[str, str]]:
    """Load and validate required columns and values from a dataset CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    required_columns = ("URL", "Domain", "label")
    records: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Dataset CSV {csv_path} is empty or missing a header row.")
        missing = [col for col in required_columns if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Dataset CSV {csv_path} missing required columns: {missing}")
        for row_num, row in enumerate(reader, start=2):
            for col in required_columns:
                val = row.get(col)
                if val is None or not val.strip():
                    raise ValueError(
                        f"Row {row_num} in {csv_path} has empty value for '{col}'."
                    )
            records.append({
                "URL": row["URL"],
                "Domain": row["Domain"],
                "label": row["label"],
            })

    if not records:
        raise ValueError(f"Dataset CSV {csv_path} contains no data rows.")
    return records


def main() -> None:
    """Execute Phase 10 final evaluation and generate comparison artifacts."""
    print("=" * 70)
    print("PHISHGUARD — PHASE 10: FINAL MODEL COMPARISON ON HELD-OUT TEST SET")
    print("=" * 70)

    train_records = _load_validated_records(TRAIN_DATASET_FILE)
    test_records = _load_validated_records(TEST_DATASET_FILE)

    train_domains = {r["Domain"].strip().lower() for r in train_records}
    test_domains = {r["Domain"].strip().lower() for r in test_records}
    overlap_count = verify_zero_domain_overlap(train_domains, test_domains)
    print(
        f"Verified zero domain overlap: {len(train_domains):,} train domains vs "
        f"{len(test_domains):,} test domains."
    )

    X_test, y_test, _ = prepare_features_and_targets(test_records)
    print(f"Prepared test feature matrix: X_test={X_test.shape}, y_test={y_test.shape}\n")

    dt_base_model, _ = load_decision_tree_artifacts(MODELS_DIR, METADATA_DIR)
    dt_tuned_model, _ = load_tuned_decision_tree_artifacts(MODELS_DIR, METADATA_DIR)
    ann_base_model, ann_base_scaler, _ = load_ann_artifacts(
        MODELS_DIR, METADATA_DIR, PREPROCESSORS_DIR
    )
    ann_tuned_model, ann_tuned_scaler, _ = load_tuned_ann_artifacts(
        MODELS_DIR, METADATA_DIR, PREPROCESSORS_DIR
    )

    results = [
        evaluate_model_on_test(
            model_key="decision_tree_baseline",
            model_name="Decision Tree Baseline",
            model=dt_base_model,
            X_test=X_test,
            y_test=y_test,
        ),
        evaluate_model_on_test(
            model_key="decision_tree_tuned",
            model_name="Decision Tree Tuned",
            model=dt_tuned_model,
            X_test=X_test,
            y_test=y_test,
        ),
        evaluate_model_on_test(
            model_key="ann_baseline",
            model_name="ANN Baseline",
            model=ann_base_model,
            X_test=X_test,
            y_test=y_test,
            scaler=ann_base_scaler,
        ),
        evaluate_model_on_test(
            model_key="ann_tuned",
            model_name="ANN Tuned",
            model=ann_tuned_model,
            X_test=X_test,
            y_test=y_test,
            scaler=ann_tuned_scaler,
        ),
    ]

    recommended = select_recommended_model(results)
    report = FinalComparisonReport(
        timestamp_utc=datetime.now(UTC).isoformat(),
        train_samples=len(train_records),
        test_samples=len(test_records),
        train_domains=len(train_domains),
        test_domains=len(test_domains),
        domain_overlap_count=overlap_count,
        selection_rule=PREDECLARED_SELECTION_RULE,
        recommended_model_key=recommended.model_key,
        recommended_model_name=recommended.model_name,
        models=results,
    )

    reports_dir = Path(REPORTS_DIR)
    json_path, csv_path = save_evaluation_json_and_csv(
        report,
        reports_dir / "final_evaluation_results.json",
        reports_dir / "final_evaluation_results.csv",
    )
    chart_path = generate_comparison_bar_chart(
        results, reports_dir / "model_comparison_chart.png"
    )
    cm_path = generate_confusion_matrices_figure(
        results, reports_dir / "confusion_matrices.png"
    )
    md_path = generate_markdown_report(
        report, reports_dir / "phase10_final_report.md"
    )

    print("FINAL TEST COMPARISON TABLE:")
    for r in results:
        print(
            f"  {r.model_name:<24} | Acc={r.accuracy:.4f} | MacroF1={r.f1_macro:.4f} "
            f"| PhishRec={r.phishing_recall:.4f} | FP={r.false_positives:,} "
            f"| FN={r.false_negatives:,} | Time={r.prediction_time_seconds:.4f}s"
        )
    print(f"\nRecommended Model: {recommended.model_name} ({recommended.model_key})")
    print(f"Saved JSON:   {json_path}")
    print(f"Saved CSV:    {csv_path}")
    print(f"Saved Chart:  {chart_path}")
    print(f"Saved CMs:    {cm_path}")
    print(f"Saved Report: {md_path}")


if __name__ == "__main__":
    main()

