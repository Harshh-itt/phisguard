"""Unit tests for Phase 10 final model comparison and reporting."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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


def test_verify_zero_domain_overlap() -> None:
    """Verify domain overlap check passes when disjoint and fails on overlap."""
    assert verify_zero_domain_overlap({"a.com", "b.com"}, {"c.com", "d.com"}) == 0
    with pytest.raises(RuntimeError, match="Domain leakage detected"):
        verify_zero_domain_overlap({"a.com", "b.com"}, {"b.com", "c.com"})


def test_evaluate_model_on_test_and_selection(tmp_path: Path) -> None:
    """Verify test evaluation, FP/FN convention (0=phishing), and artifact outputs."""
    rng = np.random.RandomState(42)
    X_train = rng.randn(40, 9)
    y_train = np.array([0, 1] * 20)
    X_test = rng.randn(20, 9)
    y_test = np.array([0, 1] * 10)

    dt = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    scaler = StandardScaler().fit(X_train)
    ann = MLPClassifier(hidden_layer_sizes=(8,), max_iter=20, random_state=42).fit(
        scaler.transform(X_train), y_train
    )

    res_dt = evaluate_model_on_test("dt", "Decision Tree", dt, X_test, y_test)
    res_ann = evaluate_model_on_test(
        "ann", "ANN", ann, X_test, y_test, scaler=scaler
    )

    # Verify confusion matrix convention: cm[0][1] == FN, cm[1][0] == FP
    assert res_dt.false_negatives == res_dt.confusion_matrix[0][1]
    assert res_dt.false_positives == res_dt.confusion_matrix[1][0]

    rec = select_recommended_model([res_dt, res_ann])
    assert rec.model_key in {"dt", "ann"}

    # Duplicate to 4 results for full chart/report testing
    results = [res_dt, res_dt, res_ann, res_ann]
    report = FinalComparisonReport(
        timestamp_utc="2026-01-01T00:00:00Z",
        train_samples=40,
        test_samples=20,
        train_domains=20,
        test_domains=10,
        domain_overlap_count=0,
        selection_rule=PREDECLARED_SELECTION_RULE,
        recommended_model_key=rec.model_key,
        recommended_model_name=rec.model_name,
        models=results,
    )

    json_p, csv_p = save_evaluation_json_and_csv(
        report, tmp_path / "res.json", tmp_path / "res.csv"
    )
    chart_p = generate_comparison_bar_chart(results, tmp_path / "bar.png")
    cm_p = generate_confusion_matrices_figure(results, tmp_path / "cm.png")
    md_p = generate_markdown_report(report, tmp_path / "report.md")

    for p in (json_p, csv_p, chart_p, cm_p, md_p):
        assert p.is_file()
        assert p.stat().st_size > 0

