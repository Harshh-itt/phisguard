"""Unit tests for Phase 7 Decision Tree Hyperparameter Tuning."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from src.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from src.models.decision_tree import (
    run_decision_tree_training_pipeline,
)
from src.models.decision_tree_tuning import (
    BaselineVsTunedComparison,
    DecisionTreeHyperparameters,
    TunedDecisionTreeMetadata,
    evaluate_decision_tree_candidate,
    get_default_tuning_grid,
    load_tuned_decision_tree_artifacts,
    run_decision_tree_tuning_pipeline,
    tune_decision_tree,
)


@pytest.fixture
def mock_tuning_records() -> list[dict[str, Any]]:
    """Generate mock records across 10 distinct domains."""
    records: list[dict[str, Any]] = []
    for i in range(5):
        records.append({
            "URL": f"https://legit-site-{i}.com/home",
            "Domain": f"legit-site-{i}.com",
            "label": "1",
        })
        records.append({
            "URL": f"https://legit-site-{i}.com/about",
            "Domain": f"legit-site-{i}.com",
            "label": "1",
        })
    for i in range(5):
        records.append({
            "URL": f"http://phish-site-{i}.org/signin?token=xyz",
            "Domain": f"phish-site-{i}.org",
            "label": "0",
        })
        records.append({
            "URL": f"http://phish-site-{i}.org/verify",
            "Domain": f"phish-site-{i}.org",
            "label": "0",
        })
    return records


def test_hyperparameter_model_validation() -> None:
    """Verify pydantic validation constraints on hyperparameter candidates."""
    # Valid configurations
    hp = DecisionTreeHyperparameters(
        criterion="entropy",
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        ccp_alpha=0.001,
        random_state=42,
    )
    assert hp.criterion == "entropy"
    assert hp.max_depth == 15

    # Invalid criterion
    with pytest.raises(ValueError, match="Invalid criterion"):
        DecisionTreeHyperparameters(criterion="invalid_metric")

    # Invalid max_depth
    with pytest.raises(ValueError, match="max_depth must be >= 1"):
        DecisionTreeHyperparameters(max_depth=0)

    # Invalid min_samples_split
    with pytest.raises(ValueError, match="min_samples_split must be >= 2"):
        DecisionTreeHyperparameters(min_samples_split=1)

    # Invalid min_samples_leaf
    with pytest.raises(ValueError, match="min_samples_leaf must be >= 1"):
        DecisionTreeHyperparameters(min_samples_leaf=0)

    # Invalid ccp_alpha
    with pytest.raises(ValueError, match="ccp_alpha must be non-negative"):
        DecisionTreeHyperparameters(ccp_alpha=-0.05)


def test_default_tuning_grid_coverage() -> None:
    """Verify that default tuning grid investigates all 5 mandatory dimensions."""
    grid = get_default_tuning_grid()
    assert len(grid) >= 10

    criteria = {c["criterion"] for c in grid}
    assert "gini" in criteria
    assert "entropy" in criteria

    depths = {c["max_depth"] for c in grid}
    assert None in depths
    assert any(isinstance(d, int) for d in depths)

    splits = {c["min_samples_split"] for c in grid}
    assert any(s > 2 for s in splits)

    leaves = {c["min_samples_leaf"] for c in grid}
    assert any(leaf > 1 for leaf in leaves)

    alphas = {c["ccp_alpha"] for c in grid}
    assert 0.0 in alphas
    assert any(a > 0.0 for a in alphas)


def test_evaluate_candidate_input_validations() -> None:
    """Verify error handling on invalid shapes and empty inputs."""
    X = np.ones((10, len(FEATURE_NAMES)))
    y = np.array([0, 1] * 5)
    groups = np.array([f"dom{i}.com" for i in range(10)])
    params = {"criterion": "gini"}

    # Length mismatch
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_decision_tree_candidate(X[:5], y, groups, params)

    # Empty data
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_decision_tree_candidate(np.empty((0, 9)), np.empty((0,)), np.empty((0,)), params)

    # Single class
    with pytest.raises(ValueError, match="at least two classes"):
        evaluate_decision_tree_candidate(X, np.zeros(10), groups, params)

    # Insufficient groups
    with pytest.raises(ValueError, match="Unique groups"):
        evaluate_decision_tree_candidate(X, y, np.array(["same.com"] * 10), params, n_splits=5)


def test_evaluate_candidate_execution() -> None:
    """Verify grouped CV evaluation returns valid metrics and timing."""
    X = np.random.RandomState(42).randint(0, 50, size=(20, len(FEATURE_NAMES)))
    y = np.array([1] * 10 + [0] * 10)
    groups = np.array([f"dom{i // 2}.com" for i in range(20)])
    params = {"criterion": "gini", "max_depth": 5}

    metrics, elapsed = evaluate_decision_tree_candidate(
        X, y, groups, params, n_splits=5, random_seed=42
    )

    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.f1_macro <= 1.0
    assert elapsed > 0.0
    assert metrics.total_samples == 20


def test_tune_decision_tree_selection() -> None:
    """Verify tuning selects best model and constructs metadata and comparisons."""
    X = np.random.RandomState(42).randint(0, 100, size=(30, len(FEATURE_NAMES)))
    y = np.array([1] * 15 + [0] * 15)
    groups = np.array([f"dom{i // 3}.com" for i in range(30)])

    mini_grid = [
        {
            "criterion": "gini",
            "max_depth": 3,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "entropy",
            "max_depth": 3,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
    ]

    model, meta = tune_decision_tree(
        X=X,
        y=y,
        groups=groups,
        param_grid=mini_grid,
        n_splits=5,
        random_seed=42,
        verbose=False,
    )

    assert isinstance(model, DecisionTreeClassifier)
    assert isinstance(meta, TunedDecisionTreeMetadata)
    assert meta.model_variant == "tuned"
    assert meta.trials_count == 2
    assert len(meta.all_trials_summary) == 2
    assert meta.tree_depth > 0
    assert meta.node_count > 0
    assert len(meta.feature_importances) == len(FEATURE_NAMES)


def test_save_and_load_tuned_artifacts(tmp_path: Path) -> None:
    """Verify persistence, reloading, and metadata validation of tuned artifacts."""
    X = np.random.RandomState(42).randint(0, 50, size=(20, len(FEATURE_NAMES)))
    y = np.array([1] * 10 + [0] * 10)

    records = [
        {"URL": f"https://dom{i}.com/path", "Domain": f"dom{i}.com", "label": str(y[i])}
        for i in range(20)
    ]

    mini_grid = [
        {
            "criterion": "gini",
            "max_depth": 4,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        }
    ]

    model, meta = run_decision_tree_tuning_pipeline(
        records=records,
        param_grid=mini_grid,
        random_seed=42,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=tmp_path / "models",
        metadata_dir=tmp_path / "metadata",
        verbose=False,
    )

    loaded_model, loaded_meta = load_tuned_decision_tree_artifacts(
        models_dir=tmp_path / "models",
        metadata_dir=tmp_path / "metadata",
    )

    assert isinstance(loaded_model, DecisionTreeClassifier)
    assert loaded_meta.model_variant == "tuned"
    assert loaded_meta.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert loaded_meta.best_hyperparameters["criterion"] == "gini"
    assert np.array_equal(loaded_model.predict(X), model.predict(X))


def test_baseline_artifact_immutability(tmp_path: Path) -> None:
    """Verify that tuning pipeline does not overwrite or mutate baseline artifacts."""
    records = [
        {"URL": f"https://site{i}.com/p", "Domain": f"site{i}.com", "label": str(i % 2)}
        for i in range(20)
    ]
    models_dir = tmp_path / "models"
    metadata_dir = tmp_path / "metadata"

    # 1. First save baseline artifacts
    baseline_model, baseline_meta = run_decision_tree_training_pipeline(
        records=records,
        random_seed=42,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=models_dir,
        metadata_dir=metadata_dir,
    )

    baseline_model_file = models_dir / "decision_tree_baseline.joblib"
    baseline_meta_file = metadata_dir / "decision_tree_baseline_metadata.json"
    baseline_model_bytes_before = baseline_model_file.read_bytes()
    baseline_meta_bytes_before = baseline_meta_file.read_bytes()

    # 2. Run tuning pipeline saving to the same directories
    mini_grid = [
        {
            "criterion": "entropy",
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        }
    ]
    tuned_model, tuned_meta = run_decision_tree_tuning_pipeline(
        records=records,
        param_grid=mini_grid,
        random_seed=42,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=models_dir,
        metadata_dir=metadata_dir,
        verbose=False,
    )

    # 3. Assert baseline files were NOT overwritten
    assert baseline_model_file.read_bytes() == baseline_model_bytes_before
    assert baseline_meta_file.read_bytes() == baseline_meta_bytes_before

    # 4. Assert tuned files exist separately
    tuned_model_file = models_dir / "decision_tree_tuned.joblib"
    tuned_meta_file = metadata_dir / "decision_tree_tuned_metadata.json"
    assert tuned_model_file.exists()
    assert tuned_meta_file.exists()

    # 5. Assert baseline comparison is computed
    assert tuned_meta.baseline_comparison is not None
    assert isinstance(tuned_meta.baseline_comparison, BaselineVsTunedComparison)


def test_stratified_group_kfold_no_domain_overlap() -> None:
    """Verify StratifiedGroupKFold produces zero domain overlap between train and val."""
    rng = np.random.RandomState(42)
    # 50 records across 10 distinct domains (5 samples each, mixed labels)
    X = rng.rand(50, len(FEATURE_NAMES))
    y = np.array([0, 1] * 25)
    groups = np.array([f"domain-{i // 5}.com" for i in range(50)])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_count = 0

    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        train_domains = set(groups[train_idx])
        val_domains = set(groups[val_idx])

        # Enforce zero domain leakage across train and validation sets
        domain_overlap = train_domains.intersection(val_domains)
        assert len(domain_overlap) == 0, (
            f"Fold {fold_idx} has {len(domain_overlap)} overlapping domains: {domain_overlap}"
        )
        assert len(train_idx) > 0
        assert len(val_idx) > 0
        fold_count += 1

    assert fold_count == 5
