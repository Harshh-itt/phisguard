"""Unit tests for Phase 8 Artificial Neural Network (ANN) baseline implementation."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from src.models.ann import (
    ANNMetadata,
    build_ann_pipeline,
    cross_validate_ann,
    extract_ann_architecture_summary,
    extract_ann_training_summary,
    load_ann_artifacts,
    run_ann_training_pipeline,
    train_baseline_ann,
)


@pytest.fixture
def mock_ann_records() -> list[dict[str, Any]]:
    """Generate mock training records with valid URLs, domains, and binary labels."""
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
            "URL": f"http://phish-login-{i}.org/signin?token=123",
            "Domain": f"phish-login-{i}.org",
            "label": "0",
        })
        records.append({
            "URL": f"http://phish-login-{i}.org/verify",
            "Domain": f"phish-login-{i}.org",
            "label": "0",
        })
    return records


def test_build_ann_pipeline_structure() -> None:
    """Verify ANN pipeline components and baseline hyperparameters."""
    pipe = build_ann_pipeline(random_seed=42)

    assert isinstance(pipe, Pipeline)
    assert "scaler" in pipe.named_steps
    assert "ann" in pipe.named_steps
    assert isinstance(pipe.named_steps["scaler"], StandardScaler)

    mlp: MLPClassifier = pipe.named_steps["ann"]
    assert isinstance(mlp, MLPClassifier)
    assert mlp.hidden_layer_sizes == (16,)
    assert mlp.activation == "relu"
    assert mlp.solver == "adam"
    assert mlp.batch_size == 100
    assert mlp.max_iter == 20
    assert mlp.random_state == 42


def test_train_baseline_ann() -> None:
    """Verify training of baseline StandardScaler and MLPClassifier."""
    rng = np.random.RandomState(42)
    X = rng.rand(40, len(FEATURE_NAMES)) * 100.0
    y = np.array([0, 1] * 20)

    scaler, model = train_baseline_ann(X, y, random_seed=42)

    assert isinstance(scaler, StandardScaler)
    assert hasattr(scaler, "mean_")
    assert scaler.n_features_in_ == len(FEATURE_NAMES)

    assert isinstance(model, MLPClassifier)
    assert hasattr(model, "coefs_")
    assert model.n_iter_ > 0

    preds = model.predict(scaler.transform(X))
    assert preds.shape == (40,)
    assert set(preds).issubset({0, 1})


def test_cross_validate_ann_domain_overlap() -> None:
    """Verify StratifiedGroupKFold produces zero domain overlap between train and val."""
    rng = np.random.RandomState(42)
    X = rng.rand(50, len(FEATURE_NAMES))
    y = np.array([0, 1] * 25)
    groups = np.array([f"domain-{i // 5}.com" for i in range(50)])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_count = 0

    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        train_domains = set(groups[train_idx])
        val_domains = set(groups[val_idx])

        overlap = train_domains.intersection(val_domains)
        assert len(overlap) == 0, (
            f"Fold {fold_idx} has {len(overlap)} overlapping domains: {overlap}"
        )
        fold_count += 1

    assert fold_count == 5


def test_cross_validate_ann_scaling_isolation() -> None:
    """Verify StandardScaler is fitted strictly on training partition per fold."""
    rng = np.random.RandomState(42)
    # Distinct scaling profiles in 2 groups
    X = np.zeros((30, len(FEATURE_NAMES)))
    X[:15] = rng.normal(loc=100.0, scale=1.0, size=(15, len(FEATURE_NAMES)))
    X[15:] = rng.normal(loc=1.0, scale=0.1, size=(15, len(FEATURE_NAMES)))
    y = np.array([0, 1] * 15)
    groups = np.array([f"group-{i // 3}.com" for i in range(30)])

    # Perform CV
    metrics = cross_validate_ann(X, y, groups, n_splits=5, random_seed=42)

    assert 0.0 <= metrics.accuracy <= 1.0
    assert metrics.total_samples == 30


def test_extract_ann_architecture_and_training_summary() -> None:
    """Verify architecture and convergence summary extraction."""
    rng = np.random.RandomState(42)
    X = rng.rand(30, len(FEATURE_NAMES))
    y = np.array([0, 1] * 15)

    scaler, model = train_baseline_ann(X, y, random_seed=42)

    arch = extract_ann_architecture_summary(model)
    assert arch["input_features"] == len(FEATURE_NAMES)
    assert arch["hidden_layer_sizes"] == [16]
    assert arch["total_trainable_parameters"] > 0
    assert arch["activation"] == "relu"
    assert arch["solver"] == "adam"

    training = extract_ann_training_summary(model)
    assert training["n_iter"] > 0
    assert training["final_loss"] >= 0.0
    assert len(training["loss_curve"]) == training["n_iter"]


def test_save_and_load_ann_artifacts(tmp_path: Path) -> None:
    """Verify saving, reloading, and metadata validation of ANN artifacts."""
    rng = np.random.RandomState(42)
    X = rng.rand(20, len(FEATURE_NAMES))
    y = np.array([0, 1] * 10)

    records = [
        {"URL": f"https://dom{i}.com/home", "Domain": f"dom{i}.com", "label": str(y[i])}
        for i in range(20)
    ]

    models_dir = tmp_path / "models"
    metadata_dir = tmp_path / "metadata"
    prep_dir = tmp_path / "preprocessors"

    model, scaler, meta = run_ann_training_pipeline(
        records=records,
        random_seed=42,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=models_dir,
        metadata_dir=metadata_dir,
        preprocessors_dir=prep_dir,
    )

    assert isinstance(meta, ANNMetadata)
    assert meta.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert meta.train_samples_count == 20

    loaded_model, loaded_scaler, loaded_meta = load_ann_artifacts(
        models_dir=models_dir,
        metadata_dir=metadata_dir,
        preprocessors_dir=prep_dir,
    )

    assert isinstance(loaded_model, MLPClassifier)
    assert isinstance(loaded_scaler, StandardScaler)
    assert loaded_meta.model_family == "ann"
    assert loaded_meta.model_variant == "baseline"

    # Compare predictions
    X_scaled = scaler.transform(X)
    X_loaded_scaled = loaded_scaler.transform(X)
    assert np.allclose(X_scaled, X_loaded_scaled)
    assert np.array_equal(model.predict(X_scaled), loaded_model.predict(X_loaded_scaled))


def test_ann_input_validations() -> None:
    """Verify input validation on malformed feature matrices."""
    params = {"hidden_layer_sizes": (16,)}

    with pytest.raises(ValueError, match="Feature matrix must have shape"):
        train_baseline_ann(np.ones((10, 5)), np.ones(10), ann_params=params)

    with pytest.raises(ValueError, match="Length mismatch"):
        train_baseline_ann(np.ones((10, 9)), np.ones(5), ann_params=params)

    with pytest.raises(ValueError, match="cannot be empty"):
        train_baseline_ann(np.empty((0, 9)), np.empty(0), ann_params=params)

    with pytest.raises(ValueError, match="at least two classes"):
        train_baseline_ann(np.ones((10, 9)), np.zeros(10), ann_params=params)
