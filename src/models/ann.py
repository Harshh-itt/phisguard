"""Artificial Neural Network (ANN) baseline model implementation, CV, and persistence.

Implements the Phase 8 baseline feedforward Multi-Layer Perceptron (MLP)
using scikit-learn's MLPClassifier, trained strictly on approved static URL features.
Preprocessing (StandardScaler) is strictly fitted on training partitions to prevent data leakage.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed
from pydantic import BaseModel, Field
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    METADATA_DIR,
    MODELS_DIR,
    PREPROCESSORS_DIR,
    RANDOM_SEED,
)
from src.evaluation.metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
)
from src.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from src.models.decision_tree import prepare_features_and_targets
from src.preprocessing.pipeline import load_ann_scaler, save_ann_scaler

MODEL_FAMILY: str = "ann"
MODEL_VARIANT: str = "baseline"

# Mandated baseline hyperparameters
DEFAULT_ANN_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (16,),
    "activation": "relu",
    "solver": "adam",
    "batch_size": 100,
    "max_iter": 20,
    "random_state": RANDOM_SEED,
}


class ANNMetadata(BaseModel):
    """Metadata persisted alongside the trained ANN model artifact."""

    model_family: str = Field(default=MODEL_FAMILY)
    model_variant: str = Field(default=MODEL_VARIANT)
    feature_schema_version: str = Field(default=FEATURE_SCHEMA_VERSION)
    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    n_features: int = Field(default=len(FEATURE_NAMES))
    random_seed: int = Field(default=RANDOM_SEED)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    architecture: dict[str, Any] = Field(description="Layer topology and activations")
    training_summary: dict[str, Any] = Field(
        default_factory=dict, description="Iterations and loss summary"
    )
    train_metrics: ClassificationMetrics = Field(
        description="Fit metrics evaluated on full training set"
    )
    cv_metrics: ClassificationMetrics = Field(
        description="Out-of-fold domain-grouped cross-validation metrics"
    )
    train_samples_count: int = Field(description="Total training records used")
    train_domains_count: int = Field(description="Total distinct domains in training set")
    timestamp_utc: str = Field(description="ISO-8601 UTC creation timestamp")


def build_ann_pipeline(
    random_seed: int = RANDOM_SEED,
    ann_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Build an sklearn Pipeline pairing StandardScaler with MLPClassifier.

    Ensures feature scaling is fitted strictly on training data during every fit call.
    """
    params = dict(DEFAULT_ANN_PARAMS)
    if ann_params is not None:
        params.update(ann_params)
    params["random_state"] = random_seed

    scaler = StandardScaler()
    mlp = MLPClassifier(**params)

    return Pipeline([
        ("scaler", scaler),
        ("ann", mlp),
    ])


def train_baseline_ann(
    X: np.ndarray,
    y: np.ndarray,
    random_seed: int = RANDOM_SEED,
    ann_params: dict[str, Any] | None = None,
) -> tuple[StandardScaler, MLPClassifier]:
    """Fit a fresh StandardScaler and MLPClassifier on tabular features.

    Returns the fitted scaler and the fitted classifier as a tuple.
    """
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Feature matrix must have shape (N, {len(FEATURE_NAMES)}), got {X.shape}."
        )
    if len(X) != len(y):
        raise ValueError(f"Length mismatch between X ({len(X)}) and y ({len(y)}).")
    if len(X) == 0:
        raise ValueError("Input feature matrix cannot be empty.")
    if len(np.unique(y)) < 2:
        raise ValueError("Target y must contain at least two classes.")

    pipeline = build_ann_pipeline(random_seed=random_seed, ann_params=ann_params)
    pipeline.fit(X, y)

    scaler: StandardScaler = pipeline.named_steps["scaler"]
    mlp: MLPClassifier = pipeline.named_steps["ann"]

    return scaler, mlp


def _fit_predict_ann_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    val_idx: np.ndarray,
    random_seed: int,
    ann_params: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train pipeline strictly on fold training data and predict on fold validation data."""
    pipeline = build_ann_pipeline(random_seed=random_seed, ann_params=ann_params)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)
    return val_idx, preds


def cross_validate_ann(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_seed: int = RANDOM_SEED,
    ann_params: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> ClassificationMetrics:
    """Perform fold-safe domain-grouped cross-validation on the training set.

    Guarantees that StandardScaler is fitted strictly on each fold's training partition.
    """
    if len(X) != len(y) or len(X) != len(groups):
        raise ValueError("Lengths of X, y, and groups must match.")
    if len(X) == 0:
        raise ValueError("Input data cannot be empty.")
    if len(np.unique(y)) < 2:
        raise ValueError("Target y must contain at least two classes.")

    unique_groups = set(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Unique groups ({len(unique_groups)}) must be >= n_splits ({n_splits})."
        )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(sgkf.split(X, y, groups))

    workers = min(n_splits, n_jobs if n_jobs > 0 else 16)
    fold_results = Parallel(n_jobs=workers)(
        delayed(_fit_predict_ann_fold)(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            val_idx,
            random_seed,
            ann_params,
        )
        for train_idx, val_idx in folds
    )

    oof_predictions = np.zeros(len(y), dtype=np.int64)
    for val_idx, preds in fold_results:
        oof_predictions[val_idx] = preds

    return compute_classification_metrics(y, oof_predictions)


def extract_ann_architecture_summary(model: MLPClassifier) -> dict[str, Any]:
    """Extract structural architecture metadata from a fitted MLPClassifier."""
    if not hasattr(model, "coefs_"):
        raise ValueError("Model is not fitted.")

    layer_shapes = [c.shape for c in model.coefs_]
    total_params = sum(
        w.size + b.size for w, b in zip(model.coefs_, model.intercepts_, strict=True)
    )

    return {
        "input_features": int(model.n_features_in_),
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
        "output_classes": int(model.n_outputs_),
        "layer_shapes": [list(s) for s in layer_shapes],
        "total_trainable_parameters": total_params,
        "activation": str(model.activation),
        "solver": str(model.solver),
        "out_activation": str(getattr(model, "out_activation_", "logistic")),
    }


def extract_ann_training_summary(model: MLPClassifier) -> dict[str, Any]:
    """Extract convergence and loss curve metrics from a fitted MLPClassifier."""
    if not hasattr(model, "loss_curve_"):
        raise ValueError("Model is not fitted.")

    return {
        "n_iter": int(model.n_iter_),
        "final_loss": round(float(model.loss_), 6),
        "best_loss": round(float(getattr(model, "best_loss_", model.loss_)), 6),
        "loss_curve": [round(float(v), 6) for v in model.loss_curve_],
    }


def save_ann_artifacts(
    model: MLPClassifier,
    scaler: StandardScaler,
    metadata: ANNMetadata,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Atomically persist fitted ANN model, fitted scaler, and corresponding metadata files."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR
    prep_dir = Path(preprocessors_dir) if preprocessors_dir else PREPROCESSORS_DIR

    m_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save Scaler using Phase 4 preprocessor pipeline utility
    save_ann_scaler(scaler, prep_dir)
    scaler_path = prep_dir / "ann_scaler.joblib"
    scaler_meta_path = prep_dir / "ann_scaler_metadata.json"

    # 2. Save ANN Model
    model_path = m_dir / "ann_baseline.joblib"
    joblib.dump(model, model_path)

    # 3. Save ANN Metadata
    metadata_path = meta_dir / "ann_baseline_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata.model_dump(), indent=2),
        encoding="utf-8",
    )

    return model_path, metadata_path, scaler_path, scaler_meta_path


def load_ann_artifacts(
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[MLPClassifier, StandardScaler, ANNMetadata]:
    """Load model and scaler artifacts after validating schema and metadata."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR
    prep_dir = Path(preprocessors_dir) if preprocessors_dir else PREPROCESSORS_DIR

    model_path = m_dir / "ann_baseline.joblib"
    metadata_path = meta_dir / "ann_baseline_metadata.json"

    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Artifact files missing: {model_path} or {metadata_path}"
        )

    # Load scaler via Phase 4 preprocessor loader (includes full schema validation)
    scaler = load_ann_scaler(prep_dir)

    meta_raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta = ANNMetadata(**meta_raw)

    if meta.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Feature schema mismatch: expected {FEATURE_SCHEMA_VERSION}, "
            f"got {meta.feature_schema_version}."
        )

    if meta.model_family != MODEL_FAMILY:
        raise ValueError(
            f"Model family mismatch: expected '{MODEL_FAMILY}', got '{meta.model_family}'."
        )

    model = joblib.load(model_path)
    if not isinstance(model, MLPClassifier):
        raise TypeError(f"Loaded artifact is not an MLPClassifier: {type(model)}.")

    return model, scaler, meta


def run_ann_training_pipeline(
    records: list[dict[str, Any]],
    random_seed: int = RANDOM_SEED,
    n_cv_splits: int = 5,
    ann_params: dict[str, Any] | None = None,
    save_artifacts: bool = False,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[MLPClassifier, StandardScaler, ANNMetadata]:
    """Execute end-to-end ANN baseline training, fold-safe CV, and metadata generation."""
    X, y, groups = prepare_features_and_targets(records)

    # 1. Fold-safe domain-grouped cross-validation
    cv_metrics = cross_validate_ann(
        X=X,
        y=y,
        groups=groups,
        n_splits=n_cv_splits,
        random_seed=random_seed,
        ann_params=ann_params,
    )

    # 2. Fit final scaler and baseline model on the full training set
    scaler, model = train_baseline_ann(
        X=X,
        y=y,
        random_seed=random_seed,
        ann_params=ann_params,
    )

    # 3. Evaluate full training fit performance
    X_scaled = scaler.transform(X)
    train_preds = model.predict(X_scaled)
    train_metrics = compute_classification_metrics(y, train_preds)

    architecture = extract_ann_architecture_summary(model)
    training_summary = extract_ann_training_summary(model)

    metadata = ANNMetadata(
        random_seed=random_seed,
        hyperparameters=model.get_params(),
        architecture=architecture,
        training_summary=training_summary,
        train_metrics=train_metrics,
        cv_metrics=cv_metrics,
        train_samples_count=len(y),
        train_domains_count=len(set(groups)),
        timestamp_utc=datetime.now(UTC).isoformat(),
    )

    if save_artifacts:
        save_ann_artifacts(
            model=model,
            scaler=scaler,
            metadata=metadata,
            models_dir=models_dir,
            metadata_dir=metadata_dir,
            preprocessors_dir=preprocessors_dir,
        )

    return model, scaler, metadata
