"""Phase 9 Artificial Neural Network (ANN) hyperparameter tuning and persistence.

Evaluates a focused set of MLPClassifier candidate configurations using
5-fold domain-grouped StratifiedGroupKFold cross-validation strictly on the
training partition, with fold-isolated StandardScaler preprocessing.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed
from pydantic import BaseModel, Field
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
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
from src.models.ann import (
    build_ann_pipeline,
    extract_ann_architecture_summary,
    extract_ann_training_summary,
    train_baseline_ann,
)
from src.models.decision_tree import prepare_features_and_targets
from src.preprocessing.pipeline import validate_schema_compatibility

MODEL_FAMILY: str = "ann"
MODEL_VARIANT: str = "tuned"

DEFAULT_ANN_TUNING_CANDIDATES: list[dict[str, Any]] = [
    {
        "candidate_id": "ann_16_a0.0001_lr0.001_m50",
        "hidden_layer_sizes": (16,),
        "alpha": 0.0001,
        "learning_rate_init": 0.001,
        "max_iter": 50,
    },
    {
        "candidate_id": "ann_32_a0.0001_lr0.001_m50",
        "hidden_layer_sizes": (32,),
        "alpha": 0.0001,
        "learning_rate_init": 0.001,
        "max_iter": 50,
    },
    {
        "candidate_id": "ann_32_16_a0.0001_lr0.001_m50",
        "hidden_layer_sizes": (32, 16),
        "alpha": 0.0001,
        "learning_rate_init": 0.001,
        "max_iter": 50,
    },
    {
        "candidate_id": "ann_32_a0.001_lr0.001_m50",
        "hidden_layer_sizes": (32,),
        "alpha": 0.001,
        "learning_rate_init": 0.001,
        "max_iter": 50,
    },
]


class ANNCandidateResult(BaseModel):
    """Cross-validation result for a single ANN hyperparameter candidate."""

    candidate_id: str
    hyperparameters: dict[str, Any]
    cv_metrics: ClassificationMetrics
    convergence_warnings_count: int = 0
    convergence_warnings: list[str] = Field(default_factory=list)
    cv_duration_seconds: float


class ANNTunedMetadata(BaseModel):
    """Metadata persisted alongside the tuned ANN model artifact."""

    model_family: str = Field(default=MODEL_FAMILY)
    model_variant: str = Field(default=MODEL_VARIANT)
    feature_schema_version: str = Field(default=FEATURE_SCHEMA_VERSION)
    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    n_features: int = Field(default=len(FEATURE_NAMES))
    random_seed: int = Field(default=RANDOM_SEED)
    selected_candidate_id: str
    selected_hyperparameters: dict[str, Any] = Field(default_factory=dict)
    architecture: dict[str, Any]
    training_summary: dict[str, Any] = Field(default_factory=dict)
    train_metrics: ClassificationMetrics
    cv_metrics: ClassificationMetrics
    baseline_cv_f1_macro: float | None = Field(
        default=None,
        description="Reference out-of-fold Macro F1 from Phase 8 ANN baseline",
    )
    candidate_results: list[ANNCandidateResult] = Field(default_factory=list)
    final_refit_convergence_warnings: list[str] = Field(default_factory=list)
    train_samples_count: int
    train_domains_count: int
    timestamp_utc: str


def _fit_predict_ann_fold_with_warnings(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    val_idx: np.ndarray,
    random_seed: int,
    ann_params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit ANN pipeline on fold training data and capture ConvergenceWarnings."""
    pipeline = build_ann_pipeline(random_seed=random_seed, ann_params=ann_params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train)
    conv_msgs = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    preds = pipeline.predict(X_val)
    return val_idx, preds, conv_msgs


def evaluate_ann_candidate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    candidate: dict[str, Any],
    n_splits: int = 5,
    random_seed: int = RANDOM_SEED,
    n_jobs: int | None = None,
) -> ANNCandidateResult:
    """Evaluate one ANN candidate using fold-safe 5-fold StratifiedGroupKFold CV."""
    candidate_id = str(candidate["candidate_id"])
    ann_params: dict[str, Any] = {
        "hidden_layer_sizes": tuple(candidate["hidden_layer_sizes"]),
        "alpha": float(candidate["alpha"]),
        "learning_rate_init": float(candidate["learning_rate_init"]),
        "max_iter": int(candidate["max_iter"]),
        "activation": "relu",
        "solver": "adam",
        "batch_size": 100,
    }

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(sgkf.split(X, y, groups))

    cpu_count = os.cpu_count() or 2
    workers = min(n_splits, n_jobs if n_jobs and n_jobs > 0 else min(4, cpu_count))

    t0 = time.perf_counter()
    fold_results = Parallel(n_jobs=workers)(
        delayed(_fit_predict_ann_fold_with_warnings)(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            val_idx,
            random_seed,
            ann_params,
        )
        for train_idx, val_idx in folds
    )
    duration = time.perf_counter() - t0

    oof_preds = np.zeros(len(y), dtype=np.int64)
    all_warnings: list[str] = []
    for fold_idx, (val_idx, preds, conv_msgs) in enumerate(fold_results):
        oof_preds[val_idx] = preds
        for msg in conv_msgs:
            all_warnings.append(f"Fold {fold_idx}: {msg}")

    cv_metrics = compute_classification_metrics(y, oof_preds)

    serializable_params = {
        **ann_params,
        "hidden_layer_sizes": list(ann_params["hidden_layer_sizes"]),
        "random_state": random_seed,
    }

    return ANNCandidateResult(
        candidate_id=candidate_id,
        hyperparameters=serializable_params,
        cv_metrics=cv_metrics,
        convergence_warnings_count=len(all_warnings),
        convergence_warnings=all_warnings,
        cv_duration_seconds=round(duration, 3),
    )


def save_tuned_ann_artifacts(
    model: MLPClassifier,
    scaler: StandardScaler,
    metadata: ANNTunedMetadata,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Persist tuned ANN model, scaler, and metadata under separate filenames."""
    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("Scaler must be fitted before saving.")
    if scaler.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError("Scaler feature count does not match the current schema.")

    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR
    prep_dir = Path(preprocessors_dir) if preprocessors_dir else PREPROCESSORS_DIR

    m_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = prep_dir / "ann_tuned_scaler.joblib"
    scaler_meta_path = prep_dir / "ann_tuned_scaler_metadata.json"
    joblib.dump(scaler, scaler_path)
    scaler_meta_path.write_text(
        json.dumps(
            {
                "preprocessor_type": "StandardScaler",
                "model_variant": MODEL_VARIANT,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "feature_names": list(FEATURE_NAMES),
                "n_features": len(FEATURE_NAMES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model_path = m_dir / "ann_tuned.joblib"
    joblib.dump(model, model_path)

    metadata_path = meta_dir / "ann_tuned_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata.model_dump(), indent=2),
        encoding="utf-8",
    )

    return model_path, metadata_path, scaler_path, scaler_meta_path


def load_tuned_ann_artifacts(
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[MLPClassifier, StandardScaler, ANNTunedMetadata]:
    """Load tuned ANN model, scaler, and metadata after schema validation."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR
    prep_dir = Path(preprocessors_dir) if preprocessors_dir else PREPROCESSORS_DIR

    model_path = m_dir / "ann_tuned.joblib"
    metadata_path = meta_dir / "ann_tuned_metadata.json"
    scaler_path = prep_dir / "ann_tuned_scaler.joblib"
    scaler_meta_path = prep_dir / "ann_tuned_scaler_metadata.json"

    for path in (model_path, metadata_path, scaler_path, scaler_meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Tuned ANN artifact missing: {path}")

    scaler_meta = json.loads(scaler_meta_path.read_text(encoding="utf-8"))
    validate_schema_compatibility(
        scaler_meta["feature_schema_version"],
        tuple(scaler_meta["feature_names"]),
    )
    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Loaded scaler is not a StandardScaler: {type(scaler)}.")

    meta_raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta = ANNTunedMetadata(**meta_raw)
    validate_schema_compatibility(meta.feature_schema_version, tuple(meta.feature_names))

    model = joblib.load(model_path)
    if not isinstance(model, MLPClassifier):
        raise TypeError(f"Loaded model is not an MLPClassifier: {type(model)}.")

    return model, scaler, meta


def _read_baseline_cv_f1_macro(metadata_dir: Path | str | None = None) -> float | None:
    """Read Phase 8 ANN baseline CV Macro F1 reference if available."""
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR
    baseline_meta_path = meta_dir / "ann_baseline_metadata.json"
    if not baseline_meta_path.is_file():
        return None
    raw = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
    cv_metrics = raw.get("cv_metrics")
    if isinstance(cv_metrics, dict) and "f1_macro" in cv_metrics:
        return float(cv_metrics["f1_macro"])
    return None


def run_ann_tuning_pipeline(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
    random_seed: int = RANDOM_SEED,
    n_cv_splits: int = 5,
    n_jobs: int | None = None,
    save_artifacts: bool = False,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    preprocessors_dir: Path | str | None = None,
) -> tuple[MLPClassifier, StandardScaler, ANNTunedMetadata]:
    """Run Phase 9 ANN hyperparameter search, selection by Macro F1, and full refit."""
    candidate_list = candidates or DEFAULT_ANN_TUNING_CANDIDATES
    if not candidate_list:
        raise ValueError("Candidate list cannot be empty.")

    X, y, groups = prepare_features_and_targets(records)
    if len(set(groups)) < n_cv_splits:
        raise ValueError(
            f"Unique domains ({len(set(groups))}) must be >= n_cv_splits ({n_cv_splits})."
        )

    results: list[ANNCandidateResult] = []
    for candidate in candidate_list:
        res = evaluate_ann_candidate(
            X=X,
            y=y,
            groups=groups,
            candidate=candidate,
            n_splits=n_cv_splits,
            random_seed=random_seed,
            n_jobs=n_jobs,
        )
        results.append(res)

    best_result = max(
        results,
        key=lambda r: (
            r.cv_metrics.f1_macro,
            r.cv_metrics.per_class["phishing"].recall,
        ),
    )

    selected_params = dict(best_result.hyperparameters)
    selected_params["hidden_layer_sizes"] = tuple(selected_params["hidden_layer_sizes"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scaler, model = train_baseline_ann(
            X=X,
            y=y,
            random_seed=random_seed,
            ann_params=selected_params,
        )
    refit_warnings = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]

    train_preds = model.predict(scaler.transform(X))
    train_metrics = compute_classification_metrics(y, train_preds)

    metadata = ANNTunedMetadata(
        random_seed=random_seed,
        selected_candidate_id=best_result.candidate_id,
        selected_hyperparameters=best_result.hyperparameters,
        architecture=extract_ann_architecture_summary(model),
        training_summary=extract_ann_training_summary(model),
        train_metrics=train_metrics,
        cv_metrics=best_result.cv_metrics,
        baseline_cv_f1_macro=_read_baseline_cv_f1_macro(metadata_dir),
        candidate_results=results,
        final_refit_convergence_warnings=refit_warnings,
        train_samples_count=len(y),
        train_domains_count=len(set(groups)),
        timestamp_utc=datetime.now(UTC).isoformat(),
    )

    if save_artifacts:
        save_tuned_ann_artifacts(
            model=model,
            scaler=scaler,
            metadata=metadata,
            models_dir=models_dir,
            metadata_dir=metadata_dir,
            preprocessors_dir=preprocessors_dir,
        )

    return model, scaler, metadata

