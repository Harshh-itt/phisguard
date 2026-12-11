"""Decision Tree hyperparameter tuning, grouped validation, and persistence.

Implements Phase 7 systematic hyperparameter investigation across:
1. max_depth
2. min_samples_split
3. min_samples_leaf
4. criterion (Gini vs. Entropy)
5. ccp_alpha (cost-complexity pruning)

Evaluated strictly using domain-grouped cross-validation (StratifiedGroupKFold)
on training data only. Primary selection metric is macro F1.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed
from pydantic import BaseModel, Field, field_validator
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    METADATA_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)
from src.evaluation.metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
)
from src.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from src.models.decision_tree import (
    DecisionTreeMetadata,
    extract_feature_importances,
    load_decision_tree_artifacts,
    prepare_features_and_targets,
)

MODEL_FAMILY: str = "decision_tree"
MODEL_VARIANT: str = "tuned"


class DecisionTreeHyperparameters(BaseModel):
    """Validated hyperparameter candidate configuration for DecisionTreeClassifier."""

    criterion: str = Field(default="gini")
    max_depth: int | None = Field(default=None)
    min_samples_split: int = Field(default=2)
    min_samples_leaf: int = Field(default=1)
    ccp_alpha: float = Field(default=0.0)
    random_state: int = Field(default=RANDOM_SEED)

    @field_validator("criterion")
    @classmethod
    def validate_criterion(cls, v: str) -> str:
        valid_criteria = {"gini", "entropy", "log_loss"}
        if v not in valid_criteria:
            raise ValueError(
                f"Invalid criterion '{v}'. Supported criteria are: {sorted(valid_criteria)}"
            )
        return v

    @field_validator("max_depth")
    @classmethod
    def validate_max_depth(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError(f"max_depth must be >= 1 or None, got {v}")
        return v

    @field_validator("min_samples_split")
    @classmethod
    def validate_min_samples_split(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"min_samples_split must be >= 2, got {v}")
        return v

    @field_validator("min_samples_leaf")
    @classmethod
    def validate_min_samples_leaf(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"min_samples_leaf must be >= 1, got {v}")
        return v

    @field_validator("ccp_alpha")
    @classmethod
    def validate_ccp_alpha(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError(f"ccp_alpha must be non-negative, got {v}")
        return v

    def to_sklearn_params(self) -> dict[str, Any]:
        """Convert to keyword arguments dictionary for DecisionTreeClassifier."""
        return {
            "criterion": self.criterion,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "ccp_alpha": self.ccp_alpha,
            "random_state": self.random_state,
        }


class TrialSummary(BaseModel):
    """Summary of a single hyperparameter trial's grouped cross-validation performance."""

    trial_id: int = Field(description="Sequential trial index")
    hyperparameters: dict[str, Any] = Field(description="Tested hyperparameter set")
    accuracy: float = Field(description="Out-of-fold accuracy")
    f1_macro: float = Field(description="Out-of-fold Macro F1 (selection metric)")
    precision_macro: float = Field(description="Out-of-fold Macro precision")
    recall_macro: float = Field(description="Out-of-fold Macro recall")
    elapsed_seconds: float = Field(description="Evaluation time in seconds")


class BaselineVsTunedComparison(BaseModel):
    """Side-by-side comparison between baseline and tuned models on training CV."""

    baseline_f1_macro: float = Field(description="Baseline out-of-fold Macro F1")
    tuned_f1_macro: float = Field(description="Tuned out-of-fold Macro F1")
    f1_macro_delta: float = Field(description="Tuned minus Baseline Macro F1")
    baseline_accuracy: float = Field(description="Baseline out-of-fold accuracy")
    tuned_accuracy: float = Field(description="Tuned out-of-fold accuracy")
    accuracy_delta: float = Field(description="Tuned minus Baseline accuracy")
    baseline_tree_depth: int | None = Field(default=None, description="Baseline tree depth")
    tuned_tree_depth: int = Field(description="Tuned tree depth")
    baseline_node_count: int | None = Field(default=None, description="Baseline node count")
    tuned_node_count: int = Field(description="Tuned node count")
    is_f1_improved: bool = Field(description="True if tuned Macro F1 strictly exceeds baseline")


class TunedDecisionTreeMetadata(BaseModel):
    """Metadata persisted alongside the tuned Decision Tree model artifact."""

    model_family: str = Field(default=MODEL_FAMILY)
    model_variant: str = Field(default=MODEL_VARIANT)
    feature_schema_version: str = Field(default=FEATURE_SCHEMA_VERSION)
    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    n_features: int = Field(default=len(FEATURE_NAMES))
    random_seed: int = Field(default=RANDOM_SEED)
    search_strategy: str = Field(
        default="domain_grouped_stratified_search",
        description="Search and cross-validation methodology",
    )
    best_hyperparameters: dict[str, Any] = Field(
        description="Optimal hyperparameters selected by Macro F1"
    )
    tree_depth: int = Field(description="Max depth of the final fitted tuned tree")
    node_count: int = Field(description="Total node count of the final fitted tuned tree")
    feature_importances: dict[str, float] = Field(
        default_factory=dict, description="Feature importances of tuned model"
    )
    train_metrics: ClassificationMetrics = Field(
        description="Fit metrics evaluated on full training set"
    )
    cv_metrics: ClassificationMetrics = Field(
        description="Out-of-fold domain-grouped cross-validation metrics of best model"
    )
    baseline_comparison: BaselineVsTunedComparison | None = Field(
        default=None, description="Direct comparative delta against baseline model"
    )
    trials_count: int = Field(description="Total candidate configurations evaluated")
    all_trials_summary: list[TrialSummary] = Field(
        default_factory=list, description="Performance records for all evaluated trials"
    )
    train_samples_count: int = Field(description="Total training records used")
    train_domains_count: int = Field(description="Total distinct domains in training set")
    timestamp_utc: str = Field(description="ISO-8601 UTC creation timestamp")


def get_default_tuning_grid() -> list[dict[str, Any]]:
    """Return canonical hyperparameter configurations covering all 5 dimensions.

    Investigates:
    1. criterion: 'gini' vs. 'entropy'
    2. max_depth: unconstrained vs. bounded [10, 15, 20]
    3. min_samples_split: [2, 10, 50]
    4. min_samples_leaf: [1, 5, 20]
    5. ccp_alpha: [0.0, 0.0001, 0.0005, 0.001]
    """
    return [
        # Baseline reference configuration (unpruned Gini)
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        # Dimension 4: Criterion hypothesis (Entropy vs. Gini unconstrained)
        {
            "criterion": "entropy",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        # Dimension 1: Max depth constraints (Gini)
        {
            "criterion": "gini",
            "max_depth": 10,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "gini",
            "max_depth": 15,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "gini",
            "max_depth": 20,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        # Dimension 1: Max depth constraints (Entropy)
        {
            "criterion": "entropy",
            "max_depth": 10,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "entropy",
            "max_depth": 15,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "entropy",
            "max_depth": 20,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        # Dimension 3: Leaf regularization (smoothing leaf boundaries)
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 5,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 20,
            "ccp_alpha": 0.0,
        },
        # Dimension 2: Split regularization (preventing micro-splits)
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 10,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 50,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
        },
        # Multi-parameter regularization (depth + split + leaf)
        {
            "criterion": "gini",
            "max_depth": 15,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "ccp_alpha": 0.0,
        },
        {
            "criterion": "entropy",
            "max_depth": 15,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "ccp_alpha": 0.0,
        },
        # Dimension 5: Cost-complexity pruning (ccp_alpha)
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0001,
        },
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0005,
        },
        {
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0010,
        },
    ]


def _fit_predict_single_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    val_idx: np.ndarray,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Train on fold training set and predict on validation fold."""
    clf = DecisionTreeClassifier(**params)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return val_idx, preds


def evaluate_decision_tree_candidate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    hyperparams: DecisionTreeHyperparameters | dict[str, Any],
    n_splits: int = 5,
    random_seed: int = RANDOM_SEED,
    n_jobs: int = -1,
) -> tuple[ClassificationMetrics, float]:
    """Evaluate a single hyperparameter configuration via domain-grouped cross-validation.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (N, 9).
    y : np.ndarray
        Target labels of shape (N,).
    groups : np.ndarray
        Domain group identifiers of shape (N,).
    hyperparams : DecisionTreeHyperparameters or dict
        Hyperparameters for DecisionTreeClassifier.
    n_splits : int, default=5
        Number of grouped folds.
    random_seed : int, default=42
        Reproducibility seed.
    n_jobs : int, default=-1
        Parallel workers for fold execution.

    Returns
    -------
    tuple[ClassificationMetrics, float]
        Out-of-fold metrics and elapsed duration in seconds.
    """
    if len(X) != len(y) or len(X) != len(groups):
        raise ValueError(
            f"Shape mismatch: X ({len(X)}), y ({len(y)}), groups ({len(groups)})"
        )
    if len(X) == 0:
        raise ValueError("Input data cannot be empty.")
    if len(np.unique(y)) < 2:
        raise ValueError("Target y must contain at least two classes.")

    unique_groups = set(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Unique groups ({len(unique_groups)}) must be >= n_splits ({n_splits})."
        )

    if isinstance(hyperparams, dict):
        validated_params = DecisionTreeHyperparameters(**hyperparams)
    else:
        validated_params = hyperparams

    sklearn_params = validated_params.to_sklearn_params()
    sklearn_params["random_state"] = random_seed

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(sgkf.split(X, y, groups))

    t0 = time.perf_counter()
    # Execute folds concurrently across available CPU cores
    fold_workers = min(n_splits, n_jobs if n_jobs > 0 else 16)
    fold_results = Parallel(n_jobs=fold_workers)(
        delayed(_fit_predict_single_fold)(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            val_idx,
            sklearn_params,
        )
        for train_idx, val_idx in folds
    )
    elapsed = time.perf_counter() - t0

    oof_predictions = np.zeros(len(y), dtype=np.int64)
    for val_idx, preds in fold_results:
        oof_predictions[val_idx] = preds

    cv_metrics = compute_classification_metrics(y, oof_predictions)
    return cv_metrics, elapsed


def tune_decision_tree(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    param_grid: list[dict[str, Any]] | None = None,
    n_splits: int = 5,
    random_seed: int = RANDOM_SEED,
    baseline_metadata: DecisionTreeMetadata | None = None,
    verbose: bool = True,
) -> tuple[DecisionTreeClassifier, TunedDecisionTreeMetadata]:
    """Execute systematic domain-grouped hyperparameter search and return tuned model.

    Parameters
    ----------
    X : np.ndarray
        (N, 9) feature matrix in canonical schema order.
    y : np.ndarray
        (N,) binary target array.
    groups : np.ndarray
        (N,) domain string array for group-aware partitioning.
    param_grid : list[dict[str, Any]], optional
        Candidate parameter configurations. Defaults to `get_default_tuning_grid()`.
    n_splits : int, default=5
        Number of StratifiedGroupKFold folds.
    random_seed : int, default=42
        Reproducibility seed.
    baseline_metadata : DecisionTreeMetadata, optional
        Loaded Phase 6 baseline metadata for comparative diffing.
    verbose : bool, default=True
        Whether to print trial progress during search.

    Returns
    -------
    tuple[DecisionTreeClassifier, TunedDecisionTreeMetadata]
        Fitted best DecisionTreeClassifier and detailed tuning metadata.
    """
    candidates = param_grid if param_grid is not None else get_default_tuning_grid()
    if not candidates:
        raise ValueError("param_grid cannot be empty.")

    trials_summary: list[TrialSummary] = []
    best_f1_macro = -1.0
    best_metrics: ClassificationMetrics | None = None
    best_params_obj: DecisionTreeHyperparameters | None = None

    if verbose:
        print(f"Beginning hyperparameter tuning across {len(candidates)} configurations...")

    for idx, raw_params in enumerate(candidates):
        params_obj = DecisionTreeHyperparameters(**raw_params)
        metrics, duration = evaluate_decision_tree_candidate(
            X=X,
            y=y,
            groups=groups,
            hyperparams=params_obj,
            n_splits=n_splits,
            random_seed=random_seed,
        )

        trial = TrialSummary(
            trial_id=idx + 1,
            hyperparameters=params_obj.to_sklearn_params(),
            accuracy=metrics.accuracy,
            f1_macro=metrics.f1_macro,
            precision_macro=metrics.precision_macro,
            recall_macro=metrics.recall_macro,
            elapsed_seconds=round(duration, 2),
        )
        trials_summary.append(trial)

        if verbose:
            print(
                f"  Trial {trial.trial_id:02d}/{len(candidates):02d} | "
                f"Macro F1: {metrics.f1_macro:.4f} | "
                f"Acc: {metrics.accuracy:.4f} | "
                f"Time: {duration:.2f}s | "
                f"Params: {params_obj.model_dump(exclude={'random_state'})}"
            )

        # Primary selection: Macro F1. Tie-breaker: Accuracy.
        if (metrics.f1_macro > best_f1_macro) or (
            abs(metrics.f1_macro - best_f1_macro) < 1e-9
            and (best_metrics is not None and metrics.accuracy > best_metrics.accuracy)
        ):
            best_f1_macro = metrics.f1_macro
            best_metrics = metrics
            best_params_obj = params_obj

    assert best_params_obj is not None and best_metrics is not None

    # Fit final winning model on the full training set
    winning_sklearn_params = best_params_obj.to_sklearn_params()
    winning_sklearn_params["random_state"] = random_seed
    tuned_model = DecisionTreeClassifier(**winning_sklearn_params)
    tuned_model.fit(X, y)

    train_preds = tuned_model.predict(X)
    train_metrics = compute_classification_metrics(y, train_preds)
    importances = extract_feature_importances(tuned_model)

    tree_depth = int(tuned_model.get_depth())
    node_count = int(tuned_model.tree_.node_count)

    # Compute comparative delta against baseline if provided
    comparison: BaselineVsTunedComparison | None = None
    if baseline_metadata is not None:
        f1_delta = round(best_metrics.f1_macro - baseline_metadata.cv_metrics.f1_macro, 4)
        acc_delta = round(best_metrics.accuracy - baseline_metadata.cv_metrics.accuracy, 4)
        comparison = BaselineVsTunedComparison(
            baseline_f1_macro=baseline_metadata.cv_metrics.f1_macro,
            tuned_f1_macro=best_metrics.f1_macro,
            f1_macro_delta=f1_delta,
            baseline_accuracy=baseline_metadata.cv_metrics.accuracy,
            tuned_accuracy=best_metrics.accuracy,
            accuracy_delta=acc_delta,
            baseline_tree_depth=baseline_metadata.tree_depth,
            tuned_tree_depth=tree_depth,
            baseline_node_count=baseline_metadata.node_count,
            tuned_node_count=node_count,
            is_f1_improved=bool(f1_delta > 0.0),
        )

    metadata = TunedDecisionTreeMetadata(
        random_seed=random_seed,
        best_hyperparameters=winning_sklearn_params,
        tree_depth=tree_depth,
        node_count=node_count,
        feature_importances=importances,
        train_metrics=train_metrics,
        cv_metrics=best_metrics,
        baseline_comparison=comparison,
        trials_count=len(candidates),
        all_trials_summary=trials_summary,
        train_samples_count=len(y),
        train_domains_count=len(set(groups)),
        timestamp_utc=datetime.now(UTC).isoformat(),
    )

    return tuned_model, metadata


def save_tuned_decision_tree_artifacts(
    model: DecisionTreeClassifier,
    metadata: TunedDecisionTreeMetadata,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Atomically persist tuned model and associated tuning metadata with separate filenames."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR

    m_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    model_path = m_dir / "decision_tree_tuned.joblib"
    metadata_path = meta_dir / "decision_tree_tuned_metadata.json"

    # Save model binary
    joblib.dump(model, model_path)

    # Save metadata JSON
    metadata_path.write_text(
        json.dumps(metadata.model_dump(), indent=2),
        encoding="utf-8",
    )
    return model_path, metadata_path


def load_tuned_decision_tree_artifacts(
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
) -> tuple[DecisionTreeClassifier, TunedDecisionTreeMetadata]:
    """Load tuned model binary and validate against tuned metadata schema."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    meta_dir = Path(metadata_dir) if metadata_dir else METADATA_DIR

    model_path = m_dir / "decision_tree_tuned.joblib"
    metadata_path = meta_dir / "decision_tree_tuned_metadata.json"

    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Tuned artifact files missing: {model_path} or {metadata_path}"
        )

    meta_raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta = TunedDecisionTreeMetadata(**meta_raw)

    if meta.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Feature schema mismatch: expected {FEATURE_SCHEMA_VERSION}, "
            f"got {meta.feature_schema_version}."
        )

    if meta.model_variant != MODEL_VARIANT:
        raise ValueError(
            f"Model variant mismatch: expected '{MODEL_VARIANT}', got '{meta.model_variant}'."
        )

    model = joblib.load(model_path)
    if not isinstance(model, DecisionTreeClassifier):
        raise TypeError(f"Loaded artifact is not a DecisionTreeClassifier: {type(model)}.")

    return model, meta


def run_decision_tree_tuning_pipeline(
    records: list[dict[str, Any]],
    param_grid: list[dict[str, Any]] | None = None,
    random_seed: int = RANDOM_SEED,
    n_cv_splits: int = 5,
    save_artifacts: bool = False,
    models_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    verbose: bool = True,
) -> tuple[DecisionTreeClassifier, TunedDecisionTreeMetadata]:
    """Execute end-to-end Decision Tree tuning pipeline strictly on training records."""
    X, y, groups = prepare_features_and_targets(records)

    # Attempt to load baseline metadata to enable direct comparative diff
    baseline_meta: DecisionTreeMetadata | None = None
    try:
        _, baseline_meta = load_decision_tree_artifacts(
            models_dir=models_dir, metadata_dir=metadata_dir
        )
    except Exception:
        baseline_meta = None

    model, metadata = tune_decision_tree(
        X=X,
        y=y,
        groups=groups,
        param_grid=param_grid,
        n_splits=n_cv_splits,
        random_seed=random_seed,
        baseline_metadata=baseline_meta,
        verbose=verbose,
    )

    if save_artifacts:
        save_tuned_decision_tree_artifacts(
            model, metadata, models_dir=models_dir, metadata_dir=metadata_dir
        )

    return model, metadata
