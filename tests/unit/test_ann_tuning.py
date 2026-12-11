"""Unit tests for Phase 9 Artificial Neural Network (ANN) hyperparameter tuning."""

from pathlib import Path
from typing import Any

from src.models.ann_tuning import (
    DEFAULT_ANN_TUNING_CANDIDATES,
    ANNTunedMetadata,
    load_tuned_ann_artifacts,
    run_ann_tuning_pipeline,
)
from src.models.decision_tree import prepare_features_and_targets


def _mock_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(6):
        records.append({
            "URL": f"https://legit-example-{i}.com/home",
            "Domain": f"legit-example-{i}.com",
            "label": "1",
        })
        records.append({
            "URL": f"https://legit-example-{i}.com/docs/page",
            "Domain": f"legit-example-{i}.com",
            "label": "1",
        })
    for i in range(6):
        records.append({
            "URL": f"http://phish-alert-{i}.xyz/login?id={i}999",
            "Domain": f"phish-alert-{i}.xyz",
            "label": "0",
        })
        records.append({
            "URL": f"http://192.168.1.{i + 10}/verify/account",
            "Domain": f"192.168.1.{i + 10}",
            "label": "0",
        })
    return records


def test_default_ann_tuning_candidates_match_spec() -> None:
    """Verify the 4 mandated ANN hyperparameter candidates."""
    assert len(DEFAULT_ANN_TUNING_CANDIDATES) == 4
    expected = [
        ((16,), 0.0001, 0.001, 50),
        ((32,), 0.0001, 0.001, 50),
        ((32, 16), 0.0001, 0.001, 50),
        ((32,), 0.001, 0.001, 50),
    ]
    actual = [
        (
            tuple(c["hidden_layer_sizes"]),
            c["alpha"],
            c["learning_rate_init"],
            c["max_iter"],
        )
        for c in DEFAULT_ANN_TUNING_CANDIDATES
    ]
    assert actual == expected


def test_run_ann_tuning_pipeline_and_reload(tmp_path: Path) -> None:
    """Verify ANN tuning selects best Macro F1, persists separately, and reloads."""
    records = _mock_records()
    models_dir = tmp_path / "models"
    meta_dir = tmp_path / "metadata"
    prep_dir = tmp_path / "preprocessors"

    # Place a sentinel baseline file to ensure it is never overwritten
    models_dir.mkdir(parents=True)
    baseline_sentinel = models_dir / "ann_baseline.joblib"
    baseline_sentinel.write_bytes(b"baseline-sentinel")

    candidates = [
        {
            "candidate_id": "cand_small",
            "hidden_layer_sizes": (8,),
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": 5,
        },
        {
            "candidate_id": "cand_med",
            "hidden_layer_sizes": (16,),
            "alpha": 0.001,
            "learning_rate_init": 0.001,
            "max_iter": 5,
        },
    ]

    model, scaler, meta = run_ann_tuning_pipeline(
        records=records,
        candidates=candidates,
        random_seed=42,
        n_cv_splits=3,
        n_jobs=1,
        save_artifacts=True,
        models_dir=models_dir,
        metadata_dir=meta_dir,
        preprocessors_dir=prep_dir,
    )

    assert isinstance(meta, ANNTunedMetadata)
    assert len(meta.candidate_results) == 2
    assert meta.selected_candidate_id in {"cand_small", "cand_med"}
    # With max_iter=5, ConvergenceWarnings should be captured
    assert sum(r.convergence_warnings_count for r in meta.candidate_results) > 0
    assert baseline_sentinel.read_bytes() == b"baseline-sentinel"

    loaded_model, loaded_scaler, loaded_meta = load_tuned_ann_artifacts(
        models_dir=models_dir,
        metadata_dir=meta_dir,
        preprocessors_dir=prep_dir,
    )
    assert loaded_meta.selected_candidate_id == meta.selected_candidate_id

    X, _, _ = prepare_features_and_targets(records[:6])
    assert (
        model.predict(scaler.transform(X)).tolist()
        == loaded_model.predict(loaded_scaler.transform(X)).tolist()
    )

