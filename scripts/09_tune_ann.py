"""Phase 9 execution script: Hyperparameter tuning for Artificial Neural Network (ANN).

Evaluates the 4 candidate MLPClassifier configurations using 5-fold domain-grouped
StratifiedGroupKFold CV strictly on data/processed/train.csv with fold-safe
StandardScaler preprocessing. The held-out test set remains untouched.
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path

import numpy as np

from src.config import (
    METADATA_DIR,
    MODELS_DIR,
    PREPROCESSORS_DIR,
    RANDOM_SEED,
    TRAIN_DATASET_FILE,
)
from src.evaluation.metrics import format_classification_report
from src.models.ann_tuning import (
    load_tuned_ann_artifacts,
    run_ann_tuning_pipeline,
)
from src.models.decision_tree import prepare_features_and_targets


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found for checksum verification: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_validated_train_records(csv_path: Path) -> list[dict[str, str]]:
    """Load and validate required columns and values from a dataset CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {csv_path}. "
            "Please run scripts/05_split_dataset.py first."
        )

    required_columns = ("URL", "Domain", "label")
    records: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(
                f"Training dataset CSV at {csv_path} is empty or missing a header row."
            )
        missing_columns = [col for col in required_columns if col not in reader.fieldnames]
        if missing_columns:
            raise ValueError(
                f"Training dataset CSV at {csv_path} is missing required columns: "
                f"{missing_columns}. Found columns: {reader.fieldnames}"
            )
        for row_num, row in enumerate(reader, start=2):
            for col in required_columns:
                val = row.get(col)
                if val is None or not val.strip():
                    raise ValueError(
                        f"Row {row_num} in {csv_path} has missing or empty value "
                        f"for required column '{col}'."
                    )
            records.append({
                "URL": row["URL"],
                "Domain": row["Domain"],
                "label": row["label"],
            })

    if not records:
        raise ValueError(f"Training dataset CSV at {csv_path} contains no data rows.")
    return records


def main() -> None:
    """Execute Phase 9 ANN hyperparameter tuning, refit, and artifact verification."""
    print("=" * 70)
    print("PHISHGUARD — PHASE 9: ANN HYPERPARAMETER TUNING")
    print("=" * 70)

    protected_paths = [
        Path(MODELS_DIR) / "decision_tree_baseline.joblib",
        Path(METADATA_DIR) / "decision_tree_baseline_metadata.json",
        Path(MODELS_DIR) / "decision_tree_tuned.joblib",
        Path(METADATA_DIR) / "decision_tree_tuned_metadata.json",
        Path(MODELS_DIR) / "ann_baseline.joblib",
        Path(METADATA_DIR) / "ann_baseline_metadata.json",
        Path(PREPROCESSORS_DIR) / "ann_scaler.joblib",
        Path(PREPROCESSORS_DIR) / "ann_scaler_metadata.json",
    ]
    hashes_before = {p: _file_sha256(p) for p in protected_paths}

    t0 = time.perf_counter()
    records = _load_validated_train_records(TRAIN_DATASET_FILE)
    load_duration = time.perf_counter() - t0
    domain_count = len({r["Domain"] for r in records})
    print(
        f"Loaded {len(records):,} training records across {domain_count:,} domains "
        f"in {load_duration:.2f}s.\n"
    )

    print("Running 5-fold domain-grouped CV across 4 ANN candidates...")
    t1 = time.perf_counter()
    model, scaler, metadata = run_ann_tuning_pipeline(
        records=records,
        random_seed=RANDOM_SEED,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=MODELS_DIR,
        metadata_dir=METADATA_DIR,
        preprocessors_dir=PREPROCESSORS_DIR,
    )
    tuning_duration = time.perf_counter() - t1
    print(f"ANN tuning and final refit completed in {tuning_duration:.2f}s.\n")

    print("=" * 70)
    print("CANDIDATE CROSS-VALIDATION RESULTS")
    print("=" * 70)
    if metadata.baseline_cv_f1_macro is not None:
        print(f"Phase 8 ANN Baseline Reference CV Macro F1: {metadata.baseline_cv_f1_macro:.4f}\n")

    for res in metadata.candidate_results:
        hp = res.hyperparameters
        phish_recall = res.cv_metrics.per_class["phishing"].recall
        print(
            f"{res.candidate_id:<32} | layers={str(tuple(hp['hidden_layer_sizes'])):<8} "
            f"| alpha={hp['alpha']:<6} | Macro F1={res.cv_metrics.f1_macro:.4f} "
            f"| Phish Recall={phish_recall:.4f} | ConvWarn={res.convergence_warnings_count} "
            f"| {res.cv_duration_seconds:.1f}s"
        )

    print("\n" + "=" * 70)
    print(f"SELECTED BEST CANDIDATE: {metadata.selected_candidate_id}")
    print("=" * 70)
    print(f"Selected Hyperparameters: {metadata.selected_hyperparameters}")
    print(f"Final Refit Iterations:   {metadata.training_summary['n_iter']}")
    print(f"Final Refit Loss:         {metadata.training_summary['final_loss']:.6f}")
    print(
        f"Final Refit ConvWarnings: {len(metadata.final_refit_convergence_warnings)}"
    )
    print("\n--- Out-of-Fold CV Report (Unseen-Domain Generalization) ---")
    print(format_classification_report(metadata.cv_metrics))
    print("\n--- Full Training Fit Report ---")
    print(format_classification_report(metadata.train_metrics))

    loaded_model, loaded_scaler, loaded_meta = load_tuned_ann_artifacts(
        models_dir=MODELS_DIR,
        metadata_dir=METADATA_DIR,
        preprocessors_dir=PREPROCESSORS_DIR,
    )
    if loaded_model.n_iter_ != model.n_iter_:
        raise RuntimeError(
            f"Reloaded tuned ANN n_iter_ mismatch: expected {model.n_iter_}, "
            f"got {loaded_model.n_iter_}."
        )
    if loaded_scaler.n_features_in_ != scaler.n_features_in_:
        raise RuntimeError(
            f"Reloaded tuned ANN scaler n_features_in_ mismatch: "
            f"expected {scaler.n_features_in_}, got {loaded_scaler.n_features_in_}."
        )
    if loaded_meta.selected_candidate_id != metadata.selected_candidate_id:
        raise RuntimeError("Reloaded tuned ANN metadata candidate ID mismatch.")

    sample_records = records[:min(10, len(records))]
    X_sample, _, _ = prepare_features_and_targets(sample_records)
    orig_preds = model.predict(scaler.transform(X_sample))
    reloaded_preds = loaded_model.predict(loaded_scaler.transform(X_sample))
    if not np.array_equal(orig_preds, reloaded_preds):
        raise RuntimeError(
            "Reloaded tuned ANN predictions do not match original model predictions."
        )

    for p, before_hash in hashes_before.items():
        after_hash = _file_sha256(p)
        if after_hash != before_hash:
            raise RuntimeError(
                f"Protected artifact {p} was mutated! Expected {before_hash}, got {after_hash}."
            )

    print("\n" + "=" * 70)
    print("PERSISTED TUNED ANN ARTIFACTS VERIFIED")
    print("=" * 70)
    print(f"Tuned ANN Model:   {Path(MODELS_DIR) / 'ann_tuned.joblib'}")
    print(f"Tuned ANN Meta:    {Path(METADATA_DIR) / 'ann_tuned_metadata.json'}")
    print(f"Tuned ANN Scaler:  {Path(PREPROCESSORS_DIR) / 'ann_tuned_scaler.joblib'}")
    print("Protected Phase 6/7/8 artifacts: VERIFIED UNCHANGED")
    print("Test Set Status: SEALED and UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":
    main()

