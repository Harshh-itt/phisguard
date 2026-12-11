"""Phase 8 execution script: Train and evaluate baseline Artificial Neural Network (ANN).

Trains strictly on data/processed/train.csv using only approved static URL features.
Preprocessing (StandardScaler) is strictly fitted on training partitions to prevent data leakage.
The held-out test set (data/processed/test.csv) remains sealed and untouched.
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
from src.models.ann import (
    load_ann_artifacts,
    run_ann_training_pipeline,
)
from src.models.decision_tree import prepare_features_and_targets


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found for checksum verification: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Execute ANN baseline model training, cross-validation, and persistence."""
    print("=" * 70)
    print("PHISHGUARD — PHASE 8: ARTIFICIAL NEURAL NETWORK (ANN) BASELINE MODEL")
    print("=" * 70)

    # 1. Snapshot baseline Decision Tree artifact hashes to guarantee zero mutation
    dt_model_path = Path(MODELS_DIR) / "decision_tree_baseline.joblib"
    dt_meta_path = Path(METADATA_DIR) / "decision_tree_baseline_metadata.json"

    dt_model_hash_before = _file_sha256(dt_model_path)
    dt_meta_hash_before = _file_sha256(dt_meta_path)

    print(f"Loading training partition strictly from: {TRAIN_DATASET_FILE}")
    if not TRAIN_DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {TRAIN_DATASET_FILE}. "
            "Please run scripts/05_split_dataset.py first."
        )

    t0 = time.perf_counter()
    required_columns = ("URL", "Domain", "label")
    records: list[dict[str, str]] = []
    with open(TRAIN_DATASET_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(
                f"Training dataset CSV at {TRAIN_DATASET_FILE} is empty or missing a header row."
            )
        missing_columns = [col for col in required_columns if col not in reader.fieldnames]
        if missing_columns:
            raise ValueError(
                f"Training dataset CSV at {TRAIN_DATASET_FILE} is missing required columns: "
                f"{missing_columns}. Found columns: {reader.fieldnames}"
            )
        for row_num, row in enumerate(reader, start=2):
            for col in required_columns:
                val = row.get(col)
                if val is None or not val.strip():
                    raise ValueError(
                        f"Row {row_num} in {TRAIN_DATASET_FILE} has missing or empty value "
                        f"for required column '{col}'."
                    )
            records.append({
                "URL": row["URL"],
                "Domain": row["Domain"],
                "label": row["label"],
            })
    if not records:
        raise ValueError(f"Training dataset CSV at {TRAIN_DATASET_FILE} contains no data rows.")
    load_duration = time.perf_counter() - t0
    domain_count = len(set(r["Domain"] for r in records))
    print(
        f"Loaded {len(records):,} records across {domain_count:,} domains "
        f"in {load_duration:.2f}s.\n"
    )

    # 2. Run ANN training pipeline (fold-safe CV + full training set fit)
    print("=" * 70)
    print("RUNNING 5-FOLD DOMAIN-GROUPED CROSS-VALIDATION (FOLD-SAFE SCALING)...")
    print("=" * 70)
    t1 = time.perf_counter()
    model, scaler, metadata = run_ann_training_pipeline(
        records=records,
        random_seed=RANDOM_SEED,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=MODELS_DIR,
        metadata_dir=METADATA_DIR,
        preprocessors_dir=PREPROCESSORS_DIR,
    )
    training_duration = time.perf_counter() - t1
    print(f"ANN training and cross-validation completed in {training_duration:.2f}s.")

    # 3. Model Architecture & Training Dynamics Summary
    print("\n" + "=" * 70)
    print("ANN ARCHITECTURE & COMPLEXITY")
    print("=" * 70)
    arch = metadata.architecture
    print("Model Class:             MLPClassifier (sklearn.neural_network)")
    print(f"Input Feature Count:     {arch['input_features']}")
    print(f"Hidden Layers Topology:  {tuple(arch['hidden_layer_sizes'])}")
    print(f"Total Parameters:        {arch['total_trainable_parameters']} trainable weights/biases")
    print(f"Activation Function:     {arch['activation']}")
    print(f"Optimization Solver:     {arch['solver']}")
    print(f"Training Iterations:     {metadata.training_summary['n_iter']}")
    print(f"Final Optimization Loss: {metadata.training_summary['final_loss']:.6f}")

    loss_curve = metadata.training_summary["loss_curve"]
    print(f"Loss Progression (First 5): {loss_curve[:5]}")
    print(f"Loss Progression (Last 5):  {loss_curve[-5:]}")

    # 4. Out-of-fold Cross-Validation Report
    print("\n" + "=" * 70)
    print("OUT-OF-FOLD DOMAIN-GROUPED CROSS-VALIDATION (UNSEEN-DOMAIN GENERALIZATION)")
    print("=" * 70)
    print(format_classification_report(metadata.cv_metrics))

    # 5. Full Training Fit Performance
    print("\n" + "=" * 70)
    print("FULL TRAINING FIT PERFORMANCE (CAPACITY & CONVERGENCE ASSESSMENT)")
    print("=" * 70)
    print(format_classification_report(metadata.train_metrics))

    # 6. Verify reload integrity
    loaded_model, loaded_scaler, loaded_meta = load_ann_artifacts(
        models_dir=MODELS_DIR,
        metadata_dir=METADATA_DIR,
        preprocessors_dir=PREPROCESSORS_DIR,
    )
    if loaded_model.n_iter_ != model.n_iter_:
        raise RuntimeError(
            f"Reloaded ANN model n_iter_ mismatch: expected {model.n_iter_}, "
            f"got {loaded_model.n_iter_}."
        )
    if loaded_scaler.n_features_in_ != scaler.n_features_in_:
        raise RuntimeError(
            f"Reloaded ANN scaler n_features_in_ mismatch: expected {scaler.n_features_in_}, "
            f"got {loaded_scaler.n_features_in_}."
        )
    if loaded_meta.architecture != metadata.architecture:
        raise RuntimeError(
            "Reloaded ANN metadata architecture does not match the trained model metadata."
        )

    sample_records = records[:min(10, len(records))]
    X_sample, _, _ = prepare_features_and_targets(sample_records)
    orig_preds = model.predict(scaler.transform(X_sample))
    reloaded_preds = loaded_model.predict(loaded_scaler.transform(X_sample))
    if not np.array_equal(orig_preds, reloaded_preds):
        raise RuntimeError(
            "Reloaded ANN model and scaler predictions do not match the original model and scaler "
            "on the training sample."
        )

    # 7. Verify baseline Decision Tree immutability
    dt_model_hash_after = _file_sha256(dt_model_path)
    dt_meta_hash_after = _file_sha256(dt_meta_path)
    if dt_model_hash_before != dt_model_hash_after:
        raise RuntimeError(
            f"Baseline DT model was mutated! Expected SHA-256 {dt_model_hash_before}, "
            f"got {dt_model_hash_after}."
        )
    if dt_meta_hash_before != dt_meta_hash_after:
        raise RuntimeError(
            f"Baseline DT metadata was mutated! Expected SHA-256 {dt_meta_hash_before}, "
            f"got {dt_meta_hash_after}."
        )

    print("\n" + "=" * 70)
    print("PERSISTED ARTIFACTS VERIFICATION")
    print("=" * 70)
    print(f"ANN Model Binary:     {Path(MODELS_DIR) / 'ann_baseline.joblib'}")
    print(f"ANN Metadata JSON:    {Path(METADATA_DIR) / 'ann_baseline_metadata.json'}")
    print(f"ANN Scaler Binary:    {Path(PREPROCESSORS_DIR) / 'ann_scaler.joblib'}")
    print(f"ANN Scaler Metadata:  {Path(PREPROCESSORS_DIR) / 'ann_scaler_metadata.json'}")
    print(f"Baseline DT Intact:   Verified SHA-256 match ({dt_model_hash_after[:12]}...)")
    print("Test Set Status:      SEALED and UNTOUCHED (0 queries made to test.csv)")
    print("=" * 70)


if __name__ == "__main__":
    main()
