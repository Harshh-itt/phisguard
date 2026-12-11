"""Phase 7 execution script: Systematic Decision Tree Hyperparameter Tuning.

Executes domain-grouped StratifiedGroupKFold cross-validation strictly on
data/processed/train.csv across 5 key hyperparameter dimensions:
1. criterion (Gini vs. Entropy)
2. max_depth (regularization vs. capacity)
3. min_samples_split (micro-split prevention)
4. min_samples_leaf (leaf boundary smoothing)
5. ccp_alpha (cost-complexity pruning)

The holdout test set (data/processed/test.csv) remains sealed and untouched.
Phase 6 baseline artifacts remain strictly preserved.
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path

from src.config import (
    METADATA_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    TRAIN_DATASET_FILE,
)
from src.evaluation.metrics import format_classification_report
from src.models.decision_tree_tuning import (
    load_tuned_decision_tree_artifacts,
    run_decision_tree_tuning_pipeline,
)


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found for checksum verification: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Execute Decision Tree hyperparameter tuning and model persistence."""
    print("=" * 70)
    print("PHISHGUARD — PHASE 7: DECISION TREE HYPERPARAMETER TUNING")
    print("=" * 70)

    # 1. Verify baseline artifacts exist and snapshot hashes to guarantee zero mutation
    baseline_model_path = Path(MODELS_DIR) / "decision_tree_baseline.joblib"
    baseline_meta_path = Path(METADATA_DIR) / "decision_tree_baseline_metadata.json"

    if not baseline_model_path.exists():
        raise FileNotFoundError(
            f"Baseline model artifact not found at {baseline_model_path}. "
            "Please run scripts/06_train_decision_tree_baseline.py first."
        )
    if not baseline_meta_path.exists():
        raise FileNotFoundError(
            f"Baseline metadata artifact not found at {baseline_meta_path}. "
            "Please run scripts/06_train_decision_tree_baseline.py first."
        )

    baseline_model_hash_before = _file_sha256(baseline_model_path)
    baseline_meta_hash_before = _file_sha256(baseline_meta_path)

    print(f"Loading training partition strictly from: {TRAIN_DATASET_FILE}")
    if not TRAIN_DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {TRAIN_DATASET_FILE}. "
            "Please run scripts/05_split_dataset.py first."
        )

    t0 = time.perf_counter()
    records: list[dict[str, str]] = []
    with open(TRAIN_DATASET_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "URL": row["URL"],
                "Domain": row["Domain"],
                "label": row["label"],
            })
    load_duration = time.perf_counter() - t0
    domain_count = len(set(r["Domain"] for r in records))
    print(
        f"Loaded {len(records):,} records across {domain_count:,} domains "
        f"in {load_duration:.2f}s.\n"
    )

    # 2. Run systematic tuning pipeline
    print("=" * 70)
    print("EXPLORING HYPERPARAMETER SPACE WITH DOMAIN-GROUPED 5-FOLD CV")
    print("=" * 70)
    t1 = time.perf_counter()
    tuned_model, metadata = run_decision_tree_tuning_pipeline(
        records=records,
        random_seed=RANDOM_SEED,
        n_cv_splits=5,
        save_artifacts=True,
        models_dir=MODELS_DIR,
        metadata_dir=METADATA_DIR,
        verbose=True,
    )
    tuning_duration = time.perf_counter() - t1
    print(f"\nTuning and final model fitting completed in {tuning_duration:.2f}s.")

    # 3. Print Results Summary
    print("\n" + "=" * 70)
    print("OPTIMAL HYPERPARAMETERS (SELECTED BY OUT-OF-FOLD MACRO F1)")
    print("=" * 70)
    for param_name, param_val in metadata.best_hyperparameters.items():
        print(f"  {param_name:<24} : {param_val}")

    print("\n" + "=" * 70)
    print("MODEL COMPLEXITY & STRUCTURAL METRICS")
    print("=" * 70)
    print(f"Tree Max Depth:           {metadata.tree_depth}")
    print(f"Total Nodes:              {metadata.node_count:,}")
    print(f"Training Samples:         {metadata.train_samples_count:,}")
    print(f"Training Domains:         {metadata.train_domains_count:,}")

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCES (TUNED MODEL)")
    print("=" * 70)
    sorted_importances = sorted(
        metadata.feature_importances.items(), key=lambda kv: kv[1], reverse=True
    )
    for feat, imp in sorted_importances:
        print(f"  {feat:<22} : {imp:.4f} ({imp * 100:.1f}%)")

    print("\n" + "=" * 70)
    print("TUNED MODEL OUT-OF-FOLD GROUPED CV PERFORMANCE")
    print("=" * 70)
    print(format_classification_report(metadata.cv_metrics))

    if metadata.baseline_comparison:
        comp = metadata.baseline_comparison
        print("\n" + "=" * 70)
        print("BASELINE VS. TUNED DOMAIN-GROUPED CV COMPARISON")
        print("=" * 70)
        print(f"{'Metric':<22} | {'Baseline':<12} | {'Tuned':<12} | {'Delta':<10}")
        print("-" * 62)
        print(
            f"{'Macro F1':<22} | {comp.baseline_f1_macro:<12.4f} | "
            f"{comp.tuned_f1_macro:<12.4f} | {comp.f1_macro_delta:+.4f}"
        )
        print(
            f"{'Accuracy':<22} | {comp.baseline_accuracy:<12.4f} | "
            f"{comp.tuned_accuracy:<12.4f} | {comp.accuracy_delta:+.4f}"
        )
        b_depth = comp.baseline_tree_depth
        b_depth_str = str(b_depth) if b_depth is not None else "N/A"
        print(
            f"{'Tree Depth':<22} | {b_depth_str:<12} | "
            f"{comp.tuned_tree_depth:<12} | "
            f"{comp.tuned_tree_depth - (b_depth or 0):+d}"
        )
        b_nodes = comp.baseline_node_count
        b_node_str = f"{b_nodes:,}" if b_nodes is not None else "N/A"
        print(
            f"{'Total Nodes':<22} | {b_node_str:<12} | "
            f"{comp.tuned_node_count:<12,} | "
            f"{comp.tuned_node_count - (b_nodes or 0):+d}"
        )
        print("-" * 62)
        status = "IMPROVED" if comp.is_f1_improved else "SIMILAR / MORE REGULARIZED"
        print(f"Empirical Improvement Status: {status}")

    # 4. Verify reload integrity
    loaded_model, loaded_meta = load_tuned_decision_tree_artifacts(
        models_dir=MODELS_DIR, metadata_dir=METADATA_DIR
    )
    assert loaded_model.tree_.node_count == tuned_model.tree_.node_count
    assert loaded_meta.best_hyperparameters == metadata.best_hyperparameters

    # 5. Verify baseline immutability
    baseline_model_hash_after = _file_sha256(baseline_model_path)
    baseline_meta_hash_after = _file_sha256(baseline_meta_path)

    assert baseline_model_hash_before == baseline_model_hash_after, "Baseline model was mutated!"
    assert baseline_meta_hash_before == baseline_meta_hash_after, "Baseline metadata was mutated!"

    print("\n" + "=" * 70)
    print("PERSISTED ARTIFACTS VERIFICATION")
    print("=" * 70)
    print(f"Tuned Model:      {Path(MODELS_DIR) / 'decision_tree_tuned.joblib'}")
    print(f"Tuned Metadata:   {Path(METADATA_DIR) / 'decision_tree_tuned_metadata.json'}")
    print(f"Baseline Intact:  Verified SHA-256 match ({baseline_model_hash_after[:12]}...)")
    print("Test Set Status:  SEALED and UNTOUCHED (0 queries made to test.csv)")
    print("=" * 70)


if __name__ == "__main__":
    main()
