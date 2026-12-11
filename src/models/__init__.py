"""Model definitions, training, and tuning routines.

Strictly encapsulates the two headline algorithms:
1. Decision Tree (Baseline & Tuned)
2. Artificial Neural Network / ANN (Feedforward MLP & Tuned)
"""

from src.models.ann import (
    ANNMetadata,
    build_ann_pipeline,
    cross_validate_ann,
    load_ann_artifacts,
    run_ann_training_pipeline,
    save_ann_artifacts,
    train_baseline_ann,
)
from src.models.decision_tree import (
    DecisionTreeMetadata,
    cross_validate_decision_tree,
    extract_feature_importances,
    load_decision_tree_artifacts,
    prepare_features_and_targets,
    run_decision_tree_training_pipeline,
    save_decision_tree_artifacts,
    train_baseline_decision_tree,
)
from src.models.decision_tree_tuning import (
    BaselineVsTunedComparison,
    DecisionTreeHyperparameters,
    TrialSummary,
    TunedDecisionTreeMetadata,
    evaluate_decision_tree_candidate,
    get_default_tuning_grid,
    load_tuned_decision_tree_artifacts,
    run_decision_tree_tuning_pipeline,
    save_tuned_decision_tree_artifacts,
    tune_decision_tree,
)

__all__ = [
    "ANNMetadata",
    "BaselineVsTunedComparison",
    "DecisionTreeHyperparameters",
    "DecisionTreeMetadata",
    "TrialSummary",
    "TunedDecisionTreeMetadata",
    "build_ann_pipeline",
    "cross_validate_ann",
    "cross_validate_decision_tree",
    "evaluate_decision_tree_candidate",
    "extract_feature_importances",
    "get_default_tuning_grid",
    "load_ann_artifacts",
    "load_decision_tree_artifacts",
    "load_tuned_decision_tree_artifacts",
    "prepare_features_and_targets",
    "run_ann_training_pipeline",
    "run_decision_tree_training_pipeline",
    "run_decision_tree_tuning_pipeline",
    "save_ann_artifacts",
    "save_decision_tree_artifacts",
    "save_tuned_decision_tree_artifacts",
    "train_baseline_ann",
    "train_baseline_decision_tree",
    "tune_decision_tree",
]
