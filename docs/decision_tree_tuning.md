# PhishGuard — Decision Tree Hyperparameter Tuning Report

## 1. Executive Summary & Purpose

Phase 7 implements systematic **Decision Tree Hyperparameter Tuning**, building upon the baseline established in Phase 6 ([`docs/decision_tree_baseline.md`](file:///d:/PHISH/docs/decision_tree_baseline.md)).

The primary goal of hyperparameter tuning is not merely chasing fractional gains in accuracy, but discovering whether structural regularization (tree depth pruning, split constraints, leaf smoothing, cost-complexity pruning) improves zero-day generalization across unseen domains while dramatically reducing model complexity.

### Core Operating Invariants Adhered To
1. **Defensive Static Analysis Only**: Features extracted strictly via [`src.features.extract.extract_features()`](file:///d:/PHISH/src/features/extract.py) without network, DNS, or DOM dependencies.
2. **Approved Feature Schema**: Relies solely on the 9 canonical features defined in schema v1.0.0 ([`src/features/schema.py`](file:///d:/PHISH/src/features/schema.py)).
3. **Data Boundary Enforcement**: Tuned **strictly on `data/processed/train.csv`** (188,296 records across 176,072 domains).
4. **Sealed Holdout Partition**: The test partition (`data/processed/test.csv`) remained completely untouched and unreferenced during all tuning and selection procedures.
5. **Domain-Grouped Cross-Validation**: All model evaluation performed with 5-fold `StratifiedGroupKFold`, ensuring zero domain leakage across train and validation folds.
6. **Selection Criterion**: Primary optimization metric is **Out-of-Fold Macro F1**, with accuracy and structural simplicity as tie-breakers.
7. **Artifact Preservation**: Phase 6 baseline model (`decision_tree_baseline.joblib`) and metadata (`decision_tree_baseline_metadata.json`) remain strictly unmodified (verified via SHA-256 checksums).

---

## 2. Hyperparameter Search Space Design & Methodology

The tuning search space systematically investigated 5 core hyperparameter dimensions of `sklearn.tree.DecisionTreeClassifier`:

1. **`criterion`**: Split quality criterion — Gini Impurity (`"gini"`) vs. Shannon Information Gain / Entropy (`"entropy"`).
2. **`max_depth`**: Explicit tree height bounds (`None`, `10`, `15`, `20`) to eliminate deep micro-branches.
3. **`min_samples_split`**: Minimum samples required to split an internal node (`2`, `10`, `50`).
4. **`min_samples_leaf`**: Minimum samples required at a leaf node (`1`, `5`, `20`) to smooth decision boundaries.
5. **`ccp_alpha`**: Minimal Cost-Complexity Pruning parameter (`0.0`, `0.0001`, `0.0005`, `0.0010`).

### Cross-Validation Architecture
- **Partitioner**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly on `Domain`.
- **Parallelization**: 5 folds per candidate evaluated concurrently via `joblib.Parallel` across available CPU cores, preserving deterministic out-of-fold index mappings.
- **Out-of-Fold Metric Aggregation**: Predictions aggregated across all 188,296 samples before computing macro F1 and class-wise metrics, avoiding fold-averaging bias.

---

## 3. Systematic Trial Results

Seventeen candidate configurations were evaluated across the 188,296 training records (5 folds each, 85 tree fits total):

| Trial | Criterion | Max Depth | Min Split | Min Leaf | CCP Alpha | Macro F1 | Accuracy | Macro Prec | Macro Rec | Time |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| **01** (Baseline) | `gini` | `None` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9957` | `0.9947` | 2.86s |
| **02** | `entropy` | `None` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 0.41s |
| **03** (Selected) | **`gini`** | **`10`** | **`2`** | **`1`** | **`0.0`** | **`0.9953`** | **`0.9954`** | **`0.9959`** | **`0.9947`** | **0.37s** |
| **04** | `gini` | `15` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 0.42s |
| **05** | `gini` | `20` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9957` | `0.9947` | 0.40s |
| **06** | `entropy` | `10` | `2` | `1` | `0.0` | `0.9953` | `0.9954` | `0.9959` | `0.9947` | 0.38s |
| **07** | `entropy` | `15` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 0.37s |
| **08** | `entropy` | `20` | `2` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 0.45s |
| **09** | `gini` | `None` | `2` | `5` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 1.94s |
| **10** | `gini` | `None` | `2` | `20` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9946` | 1.07s |
| **11** | `gini` | `None` | `10` | `1` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 1.31s |
| **12** | `gini` | `None` | `50` | `1` | `0.0` | `0.9953` | `0.9954` | `0.9959` | `0.9947` | 0.41s |
| **13** | `gini` | `15` | `10` | `5` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 0.44s |
| **14** | `entropy` | `15` | `10` | `5` | `0.0` | `0.9952` | `0.9953` | `0.9958` | `0.9947` | 1.23s |
| **15** | `gini` | `None` | `2` | `1` | `0.0001` | `0.9951` | `0.9952` | `0.9958` | `0.9945` | 0.45s |
| **16** | `gini` | `None` | `2` | `1` | `0.0005` | `0.9943` | `0.9945` | `0.9954` | `0.9936` | 0.44s |
| **17** | `gini` | `None` | `2` | `1` | `0.0010` | `0.9940` | `0.9941` | `0.9951` | `0.9932` | 0.42s |

---

## 4. Optimal Hyperparameters & Model Complexity

### Winning Configuration (Trial 03)
```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    ccp_alpha=0.0,
    random_state=42,
)
```

### Complexity Reduction (Baseline vs. Tuned)

| Dimension | Phase 6 Baseline | Phase 7 Tuned | Absolute Change | Relative Change |
|---|---:|---:|---:|---:|
| **Tree Max Depth** | `22` | **`10`** | `-12` | **`-54.5%`** |
| **Total Tree Nodes** | `805` | **`135`** | `-670` | **`-83.2%`** |
| **Leaves Count** | `403` | **`68`** | `-335` | **`-83.1%`** |
| **Out-of-Fold Macro F1** | `0.9952` | **`0.9953`** | `+0.0001` | `+0.01%` |
| **Out-of-Fold Accuracy** | `0.9953` | **`0.9954`** | `+0.0001` | `+0.01%` |

**Key Engineering Finding**: By constraining `max_depth=10`, the model eliminates **83.2% of tree nodes** (from 805 down to 135) without sacrificing discriminatory power. In fact, zero-day generalization slightly improved (+0.0001 Macro F1, +0.0001 Accuracy) because the tree pruned away 670 overfitted micro-splits that memorized idiosyncrasies of specific domains in the training set.

---

## 5. Feature Importances (Tuned Model)

The Gini feature importances measured on the fitted tuned decision tree:

| Feature Name | Tuned Importance | Baseline Importance | Relative Shift | Role in Tuned Tree |
|---|---:|---:|---:|---|
| `is_https` | **`0.5118`** (51.2%) | `0.5111` (51.1%) | `+0.0007` | Primary root split indicator |
| `path_length` | **`0.4653`** (46.5%) | `0.4647` (46.5%) | `+0.0006` | Secondary discriminator |
| `url_length` | `0.0110` (1.1%) | `0.0114` (1.1%) | `-0.0004` | High-depth length refinement |
| `dot_count` | `0.0070` (0.7%) | `0.0072` (0.7%) | `-0.0002` | Subdomain structure checks |
| `digit_count` | `0.0031` (0.3%) | `0.0033` (0.3%) | `-0.0002` | Numeric token frequency |
| `hyphen_count` | `0.0011` (0.1%) | `0.0012` (0.1%) | `-0.0001` | Spoofing hyphenation |
| `hostname_length` | `0.0007` (0.1%) | `0.0011` (0.1%) | `-0.0004` | FQDN bounds |
| `is_ip_address` | `0.0000` (0.0%) | `0.0000` (0.0%) | `0.0000` | Inactive split feature |
| `query_length` | `0.0000` (0.0%) | `0.0000` (0.0%) | `0.0000` | Inactive split feature |

Together, `is_https` and `path_length` account for **97.7%** of the tuned model's splitting weight, reinforcing the finding that static URL structural length and transport security dominate tabular decision tree boundaries.

---

## 6. Empirical Evaluation & Baseline Comparison

### 6.1 Domain-Grouped Cross-Validation (Out-of-Fold)

| Metric | Phase 6 Baseline | Phase 7 Tuned | Delta ($\Delta$) |
|---|---:|---:|---:|
| **Macro F1** | `0.9952` | **`0.9953`** | `+0.0001` |
| **Accuracy** | `0.9953` | **`0.9954`** | `+0.0001` |
| **Macro Precision** | `0.9957` | **`0.9959`** | `+0.0002` |
| **Macro Recall** | `0.9947` | **`0.9947`** | `0.0000` |
| **Weighted F1** | `0.9953` | **`0.9954`** | `+0.0001` |
| **Phishing Precision** (`label=0`) | `0.9985` | **`0.9991`** | `+0.0006` |
| **Phishing Recall** (`label=0`) | `0.9905` | **`0.9901`** | `-0.0004` |
| **Phishing F1** (`label=0`) | `0.9945` | **`0.9946`** | `+0.0001` |
| **Legitimate Precision** (`label=1`) | `0.9930` | **`0.9927`** | `-0.0003` |
| **Legitimate Recall** (`label=1`) | `0.9989` | **`0.9993`** | `+0.0004` |
| **Legitimate F1** (`label=1`) | `0.9959` | **`0.9960`** | `+0.0001` |

### 6.2 Confusion Matrix Comparison (Out-of-Fold on 188,296 records)

$$\text{Baseline (805 nodes)}: \begin{pmatrix} 79,652 & 764 \\ 121 & 107,759 \end{pmatrix}$$

$$\text{Tuned (135 nodes)}: \begin{pmatrix} 79,622 & 794 \\ 73 & 107,807 \end{pmatrix}$$

- **False Phishing (False Positives on benign traffic)**: Dropped from **121 down to 73** (-39.7%). The tuned model incorrectly flags 48 fewer legitimate sites across unseen domains.
- **False Legitimate (False Negatives on phishing traffic)**: Slightly shifted from 764 to 794 (+30 cases), reflecting the smoother, non-overfitted decision boundary.

---

## 7. Artifact Persistence & Integrity

The tuned model and its comprehensive audit trail were saved using dedicated, separate file paths:

- **Model Binary**: `artifacts/models/decision_tree_tuned.joblib`
- **Metadata JSON**: `artifacts/metadata/decision_tree_tuned_metadata.json`

### Immutability Verification
- **Baseline Model Checksum**: `970b38663c792326163a2ed04a4454beed9e46eb5c4f1a4010f5273f6cbdb768` (MATCHED / UNCHANGED).
- **Baseline Metadata Checksum**: `2cbb6349a7382d4e38541404d0ca752c0390f02c2d8a71c342280fa19bb33afd` (MATCHED / UNCHANGED).
- **Holdout Test Partition**: `data/processed/test.csv` (NEVER ACCESSED / UNTOUCHED).

---

## 8. Readiness for Phase 8

Phase 7 is officially complete. The repository maintains:
- Exactly two headline model families (Decision Tree and ANN).
- A documented baseline Decision Tree and a tuned, regularized Decision Tree.
- Fully automated test suite with **106 tests passing**.
- Clean working directory ready for Phase 8: **Artificial Neural Network (ANN) Design & Baseline Training**.
