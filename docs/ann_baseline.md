# PhishGuard — Artificial Neural Network (ANN) Baseline Specification & Empirical Report

## 1. Executive Summary & Purpose

Phase 8 implements the **Artificial Neural Network (ANN) Baseline Model**, the second of PhishGuard's exactly two headline predictive algorithms mandated by [AGENTS.md](file:///d:/PHISH/AGENTS.md).

This baseline establishes the deep learning tabular benchmark using a feedforward Multi-Layer Perceptron (`sklearn.neural_network.MLPClassifier`), evaluated strictly using fold-safe domain-grouped cross-validation on `data/processed/train.csv`.

### Core Operating Invariants Adhered To
1. **Defensive Static Analysis Only**: Features extracted strictly using [`src.features.extract.extract_features()`](file:///d:/PHISH/src/features/extract.py) without network, DNS, or DOM dependencies.
2. **Approved Feature Schema**: Relies solely on the 9 canonical features defined in schema v1.0.0 ([`src/features/schema.py`](file:///d:/PHISH/src/features/schema.py)).
3. **Data Boundary Enforcement**: Trained strictly on `data/processed/train.csv` (188,296 records across 176,072 domains).
4. **Sealed Holdout Partition**: The test partition (`data/processed/test.csv`) remains completely untouched and unreferenced.
5. **Fold-Safe Preprocessing Isolation**: `StandardScaler` is fitted exclusively on each fold's training partition via `sklearn.pipeline.Pipeline`, preventing global normalization leakage.
6. **Artifact Preservation**: Phase 6 baseline Decision Tree and Phase 7 tuned Decision Tree artifacts remain strictly intact (verified via SHA-256 checksums).

---

## 2. Model Architecture & Hyperparameters

The baseline classifier uses the initial untuned architecture mandated for Phase 8:

```python
MLPClassifier(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="adam",
    batch_size=100,
    max_iter=20,
    random_state=42,
)
```

### Parameter Accounting
- **Input Dimension**: $9$ features (`url_length`, `hostname_length`, `is_https`, `is_ip_address`, `digit_count`, `dot_count`, `hyphen_count`, `path_length`, `query_length`)
- **Hidden Layer 1**: $16$ units with Rectified Linear Unit ($\text{ReLU}$) activation:
  $$\text{Weights: } 9 \times 16 = 144, \quad \text{Biases: } 16, \quad \text{Total: } 160$$
- **Output Layer**: $1$ unit with Logistic Sigmoid activation:
  $$\text{Weights: } 16 \times 1 = 16, \quad \text{Biases: } 1, \quad \text{Total: } 17$$
- **Total Trainable Parameters**: **`177` weights and biases**

---

## 3. Preprocessing & Leakage Control

Neural networks are sensitive to feature magnitude differences (e.g., binary `is_https` $\in \{0, 1\}$ versus continuous `url_length` $\in [10, 1000]$).
- **Z-Score Standardization**:
  $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
- **Fold-Level Isolation**: During 5-fold cross-validation, `StandardScaler` is fitted **strictly on the 80% training slice of each fold**. Validation features are standardized using the fold's training mean and standard deviation, preventing future-fold information leakage.
- **Production Preprocessor**: The standalone production scaler was fitted on the full training partition and saved to `artifacts/preprocessors/ann_scaler.joblib`.

---

## 4. Empirical Training Dynamics & Convergence

Training was conducted over 20 iterations using mini-batch Adam optimization ($\text{batch size} = 100$):

- **Initial Loss (Iteration 1)**: `0.197157`
- **Midpoint Loss (Iteration 10)**: `0.023165`
- **Final Loss (Iteration 20)**: `0.022509`
- **Best Loss Observed**: `0.022469`
- **Execution Runtime**: `36.26s` for full 5-fold cross-validation + final refit.

```text
Loss Progression Across Epochs:
Iter  1: 0.197157  |  Iter  5: 0.029349  |  Iter 10: 0.023165
Iter 15: 0.022646  |  Iter 20: 0.022509
```

> **Observation**: The loss curve plateaued around iteration 10, achieving stable log-loss convergence within 20 iterations. Because `max_iter=20` was a fixed baseline constraint, optimization reached max iterations as expected for an untuned baseline.

---

## 5. Empirical Evaluation Results

### 5.1 Out-of-Fold Domain-Grouped Cross-Validation (5-Fold StratifiedGroupKFold)
Evaluated across all 188,296 training records partitioned strictly by domain:

| Metric | Overall | Phishing (`label == 0`) | Legitimate (`label == 1`) |
|---|---:|---:|---:|
| **Precision** | `0.9957` (Macro) | `0.9990` | `0.9924` |
| **Recall** | `0.9945` (Macro) | `0.9897` | `0.9992` |
| **F1-Score** | **`0.9951`** (Macro) | **`0.9943`** | **`0.9958`** |
| **Support** | `188,296` | `80,416` | `107,880` |
| **Overall Accuracy** | **`0.9952`** | — | — |
| **Weighted F1** | **`0.9952`** | — | — |

#### Domain-Grouped Confusion Matrix (Out-of-Fold)
$$\begin{pmatrix} 
\text{True Phishing (TP): } 79,591 & \text{False Legitimate (FN): } 825 \\ 
\text{False Phishing (FP): } 82 & \text{True Legitimate (TN): } 107,798 
\end{pmatrix}$$

### 5.2 Full Training Fit Performance (Capacity Check)
| Metric | Full Training Fit | Out-of-Fold CV | Overfit Gap |
|---|---:|---:|---:|
| **Accuracy** | `0.9953` | `0.9952` | `+0.0001` |
| **Macro F1** | `0.9952` | `0.9951` | `+0.0001` |
| **Phishing Recall** | `0.9900` | `0.9897` | `+0.0003` |

The infinitesimal overfit gap (`0.0001`) indicates that the baseline 16-neuron architecture does not suffer from high variance or memorization, displaying robust unseen-domain generalization.

---

## 6. Model Comparison: Decision Tree vs. ANN Baseline (Training-Only CV)

| Evaluation Metric | Decision Tree Baseline (Phase 6) | Decision Tree Tuned (Phase 7) | ANN Baseline (Phase 8) |
|---|---:|---:|---:|
| **Model Type** | `DecisionTreeClassifier` | `DecisionTreeClassifier` | `MLPClassifier` |
| **Structural Complexity** | 805 nodes / 22 depth | 135 nodes / 10 depth | 16 hidden units (177 params) |
| **Preprocessing** | None (Tree invariant) | None (Tree invariant) | `StandardScaler` (fold-safe) |
| **Out-of-Fold Macro F1** | `0.9952` | **`0.9953`** | `0.9951` |
| **Out-of-Fold Accuracy** | `0.9953` | **`0.9954`** | `0.9952` |
| **Phishing Precision** | `0.9985` | **`0.9991`** | `0.9990` |
| **Phishing Recall** | **`0.9905`** | `0.9901` | `0.9897` |
| **False Positives (Benign misflagged)** | `121` | **`73`** | `82` |
| **False Negatives (Phishing missed)** | **`764`** | `794` | `825` |
| **Training & CV Time** | `34.59s` | ~13 min (17 candidates) | **`36.26s`** |

### Key Comparative Insights
1. **Competitive Parity**: The untuned ANN baseline achieves `0.9951` Macro F1, coming within $0.0002$ of the tuned Decision Tree (`0.9953`) without any hyperparameter tuning.
2. **False Positive Suppression**: The ANN baseline achieves low false positives (`82` benign sites incorrectly flagged across 176k domains), closely matching the tuned Decision Tree (`73`) and significantly outperforming the unpruned baseline tree (`121`).
3. **Smooth Continuous Decision Surfaces**: While decision trees partition the space with orthogonal splits (heavily reliant on `is_https` and `path_length`), the ANN combines all 9 features into smooth non-linear decision boundaries through continuous sigmoid probabilities.

---

## 7. Artifact Persistence & Integrity

The following artifacts were saved under strict versioning:

- **ANN Model**: `artifacts/models/ann_baseline.joblib`
- **ANN Metadata**: `artifacts/metadata/ann_baseline_metadata.json`
- **Scaler Binary**: `artifacts/preprocessors/ann_scaler.joblib`
- **Scaler Metadata**: `artifacts/preprocessors/ann_scaler_metadata.json`

### Immutability Verification
- Baseline Decision Tree Model SHA-256: `970b38663c792326163a2ed04a4454beed9e46eb5c4f1a4010f5273f6cbdb768` (**VERIFIED UNCHANGED**).
- Baseline Decision Tree Metadata SHA-256: `2cbb6349a7382d4e38541404d0ca752c0390f02c2d8a71c342280fa19bb33afd` (**VERIFIED UNCHANGED**).
- Holdout Test Partition (`data/processed/test.csv`): **SEALED and UNTOUCHED (0 queries made)**.

---

## 8. Known Limitations & Phase 9 Readiness

1. **Fixed Shallow Capacity**: The baseline is restricted to a single layer of 16 neurons. Deeper multilayer architectures (e.g., `(32, 16)` or `(64, 32, 16)`) have not yet been evaluated.
2. **Epoch Constraint**: Fixed `max_iter=20` produced convergence warnings; optimal training may benefit from dynamic early stopping (`early_stopping=True`) and adaptive learning rates.
3. **Regularization Opportunities**: L2 weight penalty (`alpha`) remains at default $0.0001$. Phase 9 will explore weight decay, learning rates, batch sizes, and multi-layer topologies.

Phase 8 is complete. The repository is ready for **Phase 9: ANN Tuning & Regularization**.
