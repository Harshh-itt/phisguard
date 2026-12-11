# PhishGuard: Static URL Phishing Detection System

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Phase](https://img.shields.io/badge/Status-Phases%201--10%20Complete-brightgreen.svg)](#development-phases)

> **Current Milestone:** Phases 1–10 Completed (Data Pipeline, Model Training, Tuning, Final Test Comparison & CLI Demo)  
> **Headline Models:** `DecisionTreeClassifier` vs. `MLPClassifier` (scikit-learn)

---

## 1. Project Overview

**PhishGuard** is a defensive cybersecurity machine learning system that classifies URLs as **phishing (`0`)** or **legitimate (`1`)** using **static URL analysis only**.

### Core Safety Invariants
- **Zero Network Interaction**: PhishGuard **never** visits, fetches, crawls, renders, or performs DNS/HTTP requests against submitted URLs.
- **Deterministic Static Features**: All features are computed purely from the untrusted URL string, eliminating SSRF, drive-by malware, and egress risks.
- **No Credential Collection**: No passwords, cookies, tokens, or authentication headers are ever collected or logged.
- **Raw Data Immutability**: `data/raw/` is never modified in place.

---

## 2. Dataset & Leakage Controls

PhishGuard uses the **UCI PhiUSIIL Phishing URL Dataset** (`data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`):

| Partition / Stage | Records | Distinct Domains | Notes |
|---|---:|---:|---|
| **Raw Dataset** | `235,795` | — | Preserved immutable with SHA-256 verification |
| **Cleaned Interim** (`data/interim/cleaned_phiusiil.csv`) | `235,370` | `220,086` | `425` exact duplicate URLs removed; `100,520` phishing (`0`), `134,850` legitimate (`1`) |
| **Training Set** (`data/processed/train.csv`, 80%) | `188,296` | `176,072` | `80,416` phishing (`0`), `107,880` legitimate (`1`) |
| **Held-Out Test Set** (`data/processed/test.csv`, 20%) | `47,074` | `44,014` | `20,104` phishing (`0`), `26,970` legitimate (`1`) |

### Domain Isolation & Data Leakage Prevention
1. **Excluded Leakage Columns**: Webpage/DOM columns (`LineOfCode`, `HasTitle`, `HasPasswordField`, etc.), metadata (`FILENAME`), and unverified heuristic columns (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`) were audited and excluded.
2. **Domain-Grouped Splitting**: `StratifiedGroupKFold` grouped by `Domain` ensures **0 overlapping domains** between `train.csv` and `test.csv`.
3. **Fold-Safe Preprocessing**: During 5-fold cross-validation, `StandardScaler` is fitted independently inside each training fold via `sklearn.pipeline.Pipeline`—never on validation folds or `test.csv`.

---

## 3. Feature Engineering (9 Static URL Features)

All models share canonical feature schema `v1.0.0` ([`src/features/schema.py`](src/features/schema.py)) extracted deterministically by [`src/features/extract.py`](src/features/extract.py):

| # | Feature | Type | Description |
|---:|---|---|---|
| 1 | `url_length` | `int` | Total character length of the normalized URL string |
| 2 | `hostname_length` | `int` | Character length of the parsed hostname |
| 3 | `is_https` | `int` | Binary indicator (`1` if `https`, `0` otherwise) |
| 4 | `is_ip_address` | `int` | Binary indicator (`1` if hostname is an IPv4/IPv6 literal) |
| 5 | `digit_count` | `int` | Total count of numeric digits (`0–9`) in the URL |
| 6 | `dot_count` | `int` | Total count of `.` characters in the URL |
| 7 | `hyphen_count` | `int` | Total count of `-` characters in the URL |
| 8 | `path_length` | `int` | Character length of the URL path component |
| 9 | `query_length` | `int` | Character length of the URL query string |

---

## 4. Machine Learning Models & Architecture

PhishGuard compares exactly two model families (`random_seed = 42`):

1. **Decision Tree (`sklearn.tree.DecisionTreeClassifier`)**:
   - **Baseline (Phase 6)**: Default unpruned tree (`depth = 22`, `805` nodes).
   - **Tuned (Phase 7)**: Best hyperparameters from domain-grouped CV:
     - `criterion="gini"`, `max_depth=10`, `min_samples_split=2`, `min_samples_leaf=1`, `ccp_alpha=0.0`, `random_state=42` (`135` nodes).
2. **Artificial Neural Network (`sklearn.neural_network.MLPClassifier`)**:
   - **Baseline (Phase 8)**: `hidden_layer_sizes=(16,)`, `activation="relu"`, `solver="adam"`, `batch_size=100`, `max_iter=20`, `random_state=42` (`177` trainable parameters).
   - **Tuned (Phase 9)**: Best hyperparameters from domain-grouped CV (`ann_32_16_a0.0001_lr0.001_m50`):
     - **Input Layer**: `9` standardized static URL features (`StandardScaler`)
     - **Hidden Layers**: `(32, 16)` with `ReLU` activation
     - **Output Layer**: `1` unit with `logistic` sigmoid activation (`865` total trainable weights/biases)
     - **Optimizer & Regularization**: `solver="adam"`, `learning_rate_init=0.001`, `alpha=0.0001`, `batch_size=100`, `max_iter=50`, `random_state=42` (converged in `24` iterations, `0` convergence warnings).

---

## 5. Training Cross-Validation vs. Held-Out Test Results

Model selection and hyperparameter tuning used **only** 5-fold domain-grouped CV on `data/processed/train.csv`:

| Model | 5-Fold CV Accuracy (Train) | 5-Fold CV Macro F1 (Train) |
|---|---:|---:|
| Decision Tree Baseline | `0.9953` | `0.9952` |
| Decision Tree Tuned | `0.9954` | `0.9953` |
| ANN Baseline | `0.9952` | `0.9951` |
| ANN Tuned | `0.9953` | `0.9952` |

### Final Model Comparison on Held-Out Test Set (`data/processed/test.csv`, N = 47,074)

> **Label Convention**: `0 = phishing` (positive class), `1 = legitimate` (negative class). `Precision` and `Recall` columns report macro averages; `Phishing Recall` reports recall on class `0`.

| Model | Accuracy | Precision | Recall | Macro F1 | Phishing Recall | False Positives | False Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree Baseline | `0.9955` | `0.9959` | `0.9950` | `0.9954` | `0.9909` | `28` | `182` |
| Decision Tree Tuned | `0.9956` | `0.9961` | `0.9950` | `0.9955` | `0.9905` | `15` | `190` |
| ANN Baseline | `0.9956` | `0.9961` | `0.9949` | `0.9955` | `0.9904` | `15` | `194` |
| **ANN Tuned (Recommended)** | **`0.9956`** | **`0.9960`** | **`0.9950`** | **`0.9955`** | **`0.9907`** | **`22`** | **`186`** |

### Recommended Model: **ANN Tuned (`ann_tuned`)**
Under the predeclared selection rule (highest **Macro F1** primary, highest **Phishing Recall** secondary, lowest inference latency tertiary), three models tied on test Macro F1 (`0.9955`), and **ANN Tuned** achieved the highest phishing recall among them (`0.9907`, `186` missed phishing URLs vs. `190` for Tuned Decision Tree and `194` for ANN Baseline), with `0.0209s` total inference time across `47,074` test URLs.

### Visual Evaluation Artifacts

![PhishGuard Held-Out Test Model Comparison](artifacts/reports/model_comparison_chart.png)

![PhishGuard Held-Out Test Confusion Matrices](artifacts/reports/confusion_matrices.png)

Detailed results are also saved in [`artifacts/reports/final_evaluation_results.json`](artifacts/reports/final_evaluation_results.json), [`artifacts/reports/final_evaluation_results.csv`](artifacts/reports/final_evaluation_results.csv), and [`artifacts/reports/phase10_final_report.md`](artifacts/reports/phase10_final_report.md).

---

## 6. Installation & Usage (Windows PowerShell)

### Setup Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[ml,dev]"
```

### Training, Tuning & Evaluation Commands
```powershell
# Phase 5: Domain-grouped train/test split
.\.venv\Scripts\python.exe -m scripts.05_split_dataset

# Phase 6 & 7: Decision Tree baseline and tuning
.\.venv\Scripts\python.exe -m scripts.06_train_decision_tree_baseline
.\.venv\Scripts\python.exe -m scripts.07_tune_decision_tree

# Phase 8 & 9: ANN baseline and hyperparameter tuning
.\.venv\Scripts\python.exe -m scripts.08_train_ann_baseline
.\.venv\Scripts\python.exe -m scripts.09_tune_ann

# Phase 10: Final held-out test comparison & charts
.\.venv\Scripts\python.exe -m scripts.10_evaluate_models
```

### Interactive Terminal Demonstration
Runs both frozen tuned models (`Decision Tree Tuned` and `ANN Tuned`) on user-entered URLs using static feature extraction only (type `exit` to quit):
```powershell
.\.venv\Scripts\python.exe -m scripts.demo_cli
```

### Tests & Linting
```powershell
.\.venv\Scripts\ruff.exe check src/ scripts/ tests/
.\.venv\Scripts\pytest.exe tests/ -v
```

---

## 7. Project Directory Structure

```text
PHISH/
├── artifacts/
│   ├── metadata/               # Model & dataset provenance JSONs
│   ├── models/                 # Frozen .joblib models (DT & ANN baseline/tuned)
│   ├── preprocessors/          # Saved StandardScaler artifacts for ANN models
│   └── reports/                # Phase 10 evaluation JSON, CSV, charts & report
├── data/
│   ├── raw/                    # Immutable PhiUSIIL raw CSV
│   ├── interim/                # Cleaned dataset (cleaned_phiusiil.csv)
│   └── processed/              # Domain-grouped train.csv & test.csv
├── docs/                       # Schema, leakage audit, and model reports
├── scripts/
│   ├── 02_eda.py
│   ├── 05_split_dataset.py
│   ├── 06_train_decision_tree_baseline.py
│   ├── 07_tune_decision_tree.py
│   ├── 08_train_ann_baseline.py
│   ├── 09_tune_ann.py
│   ├── 10_evaluate_models.py
│   └── demo_cli.py
├── src/
│   ├── config.py               # Paths, seeds, label mapping, invariants
│   ├── data/                   # Load, validate, clean, domain-grouped split
│   ├── evaluation/             # Metrics computation & Phase 10 comparison
│   ├── features/               # Static URL feature extraction & schema v1.0.0
│   ├── models/                 # Decision Tree & ANN training/tuning modules
│   └── preprocessing/          # Feature matrix builder & ANN scaler utilities
├── tests/
│   └── unit/                   # 118 unit tests covering data, features, models
├── AGENTS.md
├── pyproject.toml
└── README.md
```

---

## 8. Development Phases

### Completed (Phases 0–10)
- [x] **Phase 0**: Project Foundation & Repository Setup
- [x] **Phase 1**: Dataset Acquisition & Provenance
- [x] **Phase 2**: Data Understanding & EDA
- [x] **Phase 3**: Data Quality & Leakage Controls
- [x] **Phase 4**: Preprocessing & Feature Engineering (9 static URL features)
- [x] **Phase 5**: Train/Validation/Test Strategy (domain-grouped 80/20 split)
- [x] **Phase 6**: Decision Tree Baseline
- [x] **Phase 7**: Decision Tree Hyperparameter Tuning
- [x] **Phase 8**: ANN Baseline Design & Training
- [x] **Phase 9**: ANN Hyperparameter Tuning & Regularization
- [x] **Phase 10**: Final Model Comparison & CLI Demonstration

### Future Development (Phases 11–21)
- [ ] **Phase 11**: Explainability & Risk Indicators
- [ ] **Phase 12**: Production Inference Pipeline
- [ ] **Phase 13**: FastAPI Backend
- [ ] **Phase 14**: React Frontend
- [ ] **Phase 15**: End-to-End Testing & QA
- [ ] **Phase 16**: Docker & Local Production Simulation
- [ ] **Phase 17**: Cloud Deployment
- [ ] **Phase 18**: Monitoring & Observability
- [ ] **Phase 19**: CI/CD & Git Workflow
- [ ] **Phase 20**: Final Project Documentation & Presentation
- [ ] **Phase 21**: Resume & Interview Preparation

---

## 9. Project Limitations

1. **Static URL Scope**: Only 9 lexical and structural URL features are used. Phishing pages hosted on compromised legitimate domains with normal-looking URLs cannot be detected without external signals (DNS, WHOIS, TLS certificates, or page content).
2. **Dataset Generalization**: All metrics reflect unseen domains from the PhiUSIIL dataset; real-world deployment would require periodic evaluation against emerging URL patterns and URL shorteners.
3. **Prior Baseline Decision Tree Test Evaluation**: The Phase 6 baseline Decision Tree had been evaluated on `test.csv` earlier in the project lifecycle. Neither prior nor current test results were used to adjust any model configurations.
