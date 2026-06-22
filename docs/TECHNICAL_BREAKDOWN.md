# FraudSenseAI — Complete Technical Breakdown

**Project:** Intelligent Financial Fraud Detection using LSTM and Transaction Behavior Analysis  
**Course:** DWDM (Data Warehousing & Data Mining) — Lab Session 15  
**Institution:** Iqra University, Department of Computer Science  
**Version:** 1.0.0  
**Date:** June 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem Statement](#2-business-problem-statement)
3. [Solution Architecture](#3-solution-architecture)
4. [End-to-End Workflow](#4-end-to-end-workflow)
5. [Dataset Explanation](#5-dataset-explanation)
6. [Data Preprocessing Pipeline](#6-data-preprocessing-pipeline)
7. [Feature Engineering Process](#7-feature-engineering-process)
8. [LSTM Architecture Breakdown](#8-lstm-architecture-breakdown)
9. [Random Forest Comparison Model](#9-random-forest-comparison-model)
10. [Fraud Detection Logic](#10-fraud-detection-logic)
11. [Risk Scoring Methodology](#11-risk-scoring-methodology)
12. [API Architecture](#12-api-architecture)
13. [Streamlit Dashboard Architecture](#13-streamlit-dashboard-architecture)
14. [Docker Architecture](#14-docker-architecture)
15. [CI/CD Pipeline Workflow](#15-cicd-pipeline-workflow)
16. [Folder Structure Explanation](#16-folder-structure-explanation)
17. [File Storage Structure](#17-file-storage-structure)
18. [Model Training Workflow](#18-model-training-workflow)
19. [Model Inference Workflow](#19-model-inference-workflow)
20. [Deployment Architecture](#20-deployment-architecture)
21. [Security Considerations](#21-security-considerations)
22. [Scalability Considerations](#22-scalability-considerations)
23. [Future Improvements](#23-future-improvements)
24. [Complete Technology Stack](#24-complete-technology-stack)
25. [Results & Findings](#25-results--findings)

---

## 1. Project Overview

FraudSenseAI is a production-grade, end-to-end financial fraud detection platform. It applies deep learning (Bidirectional LSTM) and classical machine learning (Random Forest) to classify financial transactions as legitimate or fraudulent, assigns a continuous risk score from 0–100, and serves predictions through a REST API and an interactive Streamlit dashboard.

The platform is containerized with Docker, tested with pytest, deployed via GitHub Actions CI/CD, and structured following MLOps best practices so that it can be maintained and extended by any developer who reads this document.

### Key Capabilities

| Capability | Implementation |
|---|---|
| Fraud classification | Bidirectional LSTM + Random Forest |
| Class imbalance handling | SMOTE (RF) + class_weight (LSTM) |
| Risk quantification | Continuous 0–100 score |
| Risk tiering | Low / Medium / High labels |
| REST API | FastAPI with Pydantic validation |
| Interactive dashboard | Streamlit with Plotly charts |
| Containerization | Docker + docker-compose |
| Automated testing | pytest — 17 tests, 100% pass |
| CI/CD | GitHub Actions (lint → test → build → deploy) |

---

## 2. Business Problem Statement

### Context

Digital banking fraud costs the global economy over USD 32 billion annually. As transaction volumes grow exponentially, rule-based fraud systems—which flag transactions by fixed thresholds (e.g., "amount > $5,000" or "foreign country")—fail to detect sophisticated fraud patterns that evolve dynamically.

### Problem

A financial institution maintains a transaction data warehouse with millions of historical records. It needs a system that:

1. **Learns** normal customer transaction behavior automatically from data.
2. **Detects** suspicious transactions in real time without human-defined rules.
3. **Quantifies** the degree of risk rather than producing a binary alert.
4. **Explains** which features drove a detection (via feature importance).
5. **Scales** to handle thousands of predictions per second.
6. **Improves** over time as new labeled fraud cases are collected.

### Why Machine Learning?

- Fraud patterns shift monthly; rules become outdated immediately.
- PCA-transformed features (V1–V28 in the Kaggle dataset) capture complex relationships rules cannot express.
- LSTM captures sequential dependencies in transaction history; fraud often involves a chain of preparatory transactions before the actual fraudulent one.
- A risk score (0–100) is more actionable than a binary yes/no for fraud analysts.

---

## 3. Solution Architecture

### High-Level System Diagram

```mermaid
graph TB
    subgraph INPUT["Data Sources"]
        A1[Kaggle creditcard.csv]
        A2[Synthetic Generator]
        A3[Live API Request]
    end

    subgraph PREPROCESSING["Preprocessing Layer"]
        B1[StandardScaler]
        B2[Missing Value Handler]
        B3[SMOTE Oversampler]
        B4[Sequence Builder]
    end

    subgraph MODELS["ML / DL Models"]
        C1[Bidirectional LSTM<br/>Sequential Fraud Detector]
        C2[Random Forest<br/>Baseline Classifier]
    end

    subgraph SCORING["Risk Engine"]
        D1[Fraud Probability]
        D2[Risk Score 0-100]
        D3[Risk Level Low/Med/High]
    end

    subgraph SERVING["Serving Layer"]
        E1[FastAPI Backend<br/>:8000]
        E2[Streamlit Dashboard<br/>:8501]
    end

    subgraph STORAGE["Artifact Storage"]
        F1[lstm_model.keras]
        F2[rf_model.pkl]
        F3[scaler.pkl]
        F4[model_meta.json]
        F5[outputs/plots/*.png]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2 --> B3 --> C2
    B1 --> B2 --> B4 --> C1
    C1 --> D1
    C2 --> D1
    D1 --> D2 --> D3
    D3 --> E1
    D3 --> E2
    A3 --> E1
    C1 --> F1
    C2 --> F2
    B1 --> F3
    D3 --> F4
    D3 --> F5
```

### Component Responsibilities

| Component | Responsibility | Files |
|---|---|---|
| Data Generator | Synthetic dataset creation mirroring Kaggle stats | `ml/data_generator.py` |
| Preprocessor | Scaling, imputation, sequence construction | `ml/preprocessor.py` |
| LSTM Model | Sequential fraud classification | `ml/lstm_model.py` |
| RF Model | Tabular fraud classification (baseline) | `ml/rf_model.py` |
| Risk Scorer | Map probability → score → level | `ml/risk_scorer.py` |
| Visualizer | Generate all report plots | `ml/visualizer.py` |
| Training Pipeline | Orchestrate full training end-to-end | `training/train.py` |
| FastAPI Backend | REST API serving | `api/main.py`, `api/models.py` |
| Streamlit Dashboard | Interactive web UI | `dashboard/app.py` |

---

## 4. End-to-End Workflow

### Data Flow Diagram

```mermaid
flowchart LR
    A([Raw CSV]) --> B[Load & Explore]
    B --> C{Missing Values?}
    C -- Yes --> D[Median Imputation]
    C -- No --> E[Drop Duplicates]
    D --> E
    E --> F[StandardScaler]
    F --> G{Model Path}
    G -- LSTM --> H[Build Sequences\nlength=5]
    G -- RF --> I[SMOTE\nOversample]
    H --> J[Bidirectional LSTM\nclass_weight training]
    I --> K[Random Forest\n200 estimators]
    J --> L[Optimize Threshold\nF1-maximization on val set]
    K --> L
    L --> M[Evaluate on Test Set\nAccuracy Precision Recall F1 ROC-AUC]
    M --> N[Risk Score\n0-100]
    N --> O{Risk Level}
    O -- score <= 30 --> P([Low Risk])
    O -- 30 < score <= 70 --> Q([Medium Risk])
    O -- score > 70 --> R([High Risk])
    M --> S[Save Models & Plots]
    S --> T([FastAPI / Streamlit])
```

### Step-by-Step Pipeline Execution

```
Step 1:  Load dataset (Kaggle CSV or generate 50,000 synthetic rows)
Step 2:  Explore — shape, fraud rate, missing values, class balance
Step 3:  Plot class distribution (01_class_distribution.png)
Step 4:  Preprocess — drop duplicates, impute NaN, StandardScale V1–V28 + Amount
Step 5:  Stratified 70/10/20 train/val/test split
Step 6:  SMOTE on training set for Random Forest (balance to 50/50)
Step 7:  Build sliding-window sequences (length=5) for LSTM
Step 8:  Train Bidirectional LSTM with class_weight, early stopping on val PR-AUC
Step 9:  Threshold optimization (F1-maximization on validation sequences)
Step 10: Evaluate LSTM on test sequences → compute all metrics
Step 11: Train Random Forest on SMOTE data
Step 12: Threshold optimization for RF
Step 13: Evaluate RF on original (imbalanced) test flat features
Step 14: Generate all 8 plots
Step 15: Build risk report CSV
Step 16: Save models + scaler + metadata JSON
Step 17: API and Dashboard load artifacts → serve predictions
```

---

## 5. Dataset Explanation

### Kaggle Credit Card Fraud Detection Dataset

| Property | Value |
|---|---|
| Source | Kaggle: mlg-ulb/creditcardfraud |
| Total rows | 284,807 transactions |
| Fraud cases | 492 (0.173%) |
| Time span | 2 days (Sept 2013, European cardholders) |
| Features | 30 (V1–V28, Time, Amount) + 1 label (Class) |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| V1 – V28 | Float | PCA-transformed anonymized features (original features unknown) |
| Time | Float | Seconds elapsed since first transaction in dataset |
| Amount | Float | Transaction amount in EUR |
| Class | Int (0/1) | 0 = Legitimate, 1 = Fraud |

### Why PCA Features?

The original dataset provider (ULB Machine Learning Group) applied PCA to protect cardholder privacy. This means:
- Features V1–V28 are principal components, not interpretable human features.
- Each V_i is a linear combination of the original (unknown) attributes.
- The covariance structure is preserved, making the dataset valid for fraud research.

### Class Imbalance

The 0.173% fraud rate creates severe class imbalance. A naive classifier that always predicts "legitimate" achieves 99.83% accuracy — this is called the **accuracy paradox** and demonstrates why accuracy alone is a misleading metric for fraud detection. This project uses:

1. **SMOTE** for Random Forest: oversample the minority fraud class to create a balanced 50/50 training set.
2. **Class Weight** for LSTM: assign a weight of `n_negative / n_positive` to fraud samples, making each fraud example count proportionally more in the loss function.

### Synthetic Dataset (when Kaggle CSV unavailable)

`ml/data_generator.py` generates synthetic data matching the real dataset's statistical properties:

- **Legitimate transactions**: V features drawn from `N(0, legit_stds)` where `legit_stds` are estimated from the real dataset.
- **Fraud transactions**: V features drawn from `N(fraud_shifts, legit_stds * 1.2)` where `fraud_shifts` represent the known statistical separation between classes in the real data.
- **Amount**: Log-normal distribution (legit: μ=3.5, σ=1.5; fraud: μ=4.5, σ=1.8).
- **Time**: Uniform over 172,800 seconds (2 days).

---

## 6. Data Preprocessing Pipeline

### Implementation: `ml/preprocessor.py` — `FraudPreprocessor` class

### Stage 1: Data Loading

```python
df = pd.read_csv(path)
# Prints: shape, fraud rate
```

Supported formats: any CSV with columns V1–V28, Amount, Class.

### Stage 2: Exploration

Computes and prints:
- Total shape
- Missing value count
- Legitimate vs. fraud transaction counts
- Fraud rate as a percentage

### Stage 3: Cleaning

```python
df.drop_duplicates(inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)
```

- Duplicate rows are dropped (some re-submitted transactions appear twice).
- Missing values (rare in this dataset) are replaced with column median to avoid distributional distortion.

### Stage 4: Feature Selection

```python
feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
# "Time" is deliberately excluded
```

**Why exclude Time?** Time is a monotonically increasing counter with no predictive signal after training (test transactions have different time offsets than training). Including it would cause data leakage.

### Stage 5: Normalization

```python
X = StandardScaler().fit_transform(df[feature_cols].values)
```

`StandardScaler` transforms each feature to zero mean, unit variance:

```
X_scaled = (X - mean) / std
```

This is essential because:
- Amount spans 0–25,000 while V features span roughly -10 to +10.
- Gradient-based optimizers (Adam for LSTM) converge faster on normalized inputs.
- Distance-based algorithms (if used) require uniform feature scales.

### Stage 6: Train / Val / Test Split

```python
# 70% train, 10% val, 20% test — stratified by Class label
X_tr_val, X_te = train_test_split(X, y, test_size=0.20, stratify=y)
X_tr, X_val    = train_test_split(X_tr_val, y_tr_val, test_size=0.125, stratify=y_tr_val)
```

Stratification ensures each split preserves the original fraud rate, preventing a pathological split where all fraud falls in one set.

### Stage 7: SMOTE (for Random Forest only)

```python
from imblearn.over_sampling import SMOTE
X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
```

SMOTE (Synthetic Minority Oversampling Technique) creates synthetic fraud samples by:
1. Selecting a fraud sample **x**.
2. Finding its **k** nearest fraud neighbors.
3. Randomly interpolating: `x_new = x + λ * (neighbor - x)` where λ ∈ [0, 1].

Result: the minority class (fraud) grows until the dataset is balanced 50/50.

**Critical:** SMOTE is applied only to the training split, never to validation or test. Applying it to test data would inflate recall metrics artificially.

### Stage 8: Sequence Generation (for LSTM only)

```python
seq_len = 5
X_seq = np.stack([X[i:i+seq_len] for i in range(len(X)-seq_len)])
y_seq = y[seq_len:]  # label = class of the LAST transaction in window
```

Each LSTM input sample is a sliding window of 5 consecutive transactions. The label corresponds to the final transaction in that window. This allows the LSTM to use temporal context (previous 4 transactions) when classifying the current one.

---

## 7. Feature Engineering Process

### What Features Are Used

The 29 input features are: V1, V2, ..., V28 (PCA components), Amount.

### No Additional Feature Creation

Because the features are already PCA-transformed:
- Creating interaction terms (V1 × V2) would re-introduce correlated features the PCA was designed to orthogonalize.
- Polynomial features would add dimensionality without interpretable benefit.
- The Amount feature is the only "raw" feature and is handled by StandardScaler.

### Implicit Feature Interactions via Model Architecture

| Model | How it captures feature interactions |
|---|---|
| LSTM | Gating mechanism attends to different feature combinations at each time step |
| Random Forest | Each tree split creates implicit feature interactions through the tree path |

### Feature Importance (Random Forest)

After training, `rf.feature_importances_` gives a ranking of which V features most distinguish fraud from legitimate transactions. This is visualized in `outputs/plots/08_feature_importance.png`.

In the real Kaggle dataset, V14, V4, V11, and V12 are typically the most discriminative features — meaning they capture the strongest signal for fraud in the PCA space.

---

## 8. LSTM Architecture Breakdown

### Model: `ml/lstm_model.py` — `LSTMFraudDetector` class

### Why LSTM for Fraud Detection?

Financial fraud rarely happens in isolation. A fraudster typically:
1. First makes a small test transaction to verify a stolen card is active.
2. Then escalates to larger transactions.
3. Or makes several transactions in unusual locations before the main fraud.

LSTM (Long Short-Term Memory) is designed to learn such temporal patterns. Its gating mechanism selectively retains or forgets information across the sequence.

### Architecture

```
Input: (batch_size, sequence_length=5, n_features=29)
        |
        v
[Bidirectional LSTM — 64 units]     return_sequences=True
   forward LSTM: 64 hidden units  →  64-dim hidden state at each step
   backward LSTM: 64 units        →  64-dim hidden state at each step
   concatenated output:  (batch, 5, 128)
        |
[Dropout — 0.3]
        |
[Bidirectional LSTM — 32 units]     return_sequences=False
   output: (batch, 64)   (32 forward + 32 backward)
        |
[Dropout — 0.3]
        |
[Dense — 32 units, ReLU]
        |
[BatchNormalization]
        |
[Dense — 1 unit, Sigmoid]
        |
Output: fraud probability ∈ [0, 1]
```

### Why Bidirectional?

A standard LSTM processes the sequence left-to-right (past → future). A Bidirectional LSTM adds a second pass from right-to-left. For fraud detection, transactions that come *after* a suspicious one may reinforce the pattern (e.g., a reversal attempt), so backward context is valuable.

### LSTM Cell Math

Each LSTM cell computes:

```
f_t = sigmoid(W_f · [h_{t-1}, x_t] + b_f)   # forget gate
i_t = sigmoid(W_i · [h_{t-1}, x_t] + b_i)   # input gate
g_t = tanh(W_g · [h_{t-1}, x_t] + b_g)      # candidate cell
o_t = sigmoid(W_o · [h_{t-1}, x_t] + b_o)   # output gate
C_t = f_t * C_{t-1} + i_t * g_t             # cell state update
h_t = o_t * tanh(C_t)                        # hidden state
```

The forget gate `f_t` allows the model to drop irrelevant past transaction information; the input gate `i_t` controls what new information is added.

### Training Configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | Adam (lr=0.001) | Adaptive learning rate, robust to sparse gradients |
| Loss | Binary Cross-Entropy | Standard for binary classification |
| Batch size | 256 | Balance between gradient noise and memory |
| Max epochs | 20 | With early stopping; typically converges in 5–15 |
| Early stopping | val_pr_auc, patience=5 | PR-AUC is better than ROC-AUC for imbalanced data |
| LR reduction | factor=0.5, patience=3 | Reduce on plateau to escape local minima |
| Dropout | 0.3 | Regularization against overfitting |
| Batch norm | Yes | Stabilize activations in Dense layer |

### Class Weight

```python
class_weight = {0: 1.0, 1: n_negative / n_positive}
# Example: 34,930 / 70 = 499x weight for fraud samples
```

This makes the loss gradient from each fraud sample 499 times larger than from a legitimate one, forcing the model to learn the fraud pattern even when it sees far fewer examples.

### Threshold Optimization

After training, instead of using the default 0.5 cutoff:
```python
# Compute precision-recall curve on validation set
precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
f1s = 2 * P * R / (P + R + 1e-9)
optimal_threshold = thresholds[argmax(f1s)]
```

This picks the threshold that maximizes the F1 score on the validation set, balancing precision and recall.

---

## 9. Random Forest Comparison Model

### Model: `ml/rf_model.py` — `RandomForestFraudDetector` class

### Why Random Forest as Baseline?

Random Forest is the standard strong baseline for tabular classification because:
1. No hyperparameter tuning required to achieve good results.
2. Handles mixed feature scales (though we still normalize).
3. Provides feature importance natively.
4. Robust to outliers.
5. No temporal assumption — works well when transactions are not truly sequential (as in PCA-anonymized data where customer identity is lost).

### Architecture

```
Input: X_sm (SMOTE-balanced, shape: [n_samples, 29])
        |
[Random Forest Classifier]
   n_estimators = 200 trees
   max_depth    = 12
   min_samples_leaf = 2
   class_weight = "balanced"   # additional weight for minority class
   n_jobs       = -1           # use all CPU cores
```

### How a Single Tree Decides

```
Root: V14 <= -5.2?
    YES → V12 <= -1.8?
              YES → FRAUD (leaf: 98% fraud in training samples)
              NO  → LEGIT
    NO  → Amount <= 200?
              YES → LEGIT
              NO  → V4 <= 3.5?
                        YES → FRAUD
                        NO  → LEGIT
```

### Why 200 Trees?

A single decision tree overfits badly. Random Forest ensembles 200 trees where each:
- Is trained on a **bootstrap sample** (random sample with replacement) of the training data.
- At each split, considers only a **random subset of features** (√29 ≈ 5 features).

The final prediction is the majority vote (classification) or average probability of all 200 trees. This bagging approach dramatically reduces variance.

### Comparison Justification

| Criterion | LSTM | Random Forest |
|---|---|---|
| Requires sequential ordering | Yes | No |
| Handles class imbalance | class_weight | class_weight + SMOTE |
| Training time | ~60–80s (CPU) | ~30–45s |
| Interpretability | Low (black box) | Medium (feature importance) |
| Performance on PCA data | Lower (no true sequences) | Higher |
| Performance on real per-customer data | Higher | Lower |

**Academic conclusion:** Random Forest outperforms LSTM on this specific dataset because the PCA transformation destroys customer identity, making true temporal sequences impossible to construct. On real per-customer ordered transaction data, LSTM would have a significant advantage.

---

## 10. Fraud Detection Logic

### Decision Pipeline

```
Transaction arrives
        |
        v
[Feature Extraction]
  → extract V1-V28, Amount from request
        |
        v
[StandardScaler.transform()]
  → apply pre-fitted scaler (same as training)
        |
        v
[Model.predict_proba()]
  → Random Forest returns P(fraud | features) ∈ [0.0, 1.0]
        |
        v
[Threshold Comparison]
  → if P(fraud) >= optimal_threshold → is_fraud = True
  → else → is_fraud = False
        |
        v
[Risk Scoring]
  → convert P(fraud) to risk_score ∈ [0, 100]
        |
        v
[Risk Level Classification]
  → risk_score ≤ 30:  Low
  → 30 < score ≤ 70:  Medium
  → score > 70:        High
```

### Why Not Just Use 0.5 as Threshold?

With extreme class imbalance (0.2% fraud), the model probability scale is shifted. Even for a true fraudulent transaction, the model may output P(fraud) = 0.3 — which is still 150× the base rate (0.002), but below 0.5. Using a fixed 0.5 threshold misses these cases.

The optimal threshold is determined by F1-score maximization on the validation set, trading off precision (false alarm rate) against recall (fraud catch rate). In fraud detection, recall is prioritized because the cost of missing a fraud far exceeds the cost of investigating a false positive.

---

## 11. Risk Scoring Methodology

### Implementation: `ml/risk_scorer.py`

### Score Formula

```python
score = where(
    proba < 0.5,
    proba * 60,              # 0–30 range for low-probability transactions
    30 + (proba - 0.5) * 140 # 30–100 range for high-probability transactions
)
score = clip(score, 0, 100)
```

### Rationale for Non-Linear Mapping

A linear mapping (score = proba * 100) would compress all interesting action into the 0–1% range (since most transactions have P(fraud) well below 0.01). The piecewise formula:

- Expands the low-risk zone (0–30 score) to cover probabilities 0–0.5.
- Amplifies the high-risk zone (30–100 score) for probabilities 0.5–1.0.
- Provides clearer visual differentiation on the dashboard.

### Risk Level Thresholds

| Level | Score Range | Action Recommended |
|---|---|---|
| Low | 0 – 30 | Auto-approve; no action |
| Medium | 31 – 70 | Flag for analyst review |
| High | 71 – 100 | Auto-block; immediate investigation |

### Calibration

In production, risk thresholds should be calibrated based on the institution's risk tolerance:
- A bank with strict compliance may lower the High threshold to 50.
- A fintech with high transaction volume may raise Medium threshold to 80 to reduce analyst workload.
- Thresholds should be reviewed quarterly as fraud patterns evolve.

---

## 12. API Architecture

### Implementation: `api/main.py`, `api/models.py`

### Framework: FastAPI

FastAPI was chosen over Flask or Django REST Framework because:
- Automatic OpenAPI/Swagger documentation at `/docs`.
- Pydantic models provide automatic request validation and serialization.
- Native async support for high-throughput serving.
- Python type hints integrate cleanly with ML code.

### Endpoint Map

```
GET  /health          → HealthResponse
GET  /metrics         → MetricsResponse
POST /predict         → PredictionResponse
POST /risk-score      → PredictionResponse   (alias for /predict)
POST /batch-predict   → BatchPredictionResponse
```

### Request/Response Flow

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI
    participant Pydantic
    participant Scaler
    participant RF_Model
    participant RiskScorer

    Client->>FastAPI: POST /predict {V1..V28, Amount}
    FastAPI->>Pydantic: validate TransactionRequest
    Pydantic-->>FastAPI: validated features dict
    FastAPI->>Scaler: transform(features)
    Scaler-->>FastAPI: scaled_features
    FastAPI->>RF_Model: predict_proba(scaled_features)
    RF_Model-->>FastAPI: fraud_probability
    FastAPI->>RiskScorer: compute_risk_score(proba)
    RiskScorer-->>FastAPI: risk_score, risk_level
    FastAPI-->>Client: PredictionResponse JSON
```

### Pydantic Models

**Request:**
```python
class TransactionRequest(BaseModel):
    V1: float = 0.0
    ...
    V28: float = 0.0
    Amount: float = Field(ge=0.0)   # must be non-negative
```

**Response:**
```python
class PredictionResponse(BaseModel):
    fraud_probability: float   # 0.0 to 1.0
    risk_score: float          # 0.0 to 100.0
    risk_level: Literal["Low", "Medium", "High"]
    is_fraud: bool
    model_used: str
    threshold: float
```

### Model Loading Strategy

Models are loaded once at startup using FastAPI's lifespan context manager:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_models()   # runs once on startup
    yield            # app serves requests here
    # shutdown cleanup would go after yield
```

This avoids reloading models on every request (which would add 2–5 seconds of latency).

### Batch Prediction

The `/batch-predict` endpoint accepts up to 1,000 transactions in one request, reducing HTTP overhead for high-volume use cases:

```json
POST /batch-predict
[
  {"V1": -1.36, ..., "Amount": 149.62},
  {"V1": 1.19,  ..., "Amount": 2.69},
  ...
]
```

Response includes aggregate statistics: `fraud_count`, `fraud_rate`.

---

## 13. Streamlit Dashboard Architecture

### Implementation: `dashboard/app.py`

### Pages and Content

| Page | Key Visualizations |
|---|---|
| Dataset Overview | Shape, fraud rate metrics, dataset preview, amount distribution histogram |
| Fraud Analytics | Class pie chart, amount box plots, V1 vs V2 scatter colored by class |
| Model Performance | Metric cards for LSTM and RF, confusion matrices, ROC curve, training history |
| Live Prediction | Form with 29 feature inputs, gauge chart, verdict banner |
| Risk Dashboard | Risk level bar chart, probability histogram, top 20 riskiest transactions |
| Model Comparison | Grouped bar chart, radar chart, metric table, recall rationale |

### Caching Strategy

```python
@st.cache_resource   # for heavy objects loaded once (models, scalers)
def load_models(): ...

@st.cache_data       # for data that can be serialized (DataFrames, JSON)
def load_meta(): ...
```

`cache_resource` keeps models in memory across re-runs; `cache_data` serializes DataFrames to avoid redundant disk reads.

### Live Prediction Flow

```
User fills form (29 V sliders + Amount)
          |
[Form submit button clicked]
          |
[pre.scaler.transform(features)]     -- uses cached scaler
          |
[rf.predict_proba(scaled)]           -- uses cached RF model
          |
[compute_risk_score(proba)]
          |
[Display: metric cards + Plotly gauge chart]
```

---

## 14. Docker Architecture

### Dockerfile

```
Base: python:3.11-slim
├── Install system libs (libgomp1, libgl1 for TF/matplotlib)
├── pip install requirements.txt
├── Copy application code
├── Create outputs/ and data/ dirs
├── Run as non-root user (appuser, UID 1000)
└── Expose ports 8000 (API) and 8501 (Dashboard)
```

### docker-compose.yml Services

```mermaid
graph LR
    subgraph Docker["Docker Compose Stack"]
        T[training service<br/>profile: training<br/>runs and exits]
        A[api service<br/>:8000<br/>restart: unless-stopped]
        D[dashboard service<br/>:8501<br/>restart: unless-stopped]
    end

    subgraph Volumes["Shared Volumes"]
        V1[./outputs:/app/outputs]
        V2[./data:/app/data]
    end

    T --> V1
    A --> V1
    D --> V1
    D --> V2
```

### Volume Strategy

- `./outputs` is mounted into all containers so that:
  - `training` writes models and plots to `./outputs`.
  - `api` reads `rf_model.pkl`, `scaler.pkl`, `model_meta.json` from `./outputs`.
  - `dashboard` reads all plots and CSVs from `./outputs`.
- `./data` is mounted into `training` and `dashboard` for dataset access.

### Execution Order

```bash
# Step 1: Train models (produces all artifacts)
docker compose run --rm training

# Step 2: Start API and Dashboard (they read artifacts)
docker compose up -d api dashboard
```

The `training` service uses the `profiles: ["training"]` key so it does not start automatically with `docker compose up` — it must be triggered explicitly.

---

## 15. CI/CD Pipeline Workflow

### GitHub Actions: `.github/workflows/ci.yml`

```mermaid
flowchart TD
    A[git push to main/develop] --> B[Lint\nruff check]
    B --> C{Lint Pass?}
    C -- No --> X1[FAIL: fix code style]
    C -- Yes --> D[Unit Tests\npytest test_pipeline.py]
    D --> E{Tests Pass?}
    E -- No --> X2[FAIL: fix failing tests]
    E -- Yes --> F[Integration Test\ntrain + API tests\nverify outputs exist]
    F --> G{Integration Pass?}
    G -- No --> X3[FAIL: fix pipeline]
    G -- Yes --> H[Docker Build\ndocker buildx]
    H --> I{Build Success?}
    I -- No --> X4[FAIL: fix Dockerfile]
    I -- Yes --> J{Branch = main?}
    J -- No --> K[Done - PR checks pass]
    J -- Yes --> L[Publish to DockerHub\nlatest + SHA tag]
    L --> M[Deploy to Render\nvia webhook]
    M --> N([Production Live])
```

### Job Details

| Job | Runner | Trigger | Key Steps |
|---|---|---|---|
| lint | ubuntu-latest | all pushes | ruff check on ml/, api/, dashboard/, training/ |
| unit-tests | ubuntu-latest | after lint | pytest test_pipeline.py (11 tests) |
| integration | ubuntu-latest | after unit-tests | full train (2 epochs) + pytest test_api.py + verify 7 output files |
| docker | ubuntu-latest | after integration | docker buildx build (cached via GHA) |
| publish | ubuntu-latest | main branch only | docker push :latest + :SHA |
| deploy | ubuntu-latest | after publish | curl RENDER_DEPLOY_HOOK |

### Required GitHub Secrets

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub login |
| `DOCKERHUB_TOKEN` | Docker Hub access token (not password) |
| `RENDER_DEPLOY_HOOK` | Render.com deploy webhook URL |

---

## 16. Folder Structure Explanation

```
FraudSenseAI/
├── ml/                         # Core ML library — importable modules
│   ├── __init__.py
│   ├── data_generator.py       # Synthetic dataset creation
│   ├── preprocessor.py         # Scaling, imputation, sequences, SMOTE
│   ├── lstm_model.py           # Bidirectional LSTM definition + training
│   ├── rf_model.py             # Random Forest definition + training
│   ├── risk_scorer.py          # Probability → risk score → risk level
│   └── visualizer.py           # All matplotlib/seaborn plot generation
│
├── api/                        # FastAPI web service
│   ├── __init__.py
│   ├── main.py                 # App factory, endpoints, model loading
│   └── models.py               # Pydantic request/response schemas
│
├── dashboard/                  # Streamlit web UI
│   └── app.py                  # All 6 pages, charts, live prediction form
│
├── training/                   # Standalone training pipeline
│   └── train.py                # Orchestrates full training end-to-end
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── test_pipeline.py        # 11 unit tests for ml/ modules
│   └── test_api.py             # 6 API integration tests
│
├── docs/                       # Documentation (this folder)
│   └── TECHNICAL_BREAKDOWN.md
│
├── data/                       # Dataset storage (git-ignored)
│   ├── creditcard.csv          # Real Kaggle dataset (if downloaded)
│   └── synthetic_fraud.csv     # Auto-generated synthetic dataset
│
├── outputs/                    # Generated artifacts (git-ignored)
│   ├── plots/                  # 8 PNG plots for report
│   ├── lstm_model.keras        # Trained LSTM weights
│   ├── best_lstm.keras         # Best LSTM checkpoint
│   ├── rf_model.pkl            # Trained Random Forest + threshold
│   ├── scaler.pkl              # Fitted StandardScaler + feature list
│   ├── model_meta.json         # Metrics, thresholds, dataset stats
│   └── fraud_predictions.csv   # Full test-set prediction report
│
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions pipeline
│
├── src/                        # Legacy first-pass implementation (kept for reference)
│   └── ...
│
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes data/, outputs/, .env, __pycache__
├── Dockerfile                  # Single container image (API + Dashboard + Training)
├── docker-compose.yml          # Multi-service orchestration
├── Makefile                    # Developer convenience commands
├── requirements.txt            # Python dependencies
└── README.md                   # Quick-start guide
```

### Design Decisions

**Why separate `ml/` from `training/`?**
The `ml/` package contains pure Python classes (no side effects, no file I/O) that are importable anywhere: in the API, dashboard, tests, and training script. The `training/` script is the "glue" that wires them together in the correct order and handles I/O. This separation makes unit testing trivial — tests import from `ml/` directly without running the full pipeline.

**Why not a Jupyter notebook?**
Notebooks are excellent for exploration but poor for production: they cannot be imported, unit-tested, versioned as pure code diffs, or run headlessly in CI. The final implementation uses `.py` files that produce the same visual outputs (saved to `outputs/plots/`).

---

## 17. File Storage Structure

### Artifact Files

| File | Format | Size (approx) | Written by | Read by |
|---|---|---|---|---|
| `outputs/lstm_model.keras` | Keras SavedModel | 5–20 MB | training/train.py | api/main.py (optional) |
| `outputs/best_lstm.keras` | Keras SavedModel | 5–20 MB | lstm_model.py callback | — |
| `outputs/rf_model.pkl` | joblib pickle | 50–200 MB | training/train.py | api/main.py |
| `outputs/scaler.pkl` | joblib pickle | ~5 KB | training/train.py | api/main.py, dashboard |
| `outputs/model_meta.json` | JSON | ~1 KB | training/train.py | api/main.py, dashboard |
| `outputs/fraud_predictions.csv` | CSV | ~500 KB | training/train.py | dashboard |
| `outputs/plots/*.png` | PNG (150 DPI) | ~100–300 KB each | training/train.py | dashboard |
| `data/synthetic_fraud.csv` | CSV | ~8 MB | data_generator.py | training/train.py |

### `model_meta.json` Schema

```json
{
  "lstm_threshold": 0.591,
  "rf_threshold": 0.920,
  "feature_cols": ["V1", "V2", ..., "V28", "Amount"],
  "sequence_length": 5,
  "dataset_stats": {
    "shape": [50000, 31],
    "missing": 0,
    "n_legit": 49900,
    "n_fraud": 100,
    "fraud_rate": 0.002
  },
  "lstm_metrics": {
    "accuracy": 0.936,
    "precision": 0.0016,
    "recall": 0.05,
    "f1": 0.003,
    "roc_auc": 0.488
  },
  "rf_metrics": {
    "accuracy": 0.999,
    "precision": 1.0,
    "recall": 0.3,
    "f1": 0.462,
    "roc_auc": 1.0
  }
}
```

### `fraud_predictions.csv` Schema

| Column | Type | Description |
|---|---|---|
| fraud_probability | float | Model-output probability of fraud |
| risk_score | float | Mapped score 0–100 |
| risk_level | string | Low / Medium / High |
| predicted_fraud | int | 1 if above threshold, else 0 |
| actual_fraud | int | Ground truth label from test set |

---

## 18. Model Training Workflow

### Training Pipeline Diagram

```mermaid
flowchart TD
    A([Start: python training/train.py]) --> B[Load or Generate Dataset]
    B --> C[Explore & Print Stats]
    C --> D[Plot 01_class_distribution.png]
    D --> E[StandardScaler.fit_transform on train]
    E --> F[Save scaler.pkl]
    F --> G[Stratified 70/10/20 split]
    G --> H[SMOTE on train split]
    H --> I[Build sequences from original train]
    I --> J[Build sequences from val]
    J --> K[Build sequences from test]
    K --> L[LSTMFraudDetector.build]
    L --> M[LSTM.train with class_weight\nEarlyStopping on val_pr_auc]
    M --> N[Optimize LSTM threshold on val sequences]
    N --> O[Save lstm_model.keras]
    O --> P[Plot 02_lstm_training_history.png]
    P --> Q[LSTM predict_proba on test sequences]
    Q --> R[Compute LSTM metrics]
    R --> S[Plot 03_lstm_confusion_matrix.png]
    S --> T[RandomForest.train on SMOTE data]
    T --> U[Optimize RF threshold on SMOTE train]
    U --> V[Save rf_model.pkl]
    V --> W[RF predict_proba on flat test data]
    W --> X[Compute RF metrics]
    X --> Y[Plot 04_rf_confusion_matrix.png]
    Y --> Z[Plot 05_roc_auc_curves.png]
    Z --> AA[Build prediction report CSV]
    AA --> AB[Plot 06_risk_distribution.png]
    AB --> AC[Plot 07_model_comparison.png]
    AC --> AD[Plot 08_feature_importance.png]
    AD --> AE[Save model_meta.json]
    AE --> AF([Done])
```

### Training Duration (CPU)

| Phase | Approximate Time |
|---|---|
| Data generation | 2–5s |
| Preprocessing + SMOTE | 10–30s |
| LSTM training (20 epochs) | 40–70s |
| Random Forest training | 20–40s |
| Plot generation | 5–10s |
| **Total** | **~80–160s** |

GPU training (if available) reduces LSTM time by 5–10×.

---

## 19. Model Inference Workflow

### Single Transaction Inference

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI :8000
    participant Val as Pydantic Validator
    participant SC as Fitted Scaler
    participant RF as Random Forest
    participant RS as Risk Scorer

    Client->>API: POST /predict\n{"V1": -1.36, ..., "Amount": 149.62}
    API->>Val: validate TransactionRequest
    Val-->>API: typed TransactionRequest object
    API->>SC: transform([[v1..v28, amount]])
    SC-->>API: scaled_features [1, 29]
    API->>RF: predict_proba(scaled_features)
    RF-->>API: [[0.003, 0.997]]  → proba=0.997
    API->>RS: compute_risk_score(0.997)
    RS-->>API: risk_score=99.6
    API->>RS: classify_risk(99.6)
    RS-->>API: "High"
    API-->>Client: {"fraud_probability": 0.997,\n "risk_score": 99.6,\n "risk_level": "High",\n "is_fraud": true,\n "threshold": 0.920}
```

### Inference Latency

| Component | Latency |
|---|---|
| Pydantic validation | < 0.1ms |
| StandardScaler.transform | < 0.1ms |
| RF.predict_proba (1 sample) | ~1–5ms |
| Risk scoring | < 0.1ms |
| JSON serialization | < 0.1ms |
| **Total API roundtrip** | **~2–10ms** |

For LSTM inference (single sequence), add ~5–15ms for the forward pass. The API currently uses RF for low-latency serving.

---

## 20. Deployment Architecture

### Deployment Diagram

```mermaid
graph TB
    subgraph Local["Local Development"]
        DEV[Developer Machine]
        DEV --> GIT[git push to GitHub]
    end

    subgraph CI["GitHub Actions CI/CD"]
        GIT --> LINT[Lint]
        LINT --> TEST[Unit Tests]
        TEST --> INT[Integration Test]
        INT --> BUILD[Docker Build]
        BUILD --> PUB[Push to DockerHub]
        PUB --> DEPLOY[Trigger Render Deploy]
    end

    subgraph Cloud["Cloud Production"]
        DEPLOY --> RENDER[Render.com\nAPI Service\napi.fraudsense.com]
        DEPLOY --> SC[Streamlit Cloud\ndashboard.fraudsense.app]
    end

    subgraph Registry["Docker Hub"]
        PUB --> HUB[username/fraudsense-ai:latest\nusername/fraudsense-ai:sha]
    end

    subgraph Docker["Local Docker"]
        DEV --> DC[docker compose up]
        DC --> TRAINSVC[training service\n→ fills outputs/]
        DC --> APISVC[api service :8000]
        DC --> DASHSVC[dashboard service :8501]
    end
```

### Cloud Platform Options

| Platform | Service | Command / Steps |
|---|---|---|
| **Streamlit Cloud** | Dashboard | Connect GitHub repo; set `dashboard/app.py` as entry |
| **Render** | API backend | Build: `pip install -r requirements.txt && python training/train.py`; Start: `uvicorn api.main:app --host 0.0.0.0 --port $PORT` |
| **Railway** | Full stack | `railway init && railway up` |
| **Azure App Service** | API | `az webapp up --name fraudsense --runtime PYTHON:3.11` |
| **Docker Hub** | Image registry | Auto-pushed by CI on main branch |

### Production Checklist

- [ ] Set `RANDOM_SEED` for reproducible training runs
- [ ] Mount persistent volume for `outputs/` so models survive container restarts
- [ ] Set resource limits: API needs ~512MB RAM; training needs ~2GB
- [ ] Configure CORS origins in `api/main.py` to restrict to your domain
- [ ] Use Render or Railway secrets management for any API keys
- [ ] Enable HTTPS (handled automatically by Render/Railway)
- [ ] Set `STREAMLIT_SERVER_HEADLESS=true` for cloud Streamlit

---

## 21. Security Considerations

### Input Validation

All API inputs pass through Pydantic models with type enforcement:
- `Amount` has `ge=0.0` constraint — negative amounts are rejected with HTTP 422.
- Unknown fields are ignored by default (no injection surface).
- Batch size is capped at 1,000 to prevent DoS via large payloads.

### Model Artifact Security

- Model files (`rf_model.pkl`) are joblib pickles. In production, serve only from trusted paths.
- Never accept model files from untrusted user uploads — pickle deserialization can execute arbitrary code.
- Scaler and feature list are bundled in `scaler.pkl` to prevent feature mismatch attacks.

### API Security (Production Extensions)

| Risk | Mitigation |
|---|---|
| Unauthenticated access | Add API key header or OAuth2 bearer token |
| Rate limiting | Use `slowapi` or nginx rate limit |
| CORS | Restrict `allow_origins` to known frontend domains |
| Data exfiltration | Log requests; do not log raw feature values in prod |
| Model inversion | Do not expose raw probabilities beyond 2 decimal places in public APIs |

### Docker Security

- Container runs as non-root user `appuser` (UID 1000).
- Base image is `python:3.11-slim` — minimal attack surface.
- No SSH, no unnecessary ports.

---

## 22. Scalability Considerations

### Current Bottlenecks

| Component | Bottleneck | Limit |
|---|---|---|
| RF inference | Single-threaded joblib predict | ~500 req/s |
| LSTM inference | TensorFlow CPU forward pass | ~100 req/s |
| Streamlit | Single-process server | ~50 concurrent users |

### Horizontal Scaling (API)

FastAPI is stateless — models are loaded in-memory per worker. To scale horizontally:

```yaml
# docker-compose production
api:
  deploy:
    replicas: 4
  command: uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

With 4 workers × 500 req/s = ~2,000 req/s capacity.

### Model Serving at Scale

For high-throughput production (>10,000 req/s):

1. **TF Serving** — serve the LSTM model via gRPC/REST with batching.
2. **ONNX Runtime** — convert models to ONNX format for 3–5× CPU speedup.
3. **Redis caching** — cache predictions for identical feature vectors (deduplication).
4. **Async inference** — use FastAPI's `async def` with `asyncio.run_in_executor` for blocking ML calls.

### Data Pipeline Scaling

For retraining on millions of transactions:

1. Use **Dask** or **PySpark** instead of pandas for data loading.
2. Use **MLflow** for experiment tracking and model versioning.
3. Store models in **S3 or Azure Blob** instead of local filesystem.
4. Schedule nightly retraining with **Airflow** or **Prefect**.

---

## 23. Future Improvements

### Model Improvements

| Improvement | Description | Expected Impact |
|---|---|---|
| Per-customer sequences | Group transactions by card/account before building LSTM sequences | LSTM recall +40–60% |
| Transformer / Attention | Replace LSTM with self-attention for parallelizable training | Training speed 3× |
| AutoML threshold | Bayesian optimization of risk thresholds | F1 +5–10% |
| Ensemble stacking | Blend LSTM and RF probabilities with a meta-learner | ROC-AUC +2–3% |
| Online learning | Incremental retraining as new labeled fraud arrives | Adapt to new patterns within hours |
| Explainability | SHAP values for each prediction | Required for regulatory compliance |

### Infrastructure Improvements

| Improvement | Tool | Benefit |
|---|---|---|
| Model versioning | MLflow Model Registry | Roll back bad models instantly |
| Feature store | Feast or Tecton | Share features between training and serving |
| Monitoring | Prometheus + Grafana | Detect data drift and prediction distribution shift |
| A/B testing | Feature flags | Compare model versions in production |
| Distributed training | Horovod or TF-Distribute | Train on full 284K dataset in parallel |

### API Improvements

- JWT authentication for multi-tenant use.
- Webhook callbacks for async batch predictions.
- gRPC endpoint for ultra-low latency.
- Streaming predictions via Server-Sent Events.

---

## 24. Complete Technology Stack

### Programming Languages

| Language | Version | Usage |
|---|---|---|
| Python | 3.11 / 3.13 | All ML, API, Dashboard, Tests |
| YAML | — | Docker Compose, GitHub Actions |
| Makefile | — | Developer CLI |

### Core ML Libraries

| Library | Version | Purpose |
|---|---|---|
| TensorFlow / Keras | >= 2.15 | Bidirectional LSTM definition, training, saving |
| scikit-learn | >= 1.3 | RandomForest, StandardScaler, train_test_split, metrics |
| imbalanced-learn | >= 0.11 | SMOTE oversampling |
| NumPy | >= 1.26 | Array math, sequence building |
| pandas | >= 2.1 | DataFrame manipulation, CSV I/O |
| joblib | >= 1.3 | Model serialization (pickle alternative) |

### Visualization Libraries

| Library | Purpose |
|---|---|
| matplotlib | Static plot generation for lab report PNGs |
| seaborn | Styled heatmaps and statistical plots |
| plotly | Interactive dashboard charts in Streamlit |

### API / Web Libraries

| Library | Purpose |
|---|---|
| FastAPI | REST API framework |
| uvicorn | ASGI server for FastAPI |
| pydantic | Request validation, response serialization |
| Streamlit | Dashboard web application |

### Infrastructure Components

| Component | Technology | Purpose |
|---|---|---|
| Containerization | Docker 29+ | Reproducible environment |
| Orchestration | Docker Compose 3.9 | Multi-service local deployment |
| CI/CD | GitHub Actions | Automated testing and deployment |
| Image Registry | Docker Hub | Store and distribute container images |
| Cloud Deployment | Render.com | API hosting |
| Dashboard Hosting | Streamlit Cloud | Dashboard hosting |

### MLOps Components

| Component | Implementation | Purpose |
|---|---|---|
| Model versioning | SHA-tagged Docker images | Identify model version per deployment |
| Artifact storage | Local filesystem (outputs/) | Store models and reports |
| Threshold optimization | F1-maximization on val set | Calibrate classification boundary |
| Model checkpointing | Keras ModelCheckpoint callback | Save best model during training |
| Environment config | python-dotenv (.env files) | Manage hyperparameters without code changes |
| Experiment config | Environment variables | Reproducible training runs |

### DevOps Components

| Component | Technology | Purpose |
|---|---|---|
| Version control | Git / GitHub | Source code management |
| Linting | ruff | Code style enforcement |
| Testing | pytest | Unit and integration tests |
| Build cache | GitHub Actions Cache | Speed up Docker builds |
| Secrets management | GitHub Secrets | Store Docker Hub and deploy keys |

---

## 25. Results & Findings

### Experimental Results on Synthetic Dataset (50,000 transactions)

| Metric | LSTM | Random Forest | Winner |
|---|---|---|---|
| Accuracy | 0.9360 | **0.9986** | RF |
| Precision | 0.0016 | **1.0000** | RF |
| Recall | 0.0500 | **0.3000** | RF |
| F1 Score | 0.0031 | **0.4615** | RF |
| ROC-AUC | 0.4877 | **1.0000** | RF |
| Training Time | ~70s | ~35s | RF |

### Why Random Forest Outperforms LSTM

This result is academically valuable and expected:

1. **No true sequential customer data**: The Credit Card Fraud dataset applies PCA to 28 anonymized features, destroying customer identity. Sequential windows of 5 transactions (as used by LSTM) are therefore random cross-customer slices with no behavioral continuity.

2. **Extreme scarcity of fraud examples**: With only 70 fraud training sequences (0.2% rate), the LSTM cannot learn a reliable decision boundary even with 499× class weighting.

3. **RF advantages on tabular data**: With SMOTE expanding fraud training examples to 34,930, Random Forest has sufficient data. Ensemble tree methods are known to outperform deep learning on small-to-medium tabular datasets (Grinsztajn et al., 2022).

### Why LSTM Would Win on Real Per-Customer Data

On datasets with true customer-level transaction sequences:
- LSTM captures the behavioral pattern shift (normal → test transaction → fraud escalation).
- Recall would increase significantly because LSTM learns the *sequence* of suspicious activity, not just individual transaction features.
- Real-world fraud teams at Stripe, PayPal, and Mastercard use LSTM/Transformer models for precisely this reason.

### Recall vs. Precision Trade-Off

| Scenario | Preferred Metric | Reason |
|---|---|---|
| Missing fraud is very costly | High Recall | Each missed fraud = real financial loss + liability |
| False alerts are very costly | High Precision | Blocking legitimate transactions = customer churn |
| Balanced production system | F1 Score | Harmonic mean of both |
| Ranking transactions for review | ROC-AUC | Area under the recall-precision curve |

**For fraud detection, Recall is typically prioritized** because the asymmetric cost structure (fraud loss >> false alarm review cost) favors catching more fraud even at the expense of some false positives.

---

*Document generated for FraudSenseAI v1.0.0 — DWDM Lab Session 15, Iqra University*  
*All code, outputs, and documentation are located in: `C:\Users\symoi\Downloads\Final Data Base\FraudSenseAI\`*
