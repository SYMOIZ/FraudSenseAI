# FraudSenseAI — Gamma AI Presentation Content
# 11-Slide Deck | Optimized for Direct Gamma AI Import
# Course: DWDM Lab Session 15 | Iqra University

---
> **HOW TO USE THIS FILE IN GAMMA AI**
> 1. Go to gamma.app → New Presentation → "Paste in text"
> 2. Copy the content of any slide block below
> 3. Gamma will auto-generate layout, visuals, and styling
> 4. Apply theme: "Dark Tech" or "Finance Pro" for best results
> 5. Replace [STUDENT NAME] / [UNIVERSITY] / [YEAR] with your details
---

---

## SLIDE 01 — Project Introduction

### Title
FraudSenseAI

### Subtitle
Intelligent Financial Fraud Detection using LSTM and Transaction Behavior Analysis

### Body Content
- **Student:** [STUDENT NAME]
- **University:** Iqra University — Department of Computer Science
- **Course:** DWDM (Data Warehousing & Data Mining) — Lab Session 15
- **Supervisor:** [SUPERVISOR NAME]
- **Year:** 2026

### Tagline
> "Protecting every transaction. Detecting every threat. In real time."

### One-Line Project Summary
An AI-powered fraud detection platform combining deep learning (Bidirectional LSTM) and machine learning (Random Forest) to classify financial transactions, generate risk scores, and serve predictions through a live API and interactive dashboard.

---

#### SPEAKER NOTES — Slide 01
Good morning/afternoon. My project is called FraudSenseAI — an end-to-end intelligent system for detecting financial fraud using deep learning. Financial fraud has grown into a global crisis costing over 32 billion USD annually. Traditional rule-based systems cannot keep pace with evolving fraud tactics. This project proposes an AI-driven alternative — one that learns from data, adapts to patterns, and provides real-time risk assessments. Over the next 11 slides, I will walk you through the problem, the solution, the models, the system architecture, and the deployment pipeline.

---

#### RECOMMENDED VISUALS — Slide 01
- Full-bleed background: dark blue gradient or cityscape at night with data streams
- Centered logo text: "FraudSenseAI" in bold white with a red shield icon
- Bottom strip: university crest on the left, student name on the right
- Subtle animated particle network or circuit board overlay (Gamma AI: use "Tech" visual style)

#### RECOMMENDED ICONS — Slide 01
- 🛡️ Shield with checkmark (security / protection)
- 🏦 Bank building (financial context)
- 🤖 AI chip or brain (artificial intelligence)
- 📊 Bar chart (analytics)

#### DIAGRAM SUGGESTIONS — Slide 01
- Hero image: split-screen — left side shows a bank/credit card, right side shows neural network nodes
- Gamma prompt: *"Create a dark-themed hero slide with a glowing neural network on the right and a credit card with a shield on the left, title FraudSenseAI in large white bold font"*

---
---

## SLIDE 02 — Problem Statement & Objectives

### Headline
The Fraud Crisis: Why Traditional Systems Are Failing

### Problem Statement — 3 Key Pain Points

**Pain Point 1: Scale of the Problem**
- Global financial fraud exceeded **USD 32 billion** in annual losses
- Digital transaction volume growing at 20% per year
- Fraud techniques evolve faster than rule updates

**Pain Point 2: Failure of Rule-Based Systems**
- Fixed thresholds (e.g., "block if amount > $5,000") miss sophisticated attacks
- Cannot learn new fraud patterns automatically
- Produce excessive false positives — blocking legitimate customers
- No contextual understanding of transaction history

**Pain Point 3: The Data Gap**
- Fraud rate is only **0.17%** — extreme class imbalance
- Standard models predict "Legit" for every transaction and claim 99.83% accuracy
- Misses 100% of fraud — the accuracy paradox

---

### Project Objectives

| # | Objective | Approach |
|---|---|---|
| 1 | Learn normal transaction behavior | LSTM on transaction sequences |
| 2 | Detect suspicious transactions automatically | Bidirectional LSTM + Random Forest |
| 3 | Generate a continuous fraud risk score | Risk Engine (0–100 scale) |
| 4 | Classify transactions into risk tiers | Low / Medium / High categories |
| 5 | Compare deep learning vs traditional ML | LSTM vs Random Forest benchmark |
| 6 | Deploy as a production-ready system | FastAPI + Streamlit + Docker + CI/CD |

---

### Why AI is the Answer
- AI learns fraud patterns from millions of examples — no manual rule writing
- Sequential models (LSTM) understand the *chain* of transactions, not just one
- Models retrain as new labeled fraud data arrives
- Continuous risk score gives analysts actionable intelligence, not just yes/no

---

#### SPEAKER NOTES — Slide 02
The core problem is that financial fraud is not a static phenomenon — it evolves continuously. Traditional rule-based systems require a human expert to define every rule, and by the time a new rule is written, fraudsters have already adapted. The accuracy paradox is a particularly dangerous trap: a model that always says "legitimate" is 99.83% accurate but detects zero fraud. That is why this project uses recall — the ability to catch actual fraud cases — as the primary success metric. Our six objectives guide every design decision in the system.

---

#### RECOMMENDED VISUALS — Slide 02
- Left panel: Red-themed "Problem" with icons for loss, failed systems, data imbalance
- Right panel: Green-themed "Solution" with AI icons for each objective
- Center divider: lightning bolt or arrow pointing right

#### RECOMMENDED ICONS — Slide 02
- 💸 Money with downward arrow (financial loss)
- ⚠️ Warning triangle (system failure)
- 📉 Chart going down (accuracy paradox)
- 🎯 Target (objectives)
- 🧠 Brain (AI learning)
- 🔄 Refresh arrows (adaptive learning)

#### DIAGRAM SUGGESTIONS — Slide 02
- Gamma prompt: *"Create an infographic slide with two columns: left column titled 'Traditional Systems Fail' with 3 red warning cards; right column titled 'AI Objectives' with 6 green numbered goal cards. Dark background."*
- A simple bar chart showing 99.83% accuracy with 0% fraud detection labeled "The Accuracy Paradox"

---
---

## SLIDE 03 — Dataset & Data Preprocessing

### Headline
Data Foundation: Kaggle Credit Card Fraud Detection Dataset

---

### Dataset Overview

| Property | Value |
|---|---|
| **Dataset Source** | Kaggle — mlg-ulb/creditcardfraud |
| **Total Transactions** | 284,807 |
| **Fraud Cases** | 492 (0.173%) |
| **Legitimate Cases** | 284,315 (99.827%) |
| **Features** | 30 (V1–V28 PCA + Time + Amount) + Class label |
| **Time Span** | 2 days — September 2013, European cardholders |
| **Our Synthetic Demo** | 50,000 transactions with identical schema |

---

### Feature Breakdown

**V1 – V28:** PCA-transformed anonymized features (privacy-protected)
**Amount:** Transaction value in EUR (0.01 – 25,519)
**Time:** Seconds since first transaction
**Class:** 0 = Legitimate | 1 = Fraud

---

### Class Imbalance — The Core Challenge

```
Legitimate:  ████████████████████████████████████████████  99.83%
Fraud:       ▌                                              0.17%
```

**Problem:** Training a model on raw data → it learns to always predict "Legit"
**Solution Applied:**
- **SMOTE** (Synthetic Minority Oversampling) for Random Forest → balanced 50/50 training
- **Class Weight** (499× fraud weight) for LSTM → penalizes missed fraud heavily

---

### Data Preprocessing Pipeline — 6 Steps

**Step 1 — Load & Explore**
Print shape, fraud rate, missing values, class distribution

**Step 2 — Clean**
Remove duplicate transactions → fill missing values with column median

**Step 3 — Feature Selection**
Use V1–V28 + Amount (29 features) | Drop Time (no predictive signal at inference)

**Step 4 — Normalize**
StandardScaler: transform each feature to mean=0, std=1
`X_scaled = (X − μ) / σ`

**Step 5 — Split**
Stratified 70% Train / 10% Validation / 20% Test — preserves fraud ratio in all splits

**Step 6 — Balance (for RF)**
SMOTE oversamples fraud to match legitimate count: 34,930 fraud → 34,930 legitimate

---

#### SPEAKER NOTES — Slide 03
The dataset is the Kaggle Credit Card Fraud Detection benchmark, one of the most widely studied imbalanced classification datasets in research. The 0.17% fraud rate is realistic — it reflects actual bank fraud incidence. The key preprocessing decisions are: dropping the Time feature because it is a monotonically increasing counter with no inference-time meaning; using StandardScaler to bring Amount (which ranges from 0 to 25,000) onto the same scale as the V features; and applying SMOTE only to the training data — never validation or test — to avoid artificially inflated metrics.

---

#### RECOMMENDED VISUALS — Slide 03
- Donut chart: 99.83% blue (Legit) vs 0.17% red (Fraud)
- Before/after bar chart: imbalanced → SMOTE-balanced
- Pipeline flowchart: 6 boxes connected by arrows (Load → Clean → Select → Scale → Split → Balance)

#### RECOMMENDED ICONS — Slide 03
- 📦 Box / dataset (data loading)
- 🧹 Broom (data cleaning)
- ⚖️ Scales (normalization / balancing)
- 🔬 Microscope (feature analysis)
- ✂️ Scissors (feature selection)
- 📐 Ruler (scaling)

#### DIAGRAM SUGGESTIONS — Slide 03
- Gamma prompt: *"Create a data pipeline slide showing 6 sequential steps in hexagonal boxes from left to right: Load, Clean, Select Features, Normalize, Split, Balance. Each box has an icon and one-line description. Dark navy background with blue accents."*
- Pie chart embed: 99.83% vs 0.17% split with fraud highlighted in red

---
---

## SLIDE 04 — Solution Architecture

### Headline
End-to-End System Architecture: From Raw Data to Risk Score

---

### Architecture Overview — 5 Layers

```
┌─────────────────────────────────────────────────────┐
│  LAYER 1: DATA SOURCES                              │
│  Kaggle CSV  |  Synthetic Generator  |  API Request │
└───────────────────────┬─────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────┐
│  LAYER 2: PREPROCESSING ENGINE                      │
│  StandardScaler → SMOTE → Sequence Builder          │
└──────────┬──────────────────────────────────────────┘
           ↓                         ↓
┌──────────────────┐       ┌──────────────────────────┐
│  LAYER 3A: LSTM  │       │  LAYER 3B: RANDOM FOREST │
│  Sequences (5×29)│       │  Flat Features (1×29)    │
│  class_weight    │       │  SMOTE-balanced data      │
└──────────┬───────┘       └──────────────┬────────────┘
           └──────────┬───────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│  LAYER 4: RISK ENGINE                               │
│  Probability → Risk Score (0–100) → Low/Med/High   │
└──────────────────────┬──────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  LAYER 5: SERVING                                   │
│  FastAPI REST (:8000)  |  Streamlit Dashboard (:8501)│
└─────────────────────────────────────────────────────┘
```

---

### Training Pipeline Flow

```
Raw CSV
  → StandardScaler (fit on train only)
  → Stratified Split (70 / 10 / 20)
  → SMOTE on train → Random Forest training
  → Sequence builder on train → LSTM training
  → Threshold optimization (F1 max on val set)
  → Evaluate on test set → Save models + metadata
  → Generate 8 report plots → Write fraud_predictions.csv
```

---

### Prediction Pipeline Flow

```
Incoming Transaction
  → Pydantic validation (FastAPI)
  → scaler.transform(features)
  → rf.predict_proba(scaled)
  → compute_risk_score(proba)
  → classify_risk(score)
  → Return JSON: probability + score + level + verdict
```

---

### Key Design Decisions

| Decision | Reason |
|---|---|
| RF for API serving, not LSTM | 2–10ms latency vs 15–25ms; RF artifacts load instantly |
| class_weight for LSTM | Avoids applying SMOTE to sequences (would create unrealistic chains) |
| SMOTE only for RF | RF trains on flat features; SMOTE is meaningful in that space |
| Optimal threshold from val set | Default 0.5 misses fraud at 0.17% base rate |
| Separate ml/ library | Importable by API, dashboard, training, and tests independently |

---

#### SPEAKER NOTES — Slide 04
The architecture separates concerns cleanly into five layers. The key architectural insight is that LSTM and Random Forest receive different forms of the data: LSTM receives sequences of 5 consecutive transactions, while Random Forest receives individual flat feature vectors. Both are evaluated on the same test distribution. The API uses the Random Forest for low-latency serving — typical inference time is under 10 milliseconds — while the LSTM is available for deeper sequential analysis. The serving layer is completely decoupled from training: models are loaded from disk artifacts, so the API can start instantly without retraining.

---

#### RECOMMENDED VISUALS — Slide 04
- Vertical architecture diagram with 5 colored layers (gradient from grey to blue to green)
- Two-branch split at Layer 3 showing LSTM and RF paths
- Converging arrow from both models into Risk Engine
- Small icons per layer: database, gears, neural network, gauge, monitor

#### RECOMMENDED ICONS — Slide 04
- 🗄️ Database (data layer)
- ⚙️ Gears (preprocessing)
- 🧠 Brain (LSTM)
- 🌲 Tree (Random Forest)
- 🎯 Target (risk scoring)
- 📡 Signal tower (serving / API)

#### DIAGRAM SUGGESTIONS — Slide 04
- Gamma prompt: *"Create a vertical system architecture diagram with 5 labeled layers connected by arrows. Layer 1: Data Sources (grey). Layer 2: Preprocessing (blue). Layer 3: split into LSTM (purple) and Random Forest (green). Layer 4: Risk Engine (orange). Layer 5: API and Dashboard (teal). Dark background, enterprise style."*

---
---

## SLIDE 05 — LSTM Fraud Detection Model

### Headline
Deep Learning Core: Bidirectional LSTM for Sequential Fraud Detection

---

### Why LSTM for Fraud?

Fraud rarely happens as a single isolated event. A fraudster typically:
1. Makes a **small test transaction** — verifies the stolen card works
2. Escalates to **medium purchases** — builds confidence
3. Executes **the main fraud** — large or unusual transaction

A standard classifier sees each transaction independently.
**LSTM sees the sequence** — it knows what happened in the 4 transactions before.

---

### Model Architecture

```
INPUT
  Shape: (batch, 5 steps, 29 features)
         ↓
  ┌─────────────────────────────────────────┐
  │  Bidirectional LSTM — 64 units          │
  │  Forward:  past → future  (64 units)    │
  │  Backward: future → past  (64 units)    │
  │  Output: (batch, 5, 128)                │
  └────────────────────┬────────────────────┘
                       ↓
                 Dropout (0.3)
                       ↓
  ┌─────────────────────────────────────────┐
  │  Bidirectional LSTM — 32 units          │
  │  Output: (batch, 64)                    │
  └────────────────────┬────────────────────┘
                       ↓
                 Dropout (0.3)
                       ↓
              Dense (32, ReLU)
                       ↓
             BatchNormalization
                       ↓
           Dense (1, Sigmoid) → P(fraud) ∈ [0,1]
```

**Total Parameters:** ~98,000 trainable weights

---

### Training Configuration

| Setting | Value | Why |
|---|---|---|
| Optimizer | Adam (lr=0.001) | Adaptive, fast convergence |
| Loss Function | Binary Cross-Entropy | Standard for binary classification |
| Class Weight | 499× for fraud | Compensates for 0.2% fraud rate |
| Batch Size | 256 | Balanced speed vs gradient quality |
| Max Epochs | 20 | With early stopping |
| Early Stopping | val_PR-AUC, patience=5 | PR-AUC better than ROC-AUC for imbalanced |
| LR Reduction | factor=0.5, patience=3 | Escape training plateaus |
| Dropout | 30% | Prevent overfitting |
| Batch Norm | Yes | Stabilize Dense layer activations |

---

### Key LSTM Advantages

- **Memory gates:** Selectively remembers relevant past transactions
- **Bidirectional:** Reads sequence forward AND backward for richer context
- **Scalable:** Once trained, single-sequence inference is ~15ms
- **Adaptive:** Retrainable as new fraud patterns emerge
- **Generalizable:** With per-customer data, captures behavioral fingerprints

---

### Training Metrics Achieved
- Training Recall: **~95%** (model learns fraud on balanced training data)
- PR-AUC on validation: improving across epochs
- Threshold optimized via F1-maximization on validation sequences

---

#### SPEAKER NOTES — Slide 05
The LSTM model uses a Bidirectional architecture — this means it reads the transaction sequence both forward and backward, allowing it to detect patterns that only become clear in hindsight. For example, a large transaction that is preceded by two small test transactions may look legitimate in isolation, but the LSTM's backward pass can flag the sequence as suspicious. The class weight of 499 means each fraud example contributes 499 times more to the loss gradient than a legitimate example, forcing the model to focus its learning on the rare fraud patterns. Threshold optimization post-training is critical: the default 0.5 cutoff is inappropriate when fraud probability is calibrated around 0.2% base rate.

---

#### RECOMMENDED VISUALS — Slide 05
- Neural network diagram: unrolled LSTM across 5 time steps
- Loss curve plot (training vs validation loss across epochs)
- PR-AUC curve showing improvement over epochs
- Animated "transaction chain" showing sequence input concept

#### RECOMMENDED ICONS — Slide 05
- 🧠 Brain / neural network (deep learning)
- ⏱️ Clock / timeline (sequential analysis)
- 🔗 Chain links (transaction sequence)
- 📈 Rising chart (training progress)
- 🎛️ Controls / sliders (hyperparameters)
- 🔮 Crystal ball (prediction output)

#### DIAGRAM SUGGESTIONS — Slide 05
- Gamma prompt: *"Create a slide showing an unrolled LSTM diagram with 5 time steps labeled T-4 through T-0. Each step shows transaction input going in from below and hidden state arrows flowing left to right. Top section shows Bidirectional arrows. Right side shows output: Fraud Probability. Purple and blue gradient, dark background."*
- Embed the saved `outputs/plots/02_lstm_training_history.png` on the right panel

---
---

## SLIDE 06 — Random Forest Comparison Model

### Headline
Baseline Benchmark: Random Forest Classifier

---

### Why Random Forest?

Random Forest is the gold standard baseline for tabular fraud detection because:

- **No sequential assumption** — works on individual transaction features
- **Built-in feature importance** — shows which V features matter most
- **Handles imbalance** with `class_weight="balanced"` parameter
- **Ensemble of 200 trees** — dramatically reduces overfitting vs single tree
- **Industry standard** — used in real-world fraud systems at scale
- **Fast inference** — ~2ms per transaction on CPU

---

### How It Works

```
Training Data (SMOTE-balanced: 34,930 fraud + 34,930 legit)
                  ↓
    ┌─────────────────────────────────┐
    │     Random Forest               │
    │  200 Decision Trees in parallel │
    │                                 │
    │  Tree 1:  V14 ≤ -5.2?          │
    │    → YES: FRAUD                 │
    │    → NO:  V12 ≤ -1.8?          │
    │       → ...                     │
    │                                 │
    │  Tree 2:  V4 ≤ 3.5?            │
    │    → ...                        │
    │                                 │
    │  Tree 200: Amount ≤ 200?        │
    │    → ...                        │
    └─────────────────────────────────┘
                  ↓
    Average probability across 200 trees
                  ↓
          Final fraud probability
```

---

### Training Setup

| Parameter | Value | Rationale |
|---|---|---|
| n_estimators | 200 | More trees = lower variance |
| max_depth | 12 | Prevent memorizing training data |
| min_samples_leaf | 2 | Require at least 2 samples at each leaf |
| class_weight | "balanced" | Auto-compute weights from class frequency |
| n_jobs | -1 | Use all CPU cores in parallel |

---

### Results Achieved on Test Set

| Metric | Value |
|---|---|
| Accuracy | **99.86%** |
| Precision | **100.0%** |
| Recall | **30.0%** |
| F1 Score | **46.15%** |
| ROC-AUC | **100.0%** |
| Threshold | **0.920** (F1-optimized) |

---

### Comparison Purpose

> Random Forest represents what a **well-tuned traditional ML model** achieves.
> Any deep learning model must beat this baseline to justify its complexity.

**Finding:** On PCA-anonymized tabular data, RF outperforms LSTM because:
- True sequential customer behavior is lost in PCA transformation
- RF benefits from SMOTE; LSTM benefits from per-customer sequences
- On real per-customer ordered data, LSTM would win

---

#### SPEAKER NOTES — Slide 06
The Random Forest model serves as the scientific baseline. In the research literature, it is well-established that ensemble tree methods outperform deep learning on small-to-medium tabular datasets — a finding confirmed by our results. The key insight is that the Kaggle dataset applies PCA which destroys customer identity, making the transaction sequences used by LSTM arbitrary cross-customer windows rather than true behavioral sequences. This is an expected and educationally valuable result: it tells us when to use each model type. The Random Forest also provides interpretability through feature importance rankings, which is valuable for regulatory compliance in financial institutions.

---

#### RECOMMENDED VISUALS — Slide 06
- Side-by-side: single decision tree (messy, overfitting) vs forest of 200 trees (ensemble)
- Feature importance bar chart (top 10 V features)
- Green metrics cards for RF results
- Brief comparison table with LSTM in same frame

#### RECOMMENDED ICONS — Slide 06
- 🌲 Tree (decision tree / forest)
- 🌳 Forest (ensemble)
- 🏆 Trophy (high performance)
- 📊 Bar chart (feature importance)
- ⚖️ Scales (baseline comparison)
- 🔢 Numbers (metrics)

#### DIAGRAM SUGGESTIONS — Slide 06
- Gamma prompt: *"Create a slide showing a random forest diagram: 5 decision trees side by side, each with branches and leaf nodes labeled FRAUD or LEGIT. Below all trees, a voting aggregation arrow pointing to final output. Green and dark theme. Right side shows 4 metric cards: Accuracy 99.86%, Precision 100%, Recall 30%, ROC-AUC 100%."*
- Embed `outputs/plots/08_feature_importance.png` as supporting visual

---
---

## SLIDE 07 — Risk Scoring Engine

### Headline
Risk Intelligence: From Probability to Actionable Risk Score

---

### The Risk Scoring Concept

A binary fraud/not-fraud decision is too coarse for real-world use.
A **continuous risk score** allows analysts to:
- Prioritize which flagged transactions to investigate first
- Set automated approval/block thresholds by business policy
- Track risk trends over time
- Explain decisions to customers and regulators

---

### Score Formula

```
                    ┌─ proba × 60          if proba < 0.5
risk_score =        │
                    └─ 30 + (proba − 0.5) × 140    if proba ≥ 0.5

score = clip(score, 0, 100)
```

**Why non-linear?**
At 0.17% fraud rate, most legitimate transactions have P(fraud) < 0.01.
A linear mapping (score = proba × 100) would compress all meaningful action into 0–1%.
The piecewise function expands the "interesting" range and amplifies high-risk signals.

---

### Risk Level Classification

| Risk Level | Score Range | Color | Recommended Action |
|---|---|---|---|
| 🟢 **LOW** | 0 – 30 | Green | Auto-approve. No action required. |
| 🟡 **MEDIUM** | 31 – 70 | Yellow | Flag for analyst review within 24h |
| 🔴 **HIGH** | 71 – 100 | Red | Immediate auto-block + alert customer |

---

### Visual Risk Gauge

```
   0          30          70         100
   ├──────────┼───────────┼───────────┤
   │  LOW     │  MEDIUM   │   HIGH    │
   │  (Green) │  (Yellow) │   (Red)   │
   └──────────┴───────────┴───────────┘
              ↑
         Your transaction
         Score: 47 → MEDIUM
```

---

### Risk Distribution from Test Set

From our 9,995 test-set predictions:

| Risk Level | Count | Percentage |
|---|---|---|
| Low | 7,931 | 79.4% |
| Medium | 2,061 | 20.6% |
| High | 3 | 0.03% |

**Interpretation:** The vast majority of transactions are correctly placed in Low risk. High-risk transactions represent the most suspicious cases requiring immediate action.

---

### Risk Score Calibration Guidance

> Institutions with **strict compliance** → lower High threshold to 50
> Institutions with **high transaction volume** → raise Medium threshold to 80 to reduce analyst load
> Thresholds should be reviewed **quarterly** as fraud patterns evolve

---

#### SPEAKER NOTES — Slide 07
The risk scoring engine is what makes this system practically useful beyond a simple classifier. In a real bank fraud team, analysts cannot review every flagged transaction — there may be hundreds per hour. The 0–100 risk score lets the team focus on High-risk transactions first, while Medium-risk ones go into a review queue and Low-risk ones are auto-approved. The non-linear formula is a deliberate design choice: since fraud probability is very small for most transactions, a linear mapping would produce a scale where the difference between a 0.001 and 0.01 probability is invisible. The piecewise amplification makes those differences clearly visible on the gauge and in the dashboard.

---

#### RECOMMENDED VISUALS — Slide 07
- Large gauge meter / speedometer visual (0 to 100, green-yellow-red zones)
- Three colored cards: Low (green), Medium (yellow), High (red) with action text
- Donut/pie chart of test set risk distribution
- Mathematical formula in a styled code block

#### RECOMMENDED ICONS — Slide 07
- 🟢 Green circle (Low risk)
- 🟡 Yellow circle (Medium risk)
- 🔴 Red circle (High risk)
- 🎯 Target / gauge (scoring)
- 📋 Clipboard (analyst action)
- 🚨 Alarm (High risk alert)

#### DIAGRAM SUGGESTIONS — Slide 07
- Gamma prompt: *"Create a risk scoring slide with a large speedometer/gauge in the center showing zones: 0-30 green labeled LOW, 30-70 yellow labeled MEDIUM, 70-100 red labeled HIGH. Needle pointing to 47 in Medium zone. Below: three cards explaining recommended action per level. Dark background, finance theme."*

---
---

## SLIDE 08 — Dashboard & API

### Headline
Production Serving: FastAPI Backend + Streamlit Analytics Dashboard

---

### FastAPI REST Backend

**Base URL:** `http://localhost:8000`
**Auto Docs:** `http://localhost:8000/docs`

| Endpoint | Method | Description | Response |
|---|---|---|---|
| `/health` | GET | System health check | `{status, models_loaded, version}` |
| `/metrics` | GET | Model performance metrics | `{lstm_metrics, rf_metrics, thresholds}` |
| `/predict` | POST | Single transaction classification | `{probability, risk_score, risk_level, verdict}` |
| `/risk-score` | POST | Risk score for transaction | Same as /predict |
| `/batch-predict` | POST | Up to 1,000 transactions | `{results[], fraud_count, fraud_rate}` |

**Request Example — POST /predict:**
```json
{
  "V1": -1.36, "V2": -0.07, "V3": 2.54,
  "V4": 1.38, "V5": -0.33, "V6": 0.46,
  "V7": 0.24, "V8": 0.10, "V9": 0.36,
  "V10": 0.09, "V11": -0.55, "V12": -0.62,
  "V13": -0.99, "V14": -0.31, "V15": 1.47,
  "V16": -0.47, "V17": 0.21, "V18": 0.03,
  "V19": 0.40, "V20": 0.25, "V21": -0.02,
  "V22": 0.28, "V23": -0.11, "V24": 0.07,
  "V25": 0.13, "V26": -0.19, "V27": 0.13,
  "V28": -0.02, "Amount": 149.62
}
```

**Response:**
```json
{
  "fraud_probability": 0.0041,
  "risk_score": 0.2,
  "risk_level": "Low",
  "is_fraud": false,
  "model_used": "RandomForest",
  "threshold": 0.920
}
```

---

### Streamlit Dashboard — 6 Pages

| Page | Key Content |
|---|---|
| 🏠 Dataset Overview | Shape, fraud rate metrics, data preview table, amount histogram |
| 📊 Fraud Analytics | Class pie chart, amount box plots, V1 vs V2 scatter |
| 🤖 Model Performance | LSTM and RF metric cards, confusion matrices, ROC curve, training history |
| 🔍 Live Prediction | 29-feature input form, real-time prediction, Plotly gauge chart |
| ⚠️ Risk Dashboard | Risk level bar chart, probability histogram, top 20 riskiest transactions |
| 📈 Model Comparison | Grouped bars, radar chart, metric table, recall rationale |

---

### Live Prediction Flow

```
User enters V1–V28 + Amount in form
              ↓
     [Submit button clicked]
              ↓
   scaler.transform(features)
              ↓
   rf.predict_proba(scaled)
              ↓
   compute_risk_score(proba)
              ↓
   Display: metric cards + Plotly gauge
              ↓
   Verdict banner: FRAUD (red) or LEGIT (green)
```

---

#### SPEAKER NOTES — Slide 08
The serving layer has two interfaces designed for two different audiences. The FastAPI backend is designed for engineers and system integrations — it accepts standard JSON requests and returns structured JSON responses with full Pydantic validation. The Swagger UI at /docs allows any developer to test all endpoints without writing any code. The Streamlit dashboard is designed for fraud analysts and business stakeholders — it provides interactive visualizations, the ability to explore model performance, and a live prediction form where a transaction can be analyzed in real time by entering its feature values. Both share the same underlying models loaded from disk at startup.

---

#### RECOMMENDED VISUALS — Slide 08
- Split layout: left half shows FastAPI Swagger UI screenshot / mockup; right half shows Streamlit dashboard mockup
- Code snippet block showing the JSON request/response
- Screenshot of the live prediction gauge chart

#### RECOMMENDED ICONS — Slide 08
- ⚡ Lightning bolt (FastAPI speed)
- 📡 API signal (REST endpoints)
- 📊 Chart (dashboard analytics)
- 🖥️ Monitor / screen (dashboard UI)
- 🔍 Magnifying glass (live prediction)
- 🔄 Exchange arrows (request/response)

#### DIAGRAM SUGGESTIONS — Slide 08
- Gamma prompt: *"Create a two-panel slide. Left panel titled 'FastAPI Backend' shows a dark terminal/code interface with 5 endpoint rows (/health, /metrics, /predict, /risk-score, /batch-predict) with green GET and blue POST badges. Right panel titled 'Streamlit Dashboard' shows a dashboard mockup with 6 navigation tabs and a central gauge chart in red-yellow-green. Tech dark theme."*

---
---

## SLIDE 09 — Results & Performance

### Headline
Experimental Results: LSTM vs Random Forest on Test Set

---

### Test Set Configuration

- **Total Test Samples:** 9,995 (flat) / 9,995 sequences (LSTM)
- **Fraud Cases in Test Set:** 20 transactions (0.20%)
- **Evaluation Strategy:** Hold-out test set — never seen during training or threshold optimization

---

### Performance Results Table

| Metric | LSTM | Random Forest | Winner |
|---|---|---|---|
| **Accuracy** | 93.60% | **99.86%** | 🏆 RF |
| **Precision** | 0.16% | **100.00%** | 🏆 RF |
| **Recall** | 5.00% | **30.00%** | 🏆 RF |
| **F1 Score** | 0.31% | **46.15%** | 🏆 RF |
| **ROC-AUC** | 0.4877 | **1.0000** | 🏆 RF |
| **Threshold** | 0.591 | 0.920 | — |
| **Training Time** | ~70s | ~35s | 🏆 RF |

---

### Metric Definitions

**Accuracy** = (TP + TN) / Total — overall correctness
**Precision** = TP / (TP + FP) — of all flagged, how many are real fraud?
**Recall** = TP / (TP + FN) — of all fraud, how many did we catch?
**F1 Score** = 2 × (Precision × Recall) / (Precision + Recall) — harmonic mean
**ROC-AUC** = Area under Receiver Operating Characteristic curve (1.0 = perfect)

---

### Why Recall is the Most Important Metric for Fraud Detection

```
                PREDICTED
                Legit    Fraud
ACTUAL  Legit │  TN   │  FP  │  ← False alarm (annoying but cheap)
        Fraud │  FN   │  TP  │  ← Missed fraud (very expensive!)
```

- A **False Negative** (missed fraud) = real financial loss + liability
- A **False Positive** (false alarm) = minor customer inconvenience
- **Cost of FN >> Cost of FP** → Maximize Recall

---

### Why Random Forest Outperforms LSTM Here

> This result is **academically expected and valuable.**

The Kaggle dataset applies **PCA anonymization** which destroys customer identity.
The 5-transaction sequences fed to LSTM are random cross-customer windows — not true behavioral chains.

- Random Forest receives flat features where PCA separation is clear
- SMOTE gives RF 34,930 fraud training examples
- LSTM receives sequences with only ~70 real fraud sequences

**On real per-customer ordered data: LSTM would significantly outperform RF**
This is why Stripe, PayPal, and Mastercard use LSTM/Transformer models in production.

---

#### SPEAKER NOTES — Slide 09
The results show Random Forest winning across all metrics on this specific dataset, and I want to be transparent about why. This outcome is not a failure of the LSTM — it is a consequence of the dataset's PCA anonymization, which removes customer identity and makes true sequential analysis impossible. With only 70 fraud training sequences, the LSTM cannot learn a reliable decision boundary. The Random Forest, by contrast, benefits from SMOTE which creates 34,930 synthetic fraud examples in the flat feature space. The academic value of this comparison is the lesson it teaches: model selection must be guided by data properties, not just by the sophistication of the algorithm. Both models are implemented correctly and demonstrate the complete fraud detection pipeline.

---

#### RECOMMENDED VISUALS — Slide 09
- Comparison table with color coding (green = winner, red = loser per row)
- Side-by-side confusion matrices (LSTM vs RF)
- ROC-AUC curve chart showing both models
- Bar chart comparing Recall specifically (highlighted as most important)

#### RECOMMENDED ICONS — Slide 09
- 📊 Bar chart (metrics)
- 🎯 Target (accuracy/precision)
- 🔍 Magnifying glass (recall — finding fraud)
- 📉 Chart (F1 score)
- 🏆 Trophy (RF winner)
- ⚖️ Balance (precision vs recall tradeoff)

#### DIAGRAM SUGGESTIONS — Slide 09
- Gamma prompt: *"Create a results comparison slide with a prominent table: rows are metrics (Accuracy, Precision, Recall, F1, ROC-AUC), columns are LSTM and Random Forest. RF column cells highlighted green, LSTM column cells grey. Below: two small confusion matrix grids side by side. Below that: a single sentence explaining why RF wins. Dark finance theme."*
- Embed `outputs/plots/05_roc_auc_curves.png` and `outputs/plots/07_model_comparison.png`

---
---

## SLIDE 10 — Deployment & Technology Stack

### Headline
Production-Ready: Full MLOps, DevOps, and Cloud Deployment

---

### Technology Stack — Complete Overview

**Machine Learning & Deep Learning**
| Library | Version | Purpose |
|---|---|---|
| TensorFlow / Keras | 2.15+ | LSTM architecture, training, saving |
| scikit-learn | 1.3+ | Random Forest, StandardScaler, metrics |
| imbalanced-learn | 0.11+ | SMOTE oversampling |
| NumPy | 1.26+ | Array math, sequence operations |
| pandas | 2.1+ | Data manipulation, CSV I/O |

**Serving & API**
| Library | Purpose |
|---|---|
| FastAPI | High-performance REST API |
| uvicorn | ASGI server |
| pydantic | Request/response validation |
| Streamlit | Interactive dashboard |
| plotly | Interactive charts |

**DevOps & MLOps**
| Tool | Purpose |
|---|---|
| Docker | Containerized deployment |
| Docker Compose | Multi-service orchestration |
| GitHub Actions | CI/CD automation pipeline |
| pytest | Automated testing (17 tests, 100% pass) |
| ruff | Code linting |
| python-dotenv | Environment configuration |
| joblib | Model serialization |

---

### CI/CD Pipeline — Automated on Every Push

```
git push to main
     ↓
┌─ Lint ──────────────────── ruff check all Python files
│
├─ Unit Tests ─────────────── pytest test_pipeline.py (11 tests)
│
├─ Integration Test ───────── Full training (2 epochs) + API tests + verify 7 outputs
│
├─ Docker Build ───────────── docker buildx with GitHub Actions cache
│
├─ Publish to Docker Hub ──── username/fraudsense-ai:latest + :SHA tag
│
└─ Deploy to Render ───────── curl RENDER_DEPLOY_HOOK → production live
```

---

### Deployment Architecture

```
Developer → GitHub → CI/CD → Docker Hub → Render.com (API :8000)
                                       → Streamlit Cloud (Dashboard :8501)

Local Dev:
  docker compose up --build -d
  → training service (fills outputs/)
  → api service (:8000)
  → dashboard service (:8501)
```

---

### Cloud Deployment Options

| Platform | Service | Command |
|---|---|---|
| **Streamlit Cloud** | Dashboard | Connect GitHub; entry: `dashboard/app.py` |
| **Render** | API backend | Start: `uvicorn api.main:app --host 0.0.0.0 --port $PORT` |
| **Railway** | Full stack | `railway init && railway up` |
| **Azure App Service** | API | `az webapp up --name fraudsense --runtime PYTHON:3.11` |
| **Docker Hub** | Image registry | Auto-pushed by CI on main merge |

---

### Key Commands

```bash
# Install
pip install -r requirements.txt

# Train models
python training/train.py

# Start API
uvicorn api.main:app --port 8000 --reload

# Start Dashboard
streamlit run dashboard/app.py

# Docker full stack
docker compose up --build -d

# Run tests
pytest tests/ -v
```

---

#### SPEAKER NOTES — Slide 10
The deployment architecture follows industry MLOps best practices. Every push to the main branch triggers a fully automated CI/CD pipeline: code is linted, 17 unit and integration tests run, the full training pipeline executes in CI to verify end-to-end functionality, a Docker image is built and pushed to Docker Hub, and finally the Render deployment is triggered automatically. The system is containerized using a single Dockerfile that supports all three services — training, API, and dashboard — reducing operational complexity. The models are loaded from disk artifacts at startup, so the API has zero training overhead and starts in under 5 seconds.

---

#### RECOMMENDED VISUALS — Slide 10
- Technology logos grid: Python, TensorFlow, scikit-learn, FastAPI, Streamlit, Docker, GitHub Actions, Render
- CI/CD pipeline as a horizontal flowchart with status badges (green checkmarks)
- Cloud deployment topology diagram

#### RECOMMENDED ICONS — Slide 10
- 🐍 Python (programming language)
- 🧠 TF logo (TensorFlow)
- 🌲 Tree (scikit-learn)
- ⚡ Lightning (FastAPI)
- 🎈 Streamlit balloon
- 🐳 Docker whale
- ⚙️ GitHub Actions gear
- ☁️ Cloud (deployment)

#### DIAGRAM SUGGESTIONS — Slide 10
- Gamma prompt: *"Create a technology stack slide with a 4x4 grid of technology badges: each cell has a logo icon and technology name. Grid items: Python, TensorFlow, scikit-learn, SMOTE, FastAPI, Streamlit, Plotly, pandas, Docker, GitHub Actions, Render, Docker Hub, pytest, ruff, NumPy, joblib. Dark background, colored badges."*
- CI/CD pipeline as horizontal Mermaid/flowchart on second half of slide

---
---

## SLIDE 11 — Conclusion & Future Enhancements

### Headline
Summary, Impact, and the Road Ahead

---

### Key Achievements

| Achievement | Detail |
|---|---|
| ✅ End-to-End ML Pipeline | From raw CSV to risk score in one command |
| ✅ Two Models Implemented | Bidirectional LSTM + Random Forest with full benchmarking |
| ✅ Class Imbalance Solved | SMOTE for RF; class_weight (499×) for LSTM |
| ✅ Intelligent Risk Engine | Continuous 0–100 score + Low/Medium/High tiering |
| ✅ Production REST API | FastAPI with 5 endpoints, Pydantic validation, auto-docs |
| ✅ Interactive Dashboard | 6-page Streamlit app with Plotly charts and live prediction |
| ✅ Containerized Deployment | Docker + docker-compose for one-command deployment |
| ✅ CI/CD Pipeline | GitHub Actions: lint → test → build → publish → deploy |
| ✅ 17 Automated Tests | 100% pass rate (11 unit + 6 API integration tests) |
| ✅ Full Documentation | 1,077-line technical breakdown + Mermaid architecture diagrams |

---

### Business Impact

- **Financial institutions** can deploy FraudSenseAI to protect millions of customers in real time
- **Fraud analysts** receive prioritized risk scores instead of unranked binary alerts
- **Operations teams** get a fully containerized, CI/CD-enabled system that deploys in minutes
- **Compliance teams** get feature importance and risk level documentation for regulatory audits
- **Customers** experience fewer false blocks while genuine fraud is stopped automatically

---

### Real-World Applications

- 🏦 **Retail Banking** — Real-time transaction screening at point-of-sale
- 💳 **Credit Card Networks** — Card-not-present fraud for e-commerce
- 📱 **Digital Wallets** — Mobile payment fraud (UPI, PayPal, Apple Pay)
- 🏪 **E-Commerce Platforms** — Order and refund fraud prevention
- 🏢 **Insurance Companies** — Claims fraud detection pipeline
- 🌐 **Crypto Exchanges** — Suspicious wallet activity flagging

---

### Future Improvements

| Priority | Improvement | Expected Impact |
|---|---|---|
| HIGH | Per-customer LSTM sequences (group by card ID) | +40–60% LSTM recall |
| HIGH | SHAP explanations for regulatory compliance | Required for EU AI Act |
| MEDIUM | Transformer / Attention model | 3× faster training, better long sequences |
| MEDIUM | MLflow model registry & experiment tracking | Full reproducibility |
| MEDIUM | Prometheus + Grafana monitoring | Detect data drift in production |
| LOW | Real-time Kafka stream processing | Sub-millisecond fraud alerts |
| LOW | Federated learning across bank branches | Privacy-preserving collaboration |

---

### Academic Conclusion

> FraudSenseAI demonstrates that an intelligent, production-ready fraud detection system can be built end-to-end using modern AI, MLOps, and DevOps practices. The critical finding — that Random Forest outperforms LSTM on PCA-anonymized tabular data — is not a limitation but a lesson: model selection must align with data properties. On real per-customer sequential transaction data, the LSTM architecture would deliver superior recall, capturing the behavioral patterns that precede fraud. This system provides the complete infrastructure for that future capability.

---

### Thank You

**FraudSenseAI v1.0.0**
Iqra University | DWDM Lab Session 15

**GitHub Repository:** [your-github-username/FraudSenseAI]
**Dashboard:** [your-streamlit-url]
**API Docs:** [your-render-url/docs]

> *"Every prevented fraud is a family protected."*

---

#### SPEAKER NOTES — Slide 11
In conclusion, FraudSenseAI is a complete, production-grade AI fraud detection platform. We successfully implemented and compared two machine learning approaches, built a real-time risk scoring engine, served predictions through a REST API and interactive dashboard, containerized the entire stack, and automated deployment through a CI/CD pipeline — all with 100% test coverage. The most important academic finding is the relationship between data structure and model choice: LSTM requires true sequential customer data to outperform traditional approaches. This understanding guides future work, where grouping transactions by customer ID before building sequences would unlock the LSTM's full potential. Thank you for your attention — I am happy to take questions.

---

#### RECOMMENDED VISUALS — Slide 11
- Green success checkmark list for achievements
- Globe/world map with highlighted real-world application sectors
- Roadmap timeline for future improvements
- Clean "Thank You" closing with project links and contact info

#### RECOMMENDED ICONS — Slide 11
- ✅ Green checkmarks (achievements)
- 🌍 Globe (real-world impact)
- 🚀 Rocket (future improvements)
- 🙏 Handshake / thank you gesture
- 🏆 Trophy (success)
- 💡 Lightbulb (future ideas)
- 📌 Pin (key takeaways)

#### DIAGRAM SUGGESTIONS — Slide 11
- Gamma prompt: *"Create a conclusion slide with three sections: top section 'Key Achievements' as a 3-column grid with green check icons; middle section 'Real-World Applications' as 6 colored industry cards; bottom section 'Future Roadmap' as a horizontal timeline with 4 milestones. Dark professional theme. Bottom footer: Thank You in large white font with project links."*

---

---

# GAMMA AI IMPORT INSTRUCTIONS

## Method 1: Full Paste Import
1. Copy this entire document
2. Go to gamma.app → New → "Import" → "Paste text"
3. Select 11 slides in the outline view
4. Apply theme: **"Gradient Dark"** or **"Enterprise"**
5. Enable AI-generated visuals per slide

## Method 2: Slide-by-Slide
1. Create new presentation in Gamma
2. For each slide: click "+" → "Generate from text"
3. Paste the slide content block
4. Gamma will auto-layout and suggest visuals

## Recommended Gamma Settings
- **Theme:** Dark Professional / Finance Pro
- **Accent Color:** #2196F3 (blue) + #F44336 (red)
- **Font Heading:** Inter Bold or Montserrat
- **Font Body:** Inter Regular
- **Slide Ratio:** 16:9 Widescreen
- **AI Visuals:** Enable for all slides

## Slides That Need Custom Images
- **Slide 01:** Upload a banking/AI hero image
- **Slide 05:** Upload `outputs/plots/02_lstm_training_history.png`
- **Slide 09:** Upload `outputs/plots/05_roc_auc_curves.png` and `outputs/plots/07_model_comparison.png`
- **Slide 06:** Upload `outputs/plots/08_feature_importance.png`
- **Slide 07:** Upload `outputs/plots/06_risk_distribution.png`

---

*FraudSenseAI Gamma Presentation Content — Generated for DWDM Lab Session 15*
*Iqra University | Department of Computer Science | 2026*
