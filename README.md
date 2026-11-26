# Credit Card Fraud Detection

> **XGBoost · SMOTE · Random Undersampling · SHAP Explainability · Streamlit Dashboard**

A production-grade, end-to-end machine learning pipeline for detecting credit card fraud on highly imbalanced transactional data. The project combines gradient-boosted classification, time-based feature engineering, three class-imbalance handling strategies, SHAP-driven explainability, and an interactive five-tab Streamlit dashboard for real-time operational decision-making.

---

## Table of Contents

- [Project Overview](#-project-overview)
- [Key Results](#-key-results)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [Imbalance Handling Techniques](#-imbalance-handling-techniques)
- [Model Training & Evaluation](#-model-training--evaluation)
- [Cost Optimization](#-cost-optimization)
- [SHAP Explainability](#-shap-explainability)
- [Streamlit Dashboard](#-streamlit-dashboard)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Results Summary](#-results-summary)
- [Dependencies](#-dependencies)
- [References](#-references)

---

## Project Overview

Credit card fraud costs the global economy over **$33 billion annually** (Nilson Report, 2023). Detecting it is a uniquely difficult machine learning problem due to:

- **Extreme class imbalance** — fraud represents only **0.173%** of all transactions
- **Temporal dynamics** — fraud clusters at specific times and follows burst velocity patterns
- **Asymmetric costs** — a missed fraud ($500) costs 100× more than a false alarm ($5)
- **Regulatory requirements** — automated decisions must be interpretable and auditable

This project addresses all four challenges through a modular, reproducible pipeline covering data ingestion, feature engineering, three imbalance-handling strategies, threshold-optimised classification, SHAP explainability, and an interactive Streamlit dashboard.

---

## Key Results

All results produced at **threshold = 0.30** on a held-out 20% stratified test set (56,962 transactions).

| Technique | Precision | Recall | F1-Score | AUC-ROC | Total Cost |
|---|---|---|---|---|---|
| **SMOTE** ⭐ | **0.874** | **0.847** | **0.860** | **0.9797** | **$7,560** |
| scale_pos_weight | 0.837 | 0.837 | 0.837 | 0.9734 | $8,080 |
| Random Undersampling | 0.025 | 0.939 | 0.049 | 0.9742 | $20,680 |

> **SMOTE is the recommended production strategy** — it outperforms scale_pos_weight on every metric and delivers the lowest business cost.

### Confusion Matrix at Threshold 0.30

| Technique | TP | FP | FN | TN |
|---|---|---|---|---|
| scale_pos_weight | 82 | 16 | 16 | 56,848 |
| SMOTE | 83 | 12 | 15 | 56,852 |
| Random Undersampling | 92 | 3,536 | 6 | 53,328 |

### Optimal Threshold Cost Analysis

| Technique | Optimal Threshold | FP | FN | Min Cost |
|---|---|---|---|---|
| scale_pos_weight | 0.010 | 70 | 11 | $5,850 |
| SMOTE | 0.010 | 109 | 11 | $6,045 |
| Random Undersampling | 0.500 | 2,471 | 7 | $15,855 |

---

## Architecture

The pipeline is organised into six sequential stages, from raw CSV ingestion through the live Streamlit dashboard. Each stage is independently testable and cacheable.

```mermaid
flowchart TD
    %% ── NODE STYLES ──────────────────────────────────────────
    classDef ingestion    fill:#1a3a5c,stroke:#0d2137,color:#e8f4fd,font-weight:bold
    classDef engineering  fill:#1565c0,stroke:#0d47a1,color:#e3f2fd,font-weight:bold
    classDef split        fill:#4a148c,stroke:#311b92,color:#f3e5f5,font-weight:bold
    classDef spw          fill:#1b5e20,stroke:#0a3d10,color:#e8f5e9,font-weight:bold
    classDef smote        fill:#2e7d32,stroke:#1b5e20,color:#e8f5e9,font-weight:bold
    classDef undersamp    fill:#558b2f,stroke:#33691e,color:#f1f8e9,font-weight:bold
    classDef training     fill:#e65100,stroke:#bf360c,color:#fff3e0,font-weight:bold
    classDef evaluation   fill:#b71c1c,stroke:#7f0000,color:#ffebee,font-weight:bold
    classDef cost         fill:#f57f17,stroke:#e65100,color:#fff8e1,font-weight:bold
    classDef shap         fill:#880e4f,stroke:#560027,color:#fce4ec,font-weight:bold
    classDef dashboard    fill:#004d40,stroke:#00251a,color:#e0f2f1,font-weight:bold
    classDef output       fill:#263238,stroke:#102027,color:#eceff1,font-weight:bold
    classDef decision     fill:#37474f,stroke:#102027,color:#eceff1,font-weight:bold

    %% ── STAGE 1 · DATA INGESTION ─────────────────────────────
    A1[("`**creditcard.csv**
    284,807 rows · 31 cols`")]:::ingestion
    A2["`**Validate Schema**
    Zero nulls confirmed
    67.4 MB in memory`"]:::ingestion

    %% ── STAGE 2 · FEATURE ENGINEERING ───────────────────────
    B1["`**Cyclic Time Encoding**
    Hour_sin · Hour_cos`"]:::engineering
    B2["`**Night-time Flag**
    Is_Night  0/1`"]:::engineering
    B3["`**Transaction Velocity**
    Time_Diff · Time_Diff_Change`"]:::engineering
    B4["`**Rolling Statistics**
    Amount_Mean_1hr
    Amount_Std_1hr
    Tx_Count_1hr`"]:::engineering
    B5["`**Feature Matrix**
    38 features
    28 PCA + Amount + 9 engineered`"]:::engineering

    %% ── STAGE 3 · STRATIFIED SPLIT ──────────────────────────
    C1["`**Stratified Train/Test Split**
    80% Train · 20% Test
    random_state = 42`"]:::split
    C2["`**Training Set**
    227,845 samples
    Legit: 227,451 · Fraud: 394`"]:::split
    C3["`**Test Set  — held out**
    56,962 samples
    Legit: 56,864 · Fraud: 98`"]:::split

    %% ── STAGE 4a · BRANCH 1: scale_pos_weight ───────────────
    D1["`**No Resampling**
    Original imbalanced set
    227,845 samples`"]:::spw
    D2["`**scale_pos_weight**
    = 577.29
    Loss up-weighted`"]:::spw
    D3["`**XGBClassifier — SPW**
    eval_metric: logloss`"]:::spw

    %% ── STAGE 4b · BRANCH 2: SMOTE ──────────────────────────
    E1["`**SMOTE**
    k_neighbors = 5
    synthetic fraud samples`"]:::smote
    E2["`**Balanced Training Set**
    454,902 samples
    227,451 per class`"]:::smote
    E3["`**XGBClassifier — SMOTE**
    eval_metric: logloss`"]:::smote

    %% ── STAGE 4c · BRANCH 3: Undersampling ──────────────────
    F1["`**RandomUnderSampler**
    Majority class reduced`"]:::undersamp
    F2["`**Reduced Training Set**
    788 samples
    394 per class`"]:::undersamp
    F3["`**XGBClassifier — RUS**
    eval_metric: logloss`"]:::undersamp

    %% ── STAGE 5 · SHARED EVALUATION ─────────────────────────
    G1["`**Threshold = 0.30**
    predict_proba → binary`"]:::evaluation
    G2["`**Metrics**
    Precision · Recall
    F1-Score · AUC-ROC`"]:::evaluation
    G3["`**Confusion Matrix**
    TP · FP · FN · TN`"]:::evaluation

    %% ── STAGE 6 · COST ANALYSIS ─────────────────────────────
    H1["`**Cost Model**
    FP = $5 · FN = $500`"]:::cost
    H2["`**Threshold Sweep**
    0.01 → 0.50  (40 steps)`"]:::cost
    H3["`**Optimal Threshold**
    Min total cost per model`"]:::cost

    %% ── STAGE 7 · SHAP EXPLAINABILITY ───────────────────────
    I1["`**TreeExplainer**
    500-sample test subset`"]:::shap
    I2["`**Global Importance**
    Bar chart · Beeswarm
    Top feature: V14`"]:::shap
    I3["`**Interaction Values**
    Top pair: V14 × V12`"]:::shap
    I4["`**Cross-Technique**
    SHAP comparison
    SPW · SMOTE · RUS`"]:::shap

    %% ── STAGE 8 · STREAMLIT DASHBOARD ───────────────────────
    J1["`**Tab 1 — Overview**
    KPIs · CM · ROC
    Threshold sensitivity`"]:::dashboard
    J2["`**Tab 2 — Comparison**
    Table · Bar · Scatter
    Training size chart`"]:::dashboard
    J3["`**Tab 3 — Cost**
    Cards · Stacked bar
    Cost curve · Opt table`"]:::dashboard
    J4["`**Tab 4 — SHAP**
    Beeswarm · Bar
    Interaction plot`"]:::dashboard
    J5["`**Tab 5 — Temporal**
    Hourly · Night rate
    Amount · Velocity`"]:::dashboard

    %% ── OUTPUTS ─────────────────────────────────────────────
    K1["`**Best Model**
    SMOTE · F1 = 0.860
    Cost = $7,560`"]:::output
    K2["`**Report**
    Fraud_Detection_
    Report_v3.docx`"]:::output

    %% ── FLOW ─────────────────────────────────────────────────
    A1 --> A2
    A2 --> B1 & B2 & B3 & B4
    B1 & B2 & B3 & B4 --> B5
    B5 --> C1
    C1 --> C2 & C3

    %% Branch 1
    C2 --> D1 --> D2 --> D3

    %% Branch 2
    C2 --> E1 --> E2 --> E3

    %% Branch 3
    C2 --> F1 --> F2 --> F3

    %% All branches → shared evaluation on held-out test set
    D3 & E3 & F3 --> G1
    C3 -.->|held-out test set| G1
    G1 --> G2 & G3

    %% Cost analysis
    G3 --> H1 --> H2 --> H3

    %% SHAP
    D3 --> I1
    E3 --> I1
    F3 --> I1
    I1 --> I2 & I3 & I4

    %% Dashboard
    G2 & G3 & H3 & I2 & I3 & I4 --> J1 & J2 & J3 & J4 & J5

    %% Outputs
    J1 & J2 & J3 --> K1
    J4 & J5 --> K2
```

### Stage Descriptions

| Stage | Component | Purpose |
|---|---|---|
| **1 — Ingestion** | Pandas CSV loader | Load 284,807 transactions, validate schema, confirm zero nulls |
| **2 — Engineering** | NumPy / Pandas | Add 9 temporal features; produce 38-feature matrix |
| **3 — Split** | scikit-learn StratifiedKFold | 80/20 stratified split; resampling applied only to training set |
| **4a — SPW** | XGBoost native | No resampling; loss up-weighted by 577.29 |
| **4b — SMOTE** | imbalanced-learn | Generate 227,057 synthetic fraud samples via k-NN interpolation |
| **4c — RUS** | imbalanced-learn | Discard 227,057 legitimate samples; 788 total training samples |
| **5 — Evaluation** | scikit-learn | Precision, Recall, F1, AUC-ROC, confusion matrix on shared test set |
| **6 — Cost** | Custom sweep | Threshold sweep 0.01→0.50; identify minimum-cost operating point |
| **7 — SHAP** | shap TreeExplainer | Global importance, beeswarm, interaction values, cross-technique comparison |
| **8 — Dashboard** | Streamlit | Five-tab interactive app; live threshold and cost controls |

---

## Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Origin:** Worldline & Machine Learning Group, Université Libre de Bruxelles

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 (0.173%) |
| Legitimate transactions | 284,315 (99.827%) |
| Features | 31 (Time, Amount, V1–V28, Class) |
| Missing values | None |
| Time span | 2 days, European cardholders, September 2013 |
| File size | 67.4 MB |

> **V1–V28** are PCA-anonymised features applied to protect cardholder privacy. Raw feature names are not available.

---

## Feature Engineering

Nine temporal features are engineered from `Time` and `Amount` before modelling:

| Feature | Formula / Logic | Purpose |
|---|---|---|
| `Hour` | `(Time // 3600) % 24` | Hour of day (0–23) |
| `Is_Night` | `1 if Hour < 6 or Hour > 22` | Binary night-time flag |
| `Hour_sin` | `sin(2π × Hour / 24)` | Cyclic time encoding (sine) |
| `Hour_cos` | `cos(2π × Hour / 24)` | Cyclic time encoding (cosine) |
| `Time_Diff` | `Time.diff()` | Seconds since previous transaction |
| `Time_Diff_Change` | `Time_Diff.diff()` | Acceleration in transaction velocity |
| `Tx_Count_1hr` | `Time.rolling(3600).count()` | Transaction count in previous hour |
| `Amount_Mean_1hr` | `Amount.rolling(50).mean()` | Rolling mean of recent amounts |
| `Amount_Std_1hr` | `Amount.rolling(50).std()` | Rolling std dev of recent amounts |

> **Key finding from SHAP:** V14 is the single most important feature (mean |SHAP| ≈ 2.5), followed by V4 and V12. Among engineered features, `Hour_sin` and `Amount` carry meaningful signal, with `Hour_sin` being disproportionately elevated by the undersampling model.

---

## Imbalance Handling Techniques

Three strategies were benchmarked under identical conditions (same model, same split, same threshold):

### 1. `scale_pos_weight` (XGBoost Native)

```python
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
# → 577.29

model = XGBClassifier(scale_pos_weight=scale_pos_weight, ...)
```

- Training set **unchanged** (227,845 samples)
- Fraud classification errors up-weighted during loss computation
- No data creation or destruction
- Lowest computational overhead

### 2. SMOTE (Synthetic Minority Over-sampling Technique)

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
# → 227,451 legitimate + 227,451 fraud = 454,902 total
```

- Generates **227,057 synthetic fraud samples** via k-NN interpolation in feature space
- Balanced 50/50 training set
- **Recommended strategy** — best F1 (0.860) and lowest cost ($7,560)

### 3. Random Undersampling

```python
from imblearn.under_sampling import RandomUnderSampler

rus = RandomUnderSampler(sampling_strategy='auto', random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)
# → 394 legitimate + 394 fraud = 788 total
```

- Discards **227,057 legitimate samples** randomly
- Reduces training set by 99.65%
- ⚠️ **Not recommended** — catastrophic precision collapse (0.025), 3,536 false positives

---

## Model Training & Evaluation

```python
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import roc_auc_score

# Consistent across all three branches
model = XGBClassifier(eval_metric='logloss', use_label_encoder=False, random_state=42)
model.fit(X_train_<variant>, y_train_<variant>)

# Threshold tuning — default 0.30 (lower than 0.50 to prioritise recall)
probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.30).astype(int)
```

**Evaluation metrics used:**

| Metric | Why it matters in fraud detection |
|---|---|
| **Precision** | Fraction of fraud alerts that are real fraud (false alarm rate) |
| **Recall** | Fraction of actual fraud cases caught (miss rate) |
| **F1-Score** | Harmonic mean; penalises imbalance between precision and recall |
| **AUC-ROC** | Discriminative ability across all thresholds; threshold-independent |
| **Confusion matrix** | Raw TP/FP/FN/TN for direct cost modelling |

> **Raw accuracy is not reported** — at 0.173% fraud prevalence, a trivial "predict all legitimate" classifier scores 99.827% accuracy.

---

## Cost Optimization

A financial cost model maps error counts to business impact:

```python
cost_fp = 5    # Blocked legitimate transaction: customer service + re-issuance
cost_fn = 500  # Missed fraud: chargeback + regulatory + reputational damage

total_cost = fp * cost_fp + fn * cost_fn
```

**Threshold sweep** (0.01 → 0.50, 40 steps) for scale_pos_weight:

| Threshold | FP | FN | Total Cost |
|---|---|---|---|
| **0.010 (Optimal)** | **70** | **11** | **$5,850** |
| 0.036 | 13 | 12 | $6,635 |
| 0.062 | 12 | 13 | $7,100 |
| 0.300 (Default) | 16 | 16 | $8,080 |

**Cross-technique optimal thresholds:**

| Technique | Optimal Threshold | Min Cost |
|---|---|---|
| scale_pos_weight | 0.010 | $5,850 |
| SMOTE | 0.010 | $6,045 |
| Random Undersampling | 0.500 | $15,855 |

---

## SHAP Explainability

SHAP (SHapley Additive exPlanations) provides model-agnostic, mathematically grounded explanations for every prediction.

```python
import shap

X_sample = X_test.sample(500, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Global importance
shap.summary_plot(shap_values, X_sample, plot_type='bar')   # Bar chart
shap.summary_plot(shap_values, X_sample)                    # Beeswarm

# Pairwise interactions
shap_interaction_values = explainer.shap_interaction_values(X_sample)
# Top interacting pair: V14 × V12
```

**Top features by mean |SHAP value| (scale_pos_weight model):**

| Rank | Feature | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | V14 | ~2.50 | Negative V14 → strong fraud signal |
| 2 | V4 | ~2.00 | Positive V4 → fraud indicator |
| 3 | V12 | ~1.80 | Negative V12 → fraud signal |
| 4 | V10 | ~1.20 | Contextual |
| 5 | V11 | ~1.10 | Contextual |
| 6 | Amount | ~0.70 | Higher amounts elevate fraud probability |
| 7 | Hour_sin | ~0.50 | Night-time encoding |

**Top interaction:** V14 × V12 — the SHAP dependence plot shows that the fraud-driving effect of low V14 values is further amplified when V12 is also negative.

---

## Streamlit Dashboard

Run the interactive dashboard:

```bash
streamlit run app_explainability.py
# Opens at http://localhost:8501
```

### Five Tabs

| Tab | Contents |
|---|---|
| **📊 Overview** | KPI cards (Precision/Recall/F1/AUC/Cost), confusion matrix heatmap, ROC curve overlay (all 3 techniques), threshold sensitivity curve |
| **⚖️ Technique Comparison** | Live summary table, grouped bar chart, 3× confusion matrices, training set composition chart, FP vs FN scatter plot |
| **💰 Cost Analysis** | Cost metric cards, stacked FP+FN cost bar chart, cost-vs-threshold curve, cross-technique optimal threshold table |
| **🔍 SHAP Explainability** | Model-selectable SHAP bar + beeswarm, cross-technique top-10 importance comparison, interaction dependence plot |
| **⏱️ Temporal Analysis** | Hourly transaction volume, night/day fraud rate, amount distribution, per-hour detection rate, rolling velocity chart |

### Sidebar Controls

| Control | Effect |
|---|---|
| **Active model** radio | Switches which model is inspected in Overview and Temporal tabs |
| **Threshold** slider (0.01–0.99) | Live-updates all metrics, confusion matrices, and cost figures across all tabs |
| **Cost per FP ($)** | Adjusts cost model; updates all cost calculations and optimal threshold table |
| **Cost per FN ($)** | Adjusts cost model; updates all cost calculations and optimal threshold table |
| **Sweep thresholds for** dropdown | Selects which model's cost curve is shown in the Cost Analysis tab |

---

## Project Structure

```text
fraudshield-ml-pipeline/
├── creditcard.csv                                               # Source dataset
├── fraud_detection_enhanced2.py                                 # Main pipeline script
├── fraud_detection_enhanced2.html                               # Rendered HTML report
├── app_explainability.py                                        # Streamlit dashboard
├── Fraud_Detection_Report.pdf                                   # Technical report
├── about_data.pdf                                               # Dataset schema
├── achitecture.png / fraud_detection_pipeline_architecture.svg  # Architecture diagrams
├── confusion_matrices.png / technique_comparison.png            # Visualization plots
├── requirements.txt                                             # Python dependencies
├── setup_env.sh                                                 # Environment setup script
└── README.md                                                    # Documentation
```

---

## Installation & Setup

### Option A — Automated (recommended)

```bash
# Clone or download the project, then:
bash setup_env.sh
```

The script will:
1. Check Python 3.9+ is available
2. Create a virtual environment `fraud_detection_env/`
3. Upgrade pip
4. Install all packages from `requirements.txt`
5. Print activation instructions

### Option B — Manual

```bash
# Create and activate environment
python3 -m venv fraud_detection_env
source fraud_detection_env/bin/activate        # Linux / macOS
# fraud_detection_env\Scripts\activate.bat     # Windows cmd
# fraud_detection_env\Scripts\Activate.ps1     # Windows PowerShell

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Download the Dataset

```bash
# Via Kaggle CLI (requires kaggle.json API key)
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip

# Or download manually from:
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
```

Place `creditcard.csv` in the project root directory.

---

## Usage

### Run the pipeline
```bash
python fraud_detection_enhanced2.py
```
Executes training, evaluation, and generates metrics/SHAP visuals.

### Launch the Streamlit dashboard
```bash
streamlit run app_explainability.py
```
Starts the interactive dashboard locally.

Outputs: confusion matrix, precision/recall/F1, cost optimisation table, SHAP plots.

### Run the enhanced comparison pipeline

Open `fraud_detection_enhanced.html` in a Jupyter environment, or run the corresponding `.ipynb` notebook. This executes all three techniques and produces the comparison table and visualisations.

### Launch the Streamlit dashboard

```bash
streamlit run app_explainability.py
```

The dashboard trains all three models on startup (cached after the first run) and opens at `http://localhost:8501`.

---

## Results Summary

### Performance at Threshold 0.30

```
======================================================
FINAL COMPARISON
======================================================
                           Precision  Recall  F1     AUC-ROC  TP   FP    FN  TN
scale_pos_weight (XGBoost)  0.8367    0.8367  0.8367  0.9734  82   16    16  56848
SMOTE (oversampling)        0.8737    0.8469  0.8601  0.9797  83   12    15  56852
Random Undersampling        0.0254    0.9388  0.0494  0.9742  92   3536   6  53328

======================================================
COST ANALYSIS  (FP=$5 | FN=$500)
======================================================
scale_pos_weight (XGBoost)    Total cost = $8,080   (FP cost=$80,   FN cost=$8,000)
SMOTE (oversampling)          Total cost = $7,560   (FP cost=$60,   FN cost=$7,500)
Random Undersampling          Total cost = $20,680  (FP cost=$17,680, FN cost=$3,000)
```

---

A full write-up of the methodology, results framing, business value, and other considerations is available in [Fraud Detection Report](./Fraud_Detection_Report.pdf).

## Dependencies

| Package | Min Version | Purpose |
|---|---|---|
| `pandas` | 2.0.0 | Data loading and manipulation |
| `numpy` | 1.25.0 | Numerical operations, cyclic encoding |
| `scikit-learn` | 1.4.0 | Train/test split, metrics, confusion matrix |
| `xgboost` | 2.0.0 | Gradient-boosted tree classifier |
| `imbalanced-learn` | 0.12.0 | SMOTE and RandomUnderSampler |
| `shap` | 0.45.0 | TreeExplainer, SHAP values, interaction values |
| `matplotlib` | 3.7.0 | Visualisation |
| `seaborn` | 0.13.0 | Heatmaps (confusion matrices) |
| `streamlit` | 1.35.0 | Interactive dashboard |
| `scipy` | 1.11.0 | imbalanced-learn internal dependency |
| `joblib` | 1.3.0 | Model serialisation and caching |
| `jupyter` | 1.0.0 | Notebook development (optional) |
| `ipywidgets` | 8.1.0 | SHAP interactive plots in Jupyter (optional) |

Install all at once:

```bash
pip install -r requirements.txt
```

---

## References

1. Dal Pozzolo, A., et al. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* ACM SIGKDD.
3. Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
4. Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
5. Lemaitre, G., et al. (2017). *Imbalanced-learn: A Python Toolbox.* JMLR, 18(17), 1–5.
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
7. Nilson Report. (2023). *Global Card Fraud Losses Forecast to Reach $40.63 Billion in 2027.* Issue 1232.
8. Kaggle / ML Group ULB. (2018). [Credit Card Fraud Detection Dataset.](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
9. He, H., et al. (2008). *ADASYN: Adaptive Synthetic Sampling.* IEEE IJCNN, 1322–1328.
10. Streamlit Inc. (2024). [Streamlit Documentation.](https://docs.streamlit.io)

---

<div align="center">

**Credit Card Fraud Detection** · XGBoost + SMOTE + SHAP + Streamlit · Academic Project 2026

</div>
