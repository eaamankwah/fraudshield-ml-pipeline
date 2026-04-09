#!/usr/bin/env python
# coding: utf-8

# # Fraud Detection

# In[1]:


# -------------------------
# 1. Install required packages
# -------------------------


# In[2]:


#!pip install xgboost shap streamlit


# In[3]:


#!pip install ipywidgets


# In[4]:


# -------------------------
# 1. Install dependencies
# -------------------------
# imbalanced-learn provides both SMOTE and RandomUnderSampler
#!pip install imbalanced-learn


# In[5]:


# -------------------------
# 2. Import libraries
# -------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier


# In[6]:


import streamlit as st  # Streamlit library for building interactive web UIs


# In[7]:


# -------------------------
# 3. Load Dataset
# -------------------------
df = pd.read_csv('creditcard.csv')


# In[8]:


df.head()


# In[9]:


df.shape


# In[10]:


df.info()


# In[11]:


# -------------------------
# 4. Time-based Feature Engineering
# -------------------------
df['Hour'] = (df['Time'] // 3600) % 24
df['Is_Night'] = df['Hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
df = df.sort_values(by='Time')
df['Time_Diff'] = df['Time'].diff().fillna(0)
df['Time_Diff_Change'] = df['Time_Diff'].diff().fillna(0)
df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)


# In[12]:


# Transaction velocity and rolling statistics
window_size = 50
df['Tx_Count_1hr'] = df['Time'].rolling(window=3600).count().fillna(0)
df['Amount_Mean_1hr'] = df['Amount'].rolling(window=window_size).mean().fillna(0)
df['Amount_Std_1hr'] = df['Amount'].rolling(window=window_size).std().fillna(0)


# In[13]:


# -------------------------
# 5. Define features and target
# -------------------------
features = ['Amount','Hour','Is_Night','Time_Diff','Time_Diff_Change','Tx_Count_1hr',
            'Amount_Mean_1hr','Amount_Std_1hr','Hour_sin','Hour_cos'] + [col for col in df.columns if col.startswith('V')]
X = df[features]
y = df['Class']


# In[14]:


# -------------------------
# 6. Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


# In[15]:


# -------------------------
# 7. Compute scale_pos_weight for imbalance
# -------------------------
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])


# In[16]:


# -------------------------
# 8. Train XGBoost Model
# -------------------------
model = XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', use_label_encoder=False)
model.fit(X_train, y_train)


# In[17]:


# -------------------------
# 9. Predictions and Threshold Tuning
# -------------------------
threshold = 0.3
probs = model.predict_proba(X_test)[:,1]
preds = (probs >= threshold).astype(int)

precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")


# In[18]:


# -------------------------
# 10. Confusion Matrix
# -------------------------
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
print(f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")


# In[19]:


# -------------------------
# 11. Cost Optimization
# -------------------------
cost_fp = 5
cost_fn = 500
thresholds = np.linspace(0.01, 0.5, 20)
cost_results = []
for t in thresholds:
    preds_t = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_t).ravel()
    cost = fp * cost_fp + fn * cost_fn
    cost_results.append((t, cost))
df_cost = pd.DataFrame(cost_results, columns=['Threshold','Cost'])
print(df_cost.sort_values('Cost').head())


# In[20]:


# -------------------------
# 12. SHAP Global Explainability
# -------------------------
X_sample = X_test.sample(1000, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)
shap.summary_plot(shap_values, X_sample)
shap.summary_plot(shap_values, X_sample, plot_type='bar')


# In[21]:


# -------------------------
# 13. SHAP Interaction Values
# -------------------------
shap_interaction_values = explainer.shap_interaction_values(X_sample)
shap.summary_plot(shap_interaction_values, X_sample)


# ## Imbalanced Data Handling

# In[22]:


# ============================================================
# Credit Card Fraud Detection — Imbalance Handling Comparison
# SMOTE vs Random Undersampling vs scale_pos_weight (XGBoost)
# ============================================================


# In[23]:


# -------------------------
# 2. Imports
# -------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from xgboost import XGBClassifier

# SMOTE: Synthetic Minority Over-sampling Technique
from imblearn.over_sampling import SMOTE

# RandomUnderSampler: randomly removes majority-class samples
from imblearn.under_sampling import RandomUnderSampler


# In[24]:


# -------------------------
# 3. Load & prepare data
# -------------------------
df = pd.read_csv('creditcard.csv')

# --- Time-based feature engineering (same as baseline pipeline) ---
df['Hour']             = (df['Time'] // 3600) % 24
df['Is_Night']         = df['Hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
df                     = df.sort_values(by='Time')
df['Time_Diff']        = df['Time'].diff().fillna(0)
df['Time_Diff_Change'] = df['Time_Diff'].diff().fillna(0)
df['Hour_sin']         = np.sin(2 * np.pi * df['Hour'] / 24)
df['Hour_cos']         = np.cos(2 * np.pi * df['Hour'] / 24)

window = 50
df['Tx_Count_1hr']    = df['Time'].rolling(window=3600).count().fillna(0)
df['Amount_Mean_1hr'] = df['Amount'].rolling(window=window).mean().fillna(0)
df['Amount_Std_1hr']  = df['Amount'].rolling(window=window).std().fillna(0)


# In[25]:


# --- Feature matrix and target ---
v_cols    = [c for c in df.columns if c.startswith('V')]
eng_cols  = ['Amount','Hour','Is_Night','Time_Diff','Time_Diff_Change',
             'Tx_Count_1hr','Amount_Mean_1hr','Amount_Std_1hr','Hour_sin','Hour_cos']
features  = eng_cols + v_cols

X = df[features]
y = df['Class']

# --- Stratified 80/20 split BEFORE any resampling ---
# Resampling must ONLY be applied to the training set to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training set — Legitimate: {sum(y_train==0)}, Fraud: {sum(y_train==1)}")
print(f"Test set     — Legitimate: {sum(y_test==0)},  Fraud: {sum(y_test==1)}\n")


# In[26]:


# ============================================================
# HELPER: evaluate and print a trained model's results
# ============================================================
def evaluate_model(model, X_test, y_test, threshold=0.3, label="Model"):
    """
    Predict at a custom probability threshold, then print
    precision, recall, F1, AUC-ROC, and the confusion matrix.
    Returns a dict of metrics for later comparison.
    """
    probs  = model.predict_proba(X_test)[:, 1]    # Probability of fraud class
    preds  = (probs >= threshold).astype(int)      # Apply threshold

    precision = precision_score(y_test, preds)
    recall    = recall_score(y_test, preds)
    f1        = f1_score(y_test, preds)
    auc       = roc_auc_score(y_test, probs)       # AUC uses raw probabilities
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    print(f"{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Precision : {precision:.3f}")
    print(f"  Recall    : {recall:.3f}")
    print(f"  F1-Score  : {f1:.3f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(classification_report(y_test, preds, target_names=['Legit','Fraud']))

    return dict(label=label, precision=precision, recall=recall, f1=f1,
                auc=auc, tp=tp, fp=fp, fn=fn, tn=tn)


# In[27]:


# ============================================================
# METHOD 1 — scale_pos_weight (XGBoost native class weighting)
# ============================================================
# No resampling at all. The imbalance is handled internally by
# XGBoost: minority class errors are up-weighted by the ratio
# of (negative samples) / (positive samples).

scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
print(f"scale_pos_weight = {scale_pos_weight:.2f}\n")

model_spw = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
model_spw.fit(X_train, y_train)

results_spw = evaluate_model(
    model_spw, X_test, y_test,
    threshold=0.3,
    label="scale_pos_weight (XGBoost)"
)


# In[28]:


# ============================================================
# METHOD 2 — SMOTE (Synthetic Minority Over-sampling Technique)
# ============================================================
# SMOTE generates NEW synthetic fraud samples by interpolating
# between existing fraud examples in feature space, balancing
# the classes WITHOUT simply duplicating existing rows.
# After SMOTE the training set becomes 50/50 legitimate/fraud.

smote = SMOTE(
    sampling_strategy='auto',   # 'auto' = resample minority to match majority count
    k_neighbors=5,              # Number of nearest neighbours used to synthesise each new sample
    random_state=42
)

# fit_resample returns the resampled feature matrix and labels
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE — Legitimate: {sum(y_train_smote==0)}, Fraud: {sum(y_train_smote==1)}\n")

# Standard XGBoost (no scale_pos_weight needed — classes are now balanced)
model_smote = XGBClassifier(
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
model_smote.fit(X_train_smote, y_train_smote)

results_smote = evaluate_model(
    model_smote, X_test, y_test,
    threshold=0.3,
    label="SMOTE (oversampling)"
)


# In[29]:


# ============================================================
# METHOD 3 — Random Undersampling
# ============================================================
# Randomly REMOVES majority-class (legitimate) samples until
# the class ratio reaches the desired sampling_strategy.
# This dramatically shrinks the training set, which can cause
# the model to lose important legitimate-transaction patterns.

rus = RandomUnderSampler(
    sampling_strategy='auto',   # 'auto' = undersample majority to match minority count
    random_state=42
)

X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

print(f"\nAfter Random Undersampling — Legitimate: {sum(y_train_rus==0)}, Fraud: {sum(y_train_rus==1)}\n")

# Standard XGBoost on the reduced, balanced training set
model_rus = XGBClassifier(
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
model_rus.fit(X_train_rus, y_train_rus)

results_rus = evaluate_model(
    model_rus, X_test, y_test,
    threshold=0.3,
    label="Random Undersampling"
)


# In[30]:


# ============================================================
# COMPARISON TABLE
# ============================================================
results_all = [results_spw, results_smote, results_rus]
df_compare  = pd.DataFrame(results_all).set_index('label')

print("\n" + "="*70)
print("  FINAL COMPARISON")
print("="*70)
print(df_compare[['precision','recall','f1','auc','tp','fp','fn','tn']].to_string())


# In[31]:


# ============================================================
# COST ANALYSIS (FP=$5, FN=$500)
# ============================================================
cost_fp, cost_fn = 5, 500

print("\n" + "="*70)
print("  COST ANALYSIS  (FP=$5 | FN=$500)")
print("="*70)
for r in results_all:
    total = r['fp'] * cost_fp + r['fn'] * cost_fn
    print(f"  {r['label']:<35} Total cost = ${total:,}  "
          f"(FP cost=${r['fp']*cost_fp}, FN cost=${r['fn']*cost_fn})")


# In[32]:


# ============================================================
# VISUALISATION — comparison bar charts
# ============================================================
metrics    = ['precision', 'recall', 'f1', 'auc']
tech_names = [r['label'] for r in results_all]
colors     = ['#2E5F8A', '#4CAF50', '#E67E22']

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Imbalance Handling Technique Comparison', fontsize=14, fontweight='bold')

for ax, metric in zip(axes, metrics):
    vals = [r[metric] for r in results_all]
    bars = ax.bar(range(len(tech_names)), vals, color=colors, width=0.55, edgecolor='white')
    ax.set_xticks(range(len(tech_names)))
    ax.set_xticklabels(['scale_pos_\nweight', 'SMOTE', 'Random\nUndersamp.'], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(metric.upper(), fontsize=11, fontweight='bold')
    ax.set_ylabel('Score')
    ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('technique_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# In[33]:


# ============================================================
# VISUALISATION — Confusion matrices (side-by-side)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')

for ax, r in zip(axes, results_all):
    cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Predicted Legit', 'Predicted Fraud'],
                yticklabels=['Actual Legit', 'Actual Fraud'])
    ax.set_title(r['label'], fontsize=10)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()


# In[34]:


# ============================================================
# app_explainability.py
# Credit Card Fraud Detection — Enhanced Streamlit Dashboard
# Covers: scale_pos_weight | SMOTE | Random Undersampling
# Run: streamlit run app_explainability.py
# ============================================================


# In[ ]:




