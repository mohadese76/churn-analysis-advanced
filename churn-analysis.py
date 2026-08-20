"""
Customer Churn Analysis - Moha Data Lab
Graduate / research-level version: statistical inference, survival analysis,
bootstrap confidence intervals, and model diagnostics on top of the
standard ML pipeline.

Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve, brier_score_loss
)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE
import shap

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test


RANDOM_STATE = 42
N_BOOTSTRAP = 1000


# ======================================================================
# STEP 1 — Load and initial inspection
# ======================================================================
print("=" * 70)
print("STEP 1: Data loading and initial inspection")
print("=" * 70)

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print(f"Records: {len(df):,} | Columns: {len(df.columns)}")

# TotalCharges is stored as text and contains blanks for new customers
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"\nMissing values after coercion:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)
print(f"After dropping incomplete rows: {len(df):,} records")

print(f"\nChurn distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.2f}%")


# ======================================================================
# STEP 2 — Exploratory data analysis
# ======================================================================
print("\n" + "=" * 70)
print("STEP 2: Exploratory data analysis")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
contract_churn['Yes'].plot(kind='bar', ax=axes[0], color='#E8734A')
axes[0].set_title('Churn Rate by Contract Type', fontsize=14)
axes[0].set_ylabel('Churn rate (%)')
axes[0].tick_params(axis='x', rotation=20)

sns.histplot(data=df, x='tenure', hue='Churn', bins=30, kde=True, ax=axes[1])
axes[1].set_title('Tenure Distribution by Churn Status', fontsize=14)
axes[1].set_xlabel('Tenure (months)')

sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[2])
axes[2].set_title('Monthly Charges by Churn Status', fontsize=14)

plt.tight_layout()
plt.savefig('eda_key_insights.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nChurn rate by contract type:")
print(contract_churn['Yes'].round(1))


# ======================================================================
# STEP 3 — Preprocessing
# ======================================================================
print("\n" + "=" * 70)
print("STEP 3: Preprocessing")
print("=" * 70)

df_clean = df.copy()
df_clean['churn_binary'] = (df_clean['Churn'] == 'Yes').astype(int)

categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                     'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                     'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                     'PaperlessBilling', 'PaymentMethod']

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col + '_enc'] = le.fit_transform(df_clean[col])
    encoders[col] = le

feature_cols = [c + '_enc' for c in categorical_cols] + ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
feature_names = categorical_cols + ['tenure', 'monthly_charges', 'total_charges', 'senior_citizen']

X = df_clean[feature_cols]
y = df_clean['churn_binary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")


# ======================================================================
# STEP 4 — Inferential logistic regression (statsmodels)
# Graduate-level addition: coefficients, standard errors, p-values,
# confidence intervals, and odds ratios — not just a black-box classifier.
# ======================================================================
print("\n" + "=" * 70)
print("STEP 4: Inferential logistic regression (statsmodels)")
print("=" * 70)

X_train_sm = sm.add_constant(X_train.astype(float))
logit_model = sm.Logit(y_train, X_train_sm)
logit_result = logit_model.fit(disp=0)

print(logit_result.summary())

# Odds ratios with 95% confidence intervals
odds_ratios = pd.DataFrame({
    'coef': logit_result.params,
    'OR': np.exp(logit_result.params),
    'CI_lower': np.exp(logit_result.conf_int()[0]),
    'CI_upper': np.exp(logit_result.conf_int()[1]),
    'p_value': logit_result.pvalues
})
print("\nOdds ratios (95% CI):")
print(odds_ratios.round(3))

# Multicollinearity diagnostic — Variance Inflation Factor
print("\nVariance Inflation Factor (VIF) — values > 5-10 suggest collinearity:")
vif_data = pd.DataFrame()
vif_data['feature'] = feature_names
vif_data['VIF'] = [variance_inflation_factor(X_train.values.astype(float), i)
                    for i in range(X_train.shape[1])]
print(vif_data.sort_values('VIF', ascending=False).round(2).to_string(index=False))


# ======================================================================
# STEP 5 — Predictive models: baseline vs. tuned
# ======================================================================
print("\n" + "=" * 70)
print("STEP 5: Baseline vs. tuned predictive models")
print("=" * 70)

lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
y_proba_lr = lr.predict_proba(X_test)[:, 1]

print("Logistic Regression (sklearn, unweighted):")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_lr):.4f} | "
      f"Recall: {recall_score(y_test, y_pred_lr):.4f} | "
      f"Precision: {precision_score(y_test, y_pred_lr):.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

rf_smote = RandomForestClassifier(n_estimators=200, max_depth=None,
                                    random_state=RANDOM_STATE, n_jobs=-1)
rf_smote.fit(X_train_smote, y_train_smote)
y_pred_rf = rf_smote.predict(X_test_scaled)
y_proba_rf = rf_smote.predict_proba(X_test_scaled)[:, 1]

print("\nRandom Forest + SMOTE:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_rf):.4f} | "
      f"Recall: {recall_score(y_test, y_pred_rf):.4f} | "
      f"Precision: {precision_score(y_test, y_pred_rf):.4f}")

cv_scores = cross_val_score(rf_smote, X, y, cv=5, scoring='recall')
print(f"\n5-fold CV recall: {cv_scores.mean():.3f} (SD {cv_scores.std():.3f})")


# ======================================================================
# STEP 6 — Bootstrap confidence intervals and model comparison
# Graduate-level addition: point estimates alone are not sufficient —
# report uncertainty via bootstrap resampling, and test whether the
# AUC difference between models is statistically distinguishable from zero.
# ======================================================================
print("\n" + "=" * 70)
print("STEP 6: Bootstrap confidence intervals for AUC")
print("=" * 70)

def bootstrap_auc(y_true, y_proba, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_proba[idx]))
    scores = np.array(scores)
    return scores.mean(), np.percentile(scores, [2.5, 97.5]), scores

auc_lr = roc_auc_score(y_test, y_proba_lr)
auc_rf = roc_auc_score(y_test, y_proba_rf)

mean_lr, ci_lr, boot_lr = bootstrap_auc(y_test, y_proba_lr)
mean_rf, ci_rf, boot_rf = bootstrap_auc(y_test, y_proba_rf)

print(f"Logistic regression AUC: {auc_lr:.4f}  (95% bootstrap CI: {ci_lr[0]:.4f}-{ci_lr[1]:.4f})")
print(f"Random forest AUC:       {auc_rf:.4f}  (95% bootstrap CI: {ci_rf[0]:.4f}-{ci_rf[1]:.4f})")

# Paired bootstrap difference test: resample the same indices for both models
rng = np.random.RandomState(RANDOM_STATE)
y_test_arr = y_test.values
n = len(y_test_arr)
diffs = []
for _ in range(N_BOOTSTRAP):
    idx = rng.randint(0, n, n)
    if len(np.unique(y_test_arr[idx])) < 2:
        continue
    diffs.append(roc_auc_score(y_test_arr[idx], y_proba_rf[idx]) -
                  roc_auc_score(y_test_arr[idx], y_proba_lr[idx]))
diffs = np.array(diffs)
ci_diff = np.percentile(diffs, [2.5, 97.5])
p_value_approx = 2 * min((diffs < 0).mean(), (diffs > 0).mean())

print(f"\nAUC difference (RF - LR): {diffs.mean():.4f}  (95% CI: {ci_diff[0]:.4f} to {ci_diff[1]:.4f})")
print(f"Two-sided bootstrap p-value (approx): {p_value_approx:.4f}")
print("Interpretation: if the 95% CI excludes zero, the improvement is unlikely to be due to sampling noise alone.")


# ======================================================================
# STEP 7 — Calibration
# Graduate-level addition: a model can discriminate well (high AUC) while
# being poorly calibrated (predicted probabilities don't match observed
# frequencies) — this matters when probabilities feed a revenue calculation.
# ======================================================================
print("\n" + "=" * 70)
print("STEP 7: Calibration analysis")
print("=" * 70)

prob_true_rf, prob_pred_rf = calibration_curve(y_test, y_proba_rf, n_bins=10)
brier_rf = brier_score_loss(y_test, y_proba_rf)
brier_lr = brier_score_loss(y_test, y_proba_lr)

print(f"Brier score — Logistic Regression: {brier_lr:.4f}")
print(f"Brier score — Random Forest:       {brier_rf:.4f}")
print("(Lower is better; 0 is perfect calibration and discrimination.)")

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(prob_pred_rf, prob_true_rf, 'o-', label='Random Forest', color='#2E86AB')
ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
ax.set_xlabel('Mean predicted probability')
ax.set_ylabel('Observed churn frequency')
ax.set_title('Calibration Curve (Reliability Diagram)')
ax.legend()
plt.tight_layout()
plt.savefig('calibration_curve.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 8 — Permutation importance vs. SHAP (robustness check)
# Graduate-level addition: cross-validate feature importance using two
# independent methods with different assumptions.
# ======================================================================
print("\n" + "=" * 70)
print("STEP 8: Permutation importance")
print("=" * 70)

perm_result = permutation_importance(rf_smote, X_test_scaled, y_test,
                                       n_repeats=20, random_state=RANDOM_STATE,
                                       scoring='roc_auc', n_jobs=-1)

perm_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': perm_result.importances_mean,
    'importance_std': perm_result.importances_std
}).sort_values('importance_mean', ascending=False)

print(perm_df.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
top10 = perm_df.head(10)
ax.barh(top10['feature'], top10['importance_mean'], xerr=top10['importance_std'], color='#2E9C8F')
ax.set_xlabel('Mean decrease in ROC-AUC (permutation importance)')
ax.set_title('Permutation Feature Importance (Top 10)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('permutation_importance.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 9 — Revenue at risk
# ======================================================================
print("\n" + "=" * 70)
print("STEP 9: Revenue at risk")
print("=" * 70)

test_indices = X_test.index
test_df = pd.DataFrame({
    'y_true': y_test.values,
    'y_proba': y_proba_rf,
    'MonthlyCharges': df_clean.loc[test_indices, 'MonthlyCharges'].values
})

high_risk = test_df[test_df['y_proba'] >= 0.5]
monthly_at_risk = high_risk['MonthlyCharges'].sum()
annual_at_risk = monthly_at_risk * 12

print(f"High-risk customers: {len(high_risk):,}")
print(f"Monthly revenue at risk: ${monthly_at_risk:,.2f}")
print(f"Annualized revenue at risk: ${annual_at_risk:,.2f}")

fig, ax = plt.subplots(figsize=(9, 6))
risk_bins = pd.cut(test_df['y_proba'], bins=[0, 0.3, 0.5, 0.7, 1.0],
                    labels=['Low', 'Medium', 'High', 'Very High'])
test_df.groupby(risk_bins, observed=True)['MonthlyCharges'].sum().plot(
    kind='bar', ax=ax, color=['#2E9C8F', '#F2C14E', '#E8734A', '#C13F3F'])
ax.set_title('Monthly Revenue by Churn Risk Tier')
ax.set_ylabel('Monthly revenue ($)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('revenue_at_risk.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 10 — Precision@K
# ======================================================================
print("\n" + "=" * 70)
print("STEP 10: Precision@K")
print("=" * 70)

test_df_sorted = test_df.sort_values('y_proba', ascending=False)
K_values = [50, 100, 200, 300, 500]
precision_at_k = [test_df_sorted.head(K)['y_true'].sum() / K for K in K_values]

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(K_values, precision_at_k, 'o-', linewidth=3, markersize=10, color='#2E86AB', label='Model')
ax.axhline(y=y_test.mean(), color='red', linestyle='--', label='Random selection')
ax.set_xlabel('Number of customers contacted (K)')
ax.set_ylabel('Precision@K')
ax.set_title('Precision@K: Retention Outreach Under a Time Budget')
ax.legend()
plt.tight_layout()
plt.savefig('precision_at_k.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 11 — CLV segmentation
# ======================================================================
print("\n" + "=" * 70)
print("STEP 11: Value x risk segmentation")
print("=" * 70)

test_df['CLV'] = (df_clean.loc[test_indices, 'tenure'].values *
                   df_clean.loc[test_indices, 'MonthlyCharges'].values)
clv_median = test_df['CLV'].median()

def segment(row):
    hv, hr = row['CLV'] >= clv_median, row['y_proba'] >= 0.5
    if hv and hr:
        return 'High value / High risk (priority)'
    if hv:
        return 'High value / Low risk'
    if hr:
        return 'Low value / High risk'
    return 'Low value / Low risk'

test_df['segment'] = test_df.apply(segment, axis=1)
print(test_df['segment'].value_counts())

fig, ax = plt.subplots(figsize=(9, 6))
colors = {'High value / High risk (priority)': '#C13F3F', 'High value / Low risk': '#2E9C8F',
          'Low value / High risk': '#F2C14E', 'Low value / Low risk': '#B0B0B0'}
for seg, c in colors.items():
    s = test_df[test_df['segment'] == seg]
    ax.scatter(s['CLV'], s['y_proba'], label=seg, alpha=0.6, color=c, s=25)
ax.set_xlabel('Approximate customer lifetime value ($)')
ax.set_ylabel('Predicted churn probability')
ax.set_title('Customer Segmentation: Value vs. Churn Risk')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('clv_segmentation.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 12 — ROC curve
# ======================================================================
print("\n" + "=" * 70)
print("STEP 12: ROC curve")
print("=" * 70)

fpr, tpr, _ = roc_curve(y_test, y_proba_rf)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Random Forest (AUC={auc_rf:.3f})', color='#2E86AB')
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={auc_lr:.3f})', color='#B0B0B0')
plt.plot([0, 1], [0, 1], 'k--', label='Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — Model Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 13 — SHAP
# ======================================================================
print("\n" + "=" * 70)
print("STEP 13: SHAP explainability")
print("=" * 70)

X_sample = X_test_scaled[:150]
explainer = shap.TreeExplainer(rf_smote)
shap_values = explainer.shap_values(X_sample)

if isinstance(shap_values, list):
    shap_values_plot = shap_values[1]
elif shap_values.ndim == 3:
    shap_values_plot = shap_values[:, :, 1]
else:
    shap_values_plot = shap_values

plt.figure(figsize=(12, 6))
shap.summary_plot(shap_values_plot, X_sample, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
plt.show()

proba_sample = rf_smote.predict_proba(X_sample)[:, 1]
top_idx = np.argmax(proba_sample)
base_value = explainer.expected_value
if isinstance(base_value, (list, np.ndarray)):
    base_value = base_value[1] if np.array(base_value).shape[0] > 1 else base_value[0]
base_value = float(np.array(base_value).reshape(-1)[0])

plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap.Explanation(values=shap_values_plot[top_idx], base_values=base_value,
                                       data=X_sample[top_idx], feature_names=feature_names), show=False)
plt.tight_layout()
plt.savefig('shap_waterfall.png', dpi=300, bbox_inches='tight')
plt.show()


# ======================================================================
# STEP 14 — Survival analysis: Kaplan-Meier and Cox proportional hazards
# Graduate/PhD-level addition: tenure + churn is time-to-event data.
# Treating it purely as classification discards information (customers
# who haven't churned yet are right-censored, not "negative" forever).
# ======================================================================
print("\n" + "=" * 70)
print("STEP 14: Survival analysis (Kaplan-Meier and Cox PH)")
print("=" * 70)

surv_df = df_clean.copy()
surv_df['event'] = surv_df['churn_binary']  # 1 = churned (event observed), 0 = censored

kmf = KaplanMeierFitter()

fig, ax = plt.subplots(figsize=(10, 7))
for contract_type in surv_df['Contract'].unique():
    mask = surv_df['Contract'] == contract_type
    kmf.fit(durations=surv_df.loc[mask, 'tenure'],
            event_observed=surv_df.loc[mask, 'event'],
            label=contract_type)
    kmf.plot_survival_function(ax=ax)

ax.set_title('Kaplan-Meier Survival Curves by Contract Type')
ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Probability of retention (S(t))')
plt.tight_layout()
plt.savefig('kaplan_meier.png', dpi=300, bbox_inches='tight')
plt.show()

# Log-rank test: are the survival curves statistically different?
month_to_month = surv_df[surv_df['Contract'] == 'Month-to-month']
two_year = surv_df[surv_df['Contract'] == 'Two year']
lr_test = logrank_test(month_to_month['tenure'], two_year['tenure'],
                        event_observed_A=month_to_month['event'],
                        event_observed_B=two_year['event'])
print(f"Log-rank test (Month-to-month vs. Two year contract): "
      f"statistic={lr_test.test_statistic:.2f}, p-value={lr_test.p_value:.2e}")

# Cox proportional hazards model — hazard ratios with covariates
cox_cols = ['tenure', 'event', 'MonthlyCharges', 'SeniorCitizen'] + \
           [c + '_enc' for c in ['Contract', 'InternetService', 'PaperlessBilling', 'PaymentMethod']]
cox_df = surv_df[cox_cols].rename(columns={
    'Contract_enc': 'contract', 'InternetService_enc': 'internet_service',
    'PaperlessBilling_enc': 'paperless_billing', 'PaymentMethod_enc': 'payment_method'
})

cph = CoxPHFitter()
cph.fit(cox_df, duration_col='tenure', event_col='event')
print("\nCox Proportional Hazards model summary (hazard ratios):")
print(cph.summary[['coef', 'exp(coef)', 'p', 'exp(coef) lower 95%', 'exp(coef) upper 95%']].round(4))
print("\nInterpretation: exp(coef) > 1 means the factor increases the instantaneous churn "
      "hazard; exp(coef) < 1 means it is protective (associated with longer retention).")

fig, ax = plt.subplots(figsize=(8, 6))
cph.plot(ax=ax)
ax.set_title('Cox Model: Hazard Ratios (log scale) with 95% CI')
plt.tight_layout()
plt.savefig('cox_hazard_ratios.png', dpi=300, bbox_inches='tight')
plt.show()

# Concordance index — Cox model's discrimination ability (survival analog of AUC)
print(f"\nCox model concordance index: {cph.concordance_index_:.4f}")


# ======================================================================
# STEP 15 — Final output and model persistence
# ======================================================================
print("\n" + "=" * 70)
print("STEP 15: Final output")
print("=" * 70)

with open('final_results.txt', 'w', encoding='utf-8') as f:
    f.write("Customer Churn Analysis — Final Results (Moha Data Lab)\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Logistic Regression — AUC: {auc_lr:.4f} (95% CI {ci_lr[0]:.4f}-{ci_lr[1]:.4f})\n")
    f.write(f"Random Forest + SMOTE — AUC: {auc_rf:.4f} (95% CI {ci_rf[0]:.4f}-{ci_rf[1]:.4f})\n")
    f.write(f"AUC difference (RF-LR): {diffs.mean():.4f}, bootstrap p (approx): {p_value_approx:.4f}\n\n")
    f.write(f"Brier score — LR: {brier_lr:.4f} | RF: {brier_rf:.4f}\n\n")
    f.write(f"Monthly revenue at risk: ${monthly_at_risk:,.2f}\n")
    f.write(f"Annualized revenue at risk: ${annual_at_risk:,.2f}\n")
    f.write(f"Precision@200: {precision_at_k[2]*100:.1f}%\n\n")
    f.write(f"Log-rank test p-value (month-to-month vs two-year): {lr_test.p_value:.2e}\n")
    f.write(f"Cox model concordance index: {cph.concordance_index_:.4f}\n")

joblib.dump(rf_smote, 'churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Saved: eda_key_insights.png, revenue_at_risk.png, precision_at_k.png,")
print("       clv_segmentation.png, roc_curve.png, calibration_curve.png,")
print("       permutation_importance.png, shap_summary.png, shap_waterfall.png,")
print("       kaplan_meier.png, cox_hazard_ratios.png, final_results.txt")
print("\nAll steps completed successfully.")
