# Customer churn analysis — where is revenue at risk, and why do some customers leave faster than others?

A graduate-level extension of a standard churn classification project: statistical
inference, model uncertainty quantification, and survival analysis on top of the
predictive pipeline — not just a trained classifier.

## Problem

Most churn projects answer "will this customer leave?" This project asks three
sharper, decision-relevant questions instead:
1. How much **revenue** (not just how many customers) is currently at risk?
2. If a retention team can only contact K customers today, how many real
   churners does a ranked model catch compared to random outreach?
3. **Why** do some customers churn faster than others — and is that difference
   statistically real, or noise?

## Dataset

[Telco Customer Churn (IBM sample dataset)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
— ~7,000 telecom customers with contract type, tenure, monthly/total charges,
services subscribed, and churn status.

## Method

**Predictive modeling**
- Baseline logistic regression vs. class-weighted Random Forest + SMOTE
  (churn rate ≈ 27%, a moderate imbalance).
- Evaluated with accuracy, precision, recall, ROC-AUC, and 5-fold CV.

**Statistical inference (graduate-level addition)**
- Full inferential logistic regression (`statsmodels`): coefficients, standard
  errors, p-values, 95% confidence intervals, and odds ratios for every feature.
- Variance Inflation Factor (VIF) to check for multicollinearity among predictors.

**Model uncertainty and validation**
- Bootstrap (1,000 resamples) 95% confidence intervals for AUC, plus a paired
  bootstrap test of whether the Random Forest's AUC improvement over the
  logistic baseline is distinguishable from sampling noise.
- Calibration curve and Brier score — a model can discriminate well (high AUC)
  while still being poorly calibrated, which matters directly for the revenue
  calculation below.
- Feature importance validated two independent ways: SHAP and permutation
  importance.

**Survival analysis (graduate-level addition)**
`tenure` is time-to-event data, not an ordinary feature: customers who haven't
churned yet are right-censored, not permanently retained. Treating this purely
as classification discards that structure.
- Kaplan-Meier survival curves by contract type, with a log-rank test for
  statistical significance between curves.
- Cox Proportional Hazards model — hazard ratios (with 95% CI) for tenure,
  monthly charges, contract type, internet service, billing method, and
  concordance index as the survival-analysis analog of AUC.

**Business translation**
- Revenue at risk: dollar value (monthly and annualized) of customers the
  model flags as high-risk, not just a customer count.
- Precision@K: simulates a retention team with limited contact capacity.
- Value × risk segmentation: flags high-value, high-risk customers as the
  priority retention list.

## Results

See `final_results.txt` for exact numbers after running, including:
AUC with bootstrap CIs for both models, the AUC-difference significance test,
Brier scores, revenue at risk, Precision@200, the log-rank test p-value, and
the Cox model's concordance index.

## Limitations

Synthetic/sample dataset built by IBM for demonstration purposes — it does not
capture real-world churn drivers such as price changes, competitor offers, or
service outages. The Cox model assumes proportional hazards; this was not
formally tested here (e.g., via Schoenfeld residuals) and would need checking
before drawing strong causal conclusions. Findings illustrate the method; a
real deployment requires validation against a specific business's own data.

## What it means

Two audiences, one project:
- **Business**: which customers to call first, and how much revenue that
  protects — directly actionable for a retention team.
- **Methodological**: proper handling of censored time-to-event data, explicit
  uncertainty quantification, and independent validation of feature importance
  — the standard a peer-reviewed analysis would be held to, not just a
  Kaggle-notebook pipeline.

## Project structure

```
churn-analysis-project/
├── README.md
├── requirements.txt
├── .gitignore
├── churn_analysis_advanced.py
└── outputs/
    ├── eda_key_insights.png
    ├── revenue_at_risk.png
    ├── precision_at_k.png
    ├── clv_segmentation.png
    ├── roc_curve.png
    ├── calibration_curve.png
    ├── permutation_importance.png
    ├── shap_summary.png
    ├── shap_waterfall.png
    ├── kaplan_meier.png
    ├── cox_hazard_ratios.png
    └── final_results.txt
```

## Running it

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python churn_analysis_advanced.py
```

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle link above and
place it in the project root before running.

## Author

Built by [Mohadeseh Mokhtari] — [Moha Data Lab](https://linkedin.com/company/moha-data-lab).
AI & data solutions for healthcare and businesses.
