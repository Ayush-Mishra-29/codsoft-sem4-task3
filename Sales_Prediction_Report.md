# Sales Prediction Using Python — Project Report

## 1. Objective
Predict product sales from advertising spend across **TV, Radio, and
Newspaper** channels, using regression, and identify which advertising
channels drive the most sales — helping a business optimize its ad budget.

## 2. Dataset
- **Source:** `Advertising.csv` — the classic ISLR ("An Introduction to
  Statistical Learning") advertising dataset, 200 markets.
- **Columns:** `TV`, `Radio`, `Newspaper` (ad spend, thousands of $),
  `Sales` (units sold, thousands).
- **No missing values** — this is a clean, well-studied teaching dataset.

## 3. Exploratory Data Analysis

![EDA Overview](plots/eda_overview.png)

- **Sales distribution** is roughly symmetric, centered around 14 (thousand
  units).
- **TV spend has the strongest linear relationship with Sales**
  (correlation ≈ 0.78), followed by **Radio** (≈ 0.58). **Newspaper** has
  only a weak relationship (≈ 0.23).
- No significant outliers in ad-spend variables.
- The correlation heatmap confirms TV as the dominant single predictor —
  consistent with the original ISLR textbook analysis, which starts from
  simple linear regression on `TV` alone (R² ≈ 0.82 for that simple model).

## 4. Feature Engineering
Beyond the three raw spend columns, one engineered feature was added:

| Feature | Why |
|---|---|
| `TV_Radio_Interaction` (`TV × Radio`) | Captures the well-documented **"synergy effect"** in this dataset — TV and radio ads reinforce each other, so their *combined* effect on sales is larger than the sum of their individual effects. This is a standard extension taught alongside the original simple linear regression exercise. |

All features were standardized (`StandardScaler`) before modeling.

## 5. Modeling
Four models were trained on an 80/20 train/test split:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Gradient Boosting** | **0.524** | **0.399** | **0.991** |
| Random Forest | 0.544 | 0.434 | 0.991 |
| Linear Regression | 0.902 | 0.672 | 0.974 |
| Ridge Regression | 0.914 | 0.676 | 0.974 |

**Selected model: Gradient Boosting Regressor** — R² = 0.991, meaning the
model explains over 99% of the variance in sales on unseen data.

![Model Evaluation](plots/model_evaluation.png)

Even plain Linear Regression reaches **R² = 0.974** once the TV×Radio
interaction term is included — a big jump from the ~0.82 R² of the
original notebook's single-feature (`TV`-only) model. This confirms the
interaction term captures real signal, not just noise.

### Linear Regression coefficients (on standardized features)
```
TV_Radio_Interaction    3.476   <- strongest effect
TV                      1.651
Radio                   0.501
Newspaper               0.039   <- negligible
Intercept              14.100
```
Newspaper's near-zero coefficient confirms it contributes almost nothing
to predicting sales once TV, Radio, and their interaction are accounted
for — matching the weak correlation seen in the EDA.

## 6. Feature Importance

![Feature Importance](plots/feature_importance.png)

The interaction term and TV spend dominate — Newspaper spend is
essentially irrelevant to predicting sales in this dataset.

## 7. Conclusions & Business Takeaways
- **TV advertising is the single biggest driver of sales**, both alone and
  in combination with Radio.
- **TV and Radio have a synergy effect** — running both together drives
  more sales than either channel's individual contribution would suggest.
  A business could use this to justify combined-channel campaigns over
  single-channel spend.
- **Newspaper advertising shows little to no measurable impact on sales**
  in this dataset — budget spent there could likely be reallocated to
  TV/Radio with better returns.
- **Model choice:** Gradient Boosting narrowly outperforms Random Forest
  and comfortably beats linear models, but the gap is small once the
  interaction term is included — for a dataset this size and this clean,
  a well-specified linear model is already a strong, highly interpretable
  baseline.

## 8. Files in this delivery
- `sales_prediction_pipeline.py` — full, runnable pipeline (EDA → feature
  engineering → model training → evaluation → save model)
- `model/sales_model.pkl` — trained model + scaler + feature list
  (loadable with `joblib.load`)
- `model_comparison.csv` — metrics table for all models tested
- `plots/` — all charts referenced in this report
