"""
Sales Prediction Using Python — Advertising Dataset
=====================================================
End-to-end pipeline: EDA -> Feature Engineering -> Modeling -> Evaluation

Run with:  python sales_prediction_pipeline.py
Outputs:
  - plots/*.png                  (EDA + evaluation charts)
  - model/sales_model.pkl         (trained model bundle)
  - model_comparison.csv          (metrics for all models tried)
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE_DIR, "Advertising.csv"))
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# ---------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (saved as figures)
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

sns.histplot(df["Sales"], bins=20, kde=True, ax=axes[0, 0], color="#5b8def")
axes[0, 0].set_title("Sales Distribution")

for ax, col in zip(axes[0, 1:], ["TV", "Radio"]):
    sns.scatterplot(data=df, x=col, y="Sales", ax=ax, color="#5b8def", alpha=0.6)
    ax.set_title(f"Sales vs {col}")

sns.scatterplot(data=df, x="Newspaper", y="Sales", ax=axes[1, 0], color="#5b8def", alpha=0.6)
axes[1, 0].set_title("Sales vs Newspaper")

for ax, col in zip([axes[1, 1]], ["TV"]):
    sns.boxplot(data=df, y=col, ax=ax, color="#a8c5f0")
    ax.set_title(f"{col} Spend — Outlier Check")

sns.heatmap(df.corr(), annot=True, cmap="YlGnBu", fmt=".2f", ax=axes[1, 2])
axes[1, 2].set_title("Correlation Matrix")

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_overview.png", bbox_inches="tight")
plt.close()

print("\n--- Correlation with Sales ---")
print(df.corr()["Sales"].sort_values(ascending=False))

# ---------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------
# The relationship between spend and sales (especially TV x Radio) is not
# perfectly linear — an interaction term (TV * Radio) captures the fact
# that TV and radio ads tend to reinforce each other ("synergy effect"),
# which is a well-known finding for this dataset.
data = df.copy()
data["TV_Radio_Interaction"] = data["TV"] * data["Radio"]

feature_cols = ["TV", "Radio", "Newspaper", "TV_Radio_Interaction"]
X = data[feature_cols]
y = data["Sales"]

# ---------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------
# 5. MODEL TRAINING & COMPARISON
# ---------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
}

results = []
fitted = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2})
    fitted[name] = (model, preds)

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model, best_preds = fitted[best_name]
print(f"\nBest model: {best_name}")

# ---------------------------------------------------------------
# 6. LINEAR MODEL COEFFICIENTS (interpretability, like the original notebook)
# ---------------------------------------------------------------
lin_model, _ = fitted["Linear Regression"]
coef_series = pd.Series(lin_model.coef_, index=feature_cols).sort_values(key=abs, ascending=False)
print("\n--- Linear Regression coefficients (on standardized features) ---")
print(coef_series)
print(f"Intercept: {lin_model.intercept_:.4f}")

# ---------------------------------------------------------------
# 7. EVALUATION PLOTS
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].barh(results_df["Model"], results_df["R2"], color="#5b8def")
axes[0].set_xlabel("R\u00b2 Score")
axes[0].set_title("Model Comparison (Test R\u00b2)")
axes[0].set_xlim(0, 1)
for i, v in enumerate(results_df["R2"]):
    axes[0].text(v + 0.01, i, f"{v:.3f}", va="center")

axes[1].scatter(y_test, best_preds, alpha=0.6, color="#5b8def")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
axes[1].plot(lims, lims, "--", color="gray")
axes[1].set_xlabel("Actual Sales")
axes[1].set_ylabel("Predicted Sales")
axes[1].set_title(f"Actual vs Predicted ({best_name})")

residuals = y_test - best_preds
sns.histplot(residuals, bins=15, kde=True, ax=axes[2], color="#5cb85c")
axes[2].set_title("Residual Distribution")
axes[2].set_xlabel("Actual - Predicted")

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/model_evaluation.png", bbox_inches="tight")
plt.close()

# Feature importance / coefficient magnitude chart
plt.figure(figsize=(7, 4))
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values()
    sns.barplot(x=importances.values, y=importances.index, palette="viridis")
    plt.title(f"Feature Importances ({best_name})")
    plt.xlabel("Importance")
else:
    coefs = pd.Series(best_model.coef_, index=feature_cols).sort_values()
    sns.barplot(x=coefs.values, y=coefs.index, palette="viridis")
    plt.title(f"Standardized Coefficients ({best_name})")
    plt.xlabel("Coefficient")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/feature_importance.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 8. SAVE MODEL + RESULTS
# ---------------------------------------------------------------
joblib.dump(
    {
        "model": best_model,
        "scaler": scaler,
        "features": feature_cols,
        "model_name": best_name,
    },
    os.path.join(MODEL_DIR, "sales_model.pkl"),
)

results_df.to_csv(os.path.join(BASE_DIR, "model_comparison.csv"), index=False)

print("\nAll artifacts saved.")
