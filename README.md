# 📈 Sales Prediction Using Python — Advertising Dataset

Predicts product sales from advertising spend across **TV, Radio, and
Newspaper** channels, using regression models trained on the classic ISLR
`Advertising.csv` dataset (200 markets).

---

## 📁 Project Structure

```
sales_prediction/
├── sales_prediction_pipeline.py    # Main script: EDA, feature engineering, modeling, evaluation
├── Advertising.csv                  # Dataset (200 rows: TV, Radio, Newspaper, Sales)
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── Sales_Prediction_Report.md       # Full write-up of approach & findings
├── model_comparison.csv             # Metrics for every model tried (generated on run)
├── model/
│   └── sales_model.pkl               # Trained model bundle (generated on run)
└── plots/
    ├── eda_overview.png               # Generated on run
    ├── model_evaluation.png           # Generated on run
    └── feature_importance.png         # Generated on run
```

---

## ✅ Requirements
- Python 3.9+
- pip

---

## 🚀 How to Run (VS Code / Terminal)

1. **Open the project folder in VS Code.**

2. **(Recommended) Create and activate a virtual environment:**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the pipeline:**

   ```bash
   python sales_prediction_pipeline.py
   ```

   This will:
   - Load `Advertising.csv` and run EDA (saved to `plots/`)
   - Engineer a `TV × Radio` interaction feature (captures the "synergy
     effect" between the two channels)
   - Train and compare 4 regression models
   - Save evaluation charts and the best model to `model/sales_model.pkl`
   - Print a full metrics comparison table to the terminal

Console output will look like:

```
=== Model Comparison ===
            Model     RMSE      MAE       R2
Gradient Boosting 0.523647 0.398570 0.991313
    Random Forest 0.544036 0.434149 0.990623
Linear Regression 0.902458 0.671804 0.974197
 Ridge Regression 0.913630 0.676175 0.973554

Best model: Gradient Boosting
```

---

## 🧠 How It Works (short version)

1. **EDA**: distribution of sales, scatter plots of each channel vs. sales,
   correlation heatmap. TV shows the strongest correlation with sales,
   Newspaper the weakest.
2. **Feature engineering**: add a `TV_Radio_Interaction` feature (TV spend
   × Radio spend) to capture the fact that TV and radio ads reinforce each
   other's effect on sales — a well-known pattern in this dataset.
3. **Train & compare** Linear Regression, Ridge Regression, Random Forest,
   and Gradient Boosting on an 80/20 train/test split.
4. **Select** the best model by test-set R² and save it with `joblib`.

See `Sales_Prediction_Report.md` for the full write-up, including EDA
insights, linear regression coefficients, and business takeaways (e.g.
Newspaper spend barely affects sales once TV/Radio are accounted for).

---

## 🔁 Using the Saved Model in Your Own Script

```python
import joblib
import pandas as pd

bundle = joblib.load("model/sales_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

# Example: $200k TV, $40k Radio, $30k Newspaper spend
row = {"TV": 200, "Radio": 40, "Newspaper": 30}
row["TV_Radio_Interaction"] = row["TV"] * row["Radio"]

X = pd.DataFrame([[row[f] for f in features]], columns=features)
X_scaled = scaler.transform(X)
predicted_sales = model.predict(X_scaled)[0]
print(round(predicted_sales, 2))  # predicted sales, in thousands of units
```

---

## ⚠️ Notes & Limitations
- This is a learning project using a small (200-row), historical teaching
  dataset — real-world sales depend on many more factors (pricing,
  seasonality, competition, distribution).
- The very high R² (~0.99) reflects how clean and well-structured this
  particular dataset is; expect noisier, lower R² values on real
  business data.
- Ad spend units are in **thousands of dollars**, and sales are in
  **thousands of units** (standard for this dataset).

---

## 🛠️ Tech Stack
- **Data handling:** pandas, numpy
- **Machine Learning:** scikit-learn (Linear/Ridge Regression, Random
  Forest, Gradient Boosting)
- **Visualization:** matplotlib, seaborn
- **Model persistence:** joblib
