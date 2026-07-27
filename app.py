import os

from flask import Flask, render_template_string, request
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "sales_model.pkl")

app = Flask(__name__)

try:
    bundle = joblib.load(MODEL_PATH)
except FileNotFoundError as exc:
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. Run `python sales_prediction_pipeline.py` first."
    ) from exc

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]
model_name = bundle.get("model_name", "Sales Prediction Model")

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Sales Prediction Demo</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 40px; background: #f4f7fb; color: #20232a; }
      .card { background: white; border-radius: 10px; padding: 24px; box-shadow: 0 10px 24px rgba(0,0,0,0.08); max-width: 680px; margin: auto; }
      h1 { margin-top: 0; }
      label { display: block; margin: 16px 0 6px; font-weight: 600; }
      input { width: 100%; padding: 10px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
      button { margin-top: 24px; padding: 12px 18px; font-size: 16px; background: #2563eb; color: white; border: none; border-radius: 8px; cursor: pointer; }
      button:hover { background: #1d4ed8; }
      .result { margin-top: 24px; padding: 16px; border-radius: 8px; background: #eff6ff; border: 1px solid #bfdbfe; }
      .error { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
      .note { color: #475569; margin-top: 20px; font-size: 0.95rem; }
    </style>
  </head>
  <body>
    <div class="card">
      <h1>Sales Prediction Demo</h1>
      <p>Enter advertising spend values (in thousands of dollars) and predict sales (thousands of units).</p>
      <form method="post">
        <label for="tv">TV Spend</label>
        <input type="number" step="0.1" min="0" id="tv" name="TV" value="{{ tv }}" required />

        <label for="radio">Radio Spend</label>
        <input type="number" step="0.1" min="0" id="radio" name="Radio" value="{{ radio }}" required />

        <label for="newspaper">Newspaper Spend</label>
        <input type="number" step="0.1" min="0" id="newspaper" name="Newspaper" value="{{ newspaper }}" required />

        <button type="submit">Predict Sales</button>
      </form>

      {% if prediction is not none %}
      <div class="result">
        <strong>Model:</strong> {{ model_name }}<br />
        <strong>Predicted Sales:</strong> {{ prediction }}k units
      </div>
      {% endif %}

      {% if error %}
      <div class="result error">{{ error }}</div>
      {% endif %}
    </div>
  </body>
</html>
"""


def make_prediction(tv: float, radio: float, newspaper: float) -> float:
    values = {
        "TV": tv,
        "Radio": radio,
        "Newspaper": newspaper,
        "TV_Radio_Interaction": tv * radio,
    }
    data = pd.DataFrame([values])[features]
    return round(float(model.predict(scaler.transform(data))[0]), 3)


@app.route("/", methods=["GET", "POST"])
def index():
    tv, radio, newspaper = 150.0, 30.0, 20.0
    prediction = None
    error = None

    if request.method == "POST":
        try:
            tv = float(request.form.get("TV", tv))
            radio = float(request.form.get("Radio", radio))
            newspaper = float(request.form.get("Newspaper", newspaper))
            if min(tv, radio, newspaper) < 0:
                raise ValueError
            prediction = make_prediction(tv, radio, newspaper)
        except (TypeError, ValueError):
            error = "Enter non-negative numeric values for all advertising spend fields."

    return render_template_string(
        HTML_TEMPLATE,
        tv=tv,
        radio=radio,
        newspaper=newspaper,
        prediction=prediction,
        error=error,
        model_name=model_name,
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5001)
