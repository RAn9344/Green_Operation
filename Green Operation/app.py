from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
from preprocess import load_and_preprocess

app = Flask(__name__)

DATA_PATH = "dataset/data.csv"

model = joblib.load("models/downtime_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

df = load_and_preprocess(DATA_PATH)

# Find target column automatically
target_col = None
for col in df.columns:
    if "downtime" in col.lower() or "failure" in col.lower() or "status" in col.lower():
        target_col = col
        break


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    total_rows = len(df)

    # Shift analysis
    shift_counts = {}
    if "Shift" in df.columns:
        shift_counts = df["Shift"].value_counts().to_dict()

    # Downtime distribution
    downtime_counts = df[target_col].value_counts().to_dict()

    return render_template("dashboard.html",
                           total_rows=total_rows,
                           shift_counts=shift_counts,
                           downtime_counts=downtime_counts)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    prediction_result = None

    if request.method == "POST":
        input_data = []
        for col in numeric_cols:
            value = float(request.form[col])
            input_data.append(value)

        input_data = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_data)

        pred = model.predict(input_scaled)[0]
        pred_label = label_encoder.inverse_transform([pred])[0]

        prediction_result = pred_label

    return render_template("predict.html",
                           columns=numeric_cols,
                           prediction_result=prediction_result)


if __name__ == "__main__":
    app.run(debug=True)
