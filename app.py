"""
Bank Transaction High-Value Predictor — Flask App
Run: python app.py  |  Visit: http://127.0.0.1:5000
"""

import os, joblib, numpy as np
from flask import Flask, render_template, request

# ── Load artefacts ────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
model      = joblib.load(f"{MODEL_DIR}/best_model.pkl")
scaler     = joblib.load(f"{MODEL_DIR}/scaler.pkl")
le_gender  = joblib.load(f"{MODEL_DIR}/le_gender.pkl")
le_loc     = joblib.load(f"{MODEL_DIR}/le_loc.pkl")
top_locs   = joblib.load(f"{MODEL_DIR}/top_locs.pkl")
features   = joblib.load(f"{MODEL_DIR}/feature_names.pkl")
metadata   = joblib.load(f"{MODEL_DIR}/metadata.pkl")

THRESHOLD  = metadata["threshold"]
MODEL_NAME = metadata["best_name"]
MODEL_AUC  = metadata["auc"]

app = Flask(__name__)

# ── City list for the dropdown ────────────────────────────────
ALL_CITIES = sorted(top_locs) + ["OTHER"]

def build_features(form):
    import pandas as pd
    age          = int(form["age"])
    balance      = float(form["balance"])
    txn_hour     = int(form["txn_hour"])
    txn_month    = int(form["txn_month"])
    txn_amount   = float(form["txn_amount"])
    gender_raw   = form["gender"]
    location_raw = form["location"]

    # Encode
    gender_enc   = int(gender_raw == "M")
    loc_clean    = location_raw if location_raw in top_locs else "OTHER"
    location_enc = le_loc.transform([loc_clean])[0]

    balance_to_txn = balance / (txn_amount + 1)
    log_balance    = np.log1p(balance)
    is_weekend     = 0
    is_morning     = int(txn_hour < 12)

    row = pd.DataFrame([[age, balance, txn_hour, txn_month,
                         balance_to_txn, log_balance,
                         gender_enc, location_enc,
                         is_weekend, is_morning]], columns=features)
    return row, txn_amount

def make_insight(prob, txn_amount, balance):
    if prob >= 0.80:
        return ("🔴 Very high probability of a high-value transaction. "
                "This customer is spending well above the typical 90th-percentile threshold "
                f"(₹{THRESHOLD:,.0f}). Consider premium service outreach.")
    elif prob >= 0.50:
        return ("🟡 Moderate chance this is a high-value transaction. "
                "The transaction amount relative to account balance is notable — "
                "flag for potential upsell or loyalty reward.")
    else:
        ratio = txn_amount / (balance + 1)
        return (f"🟢 This appears to be a routine transaction (probability {prob:.1%}). "
                f"The spend-to-balance ratio is {ratio:.2%}, well within normal range.")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error  = None
    form_data = {}

    if request.method == "POST":
        try:
            form_data = request.form.to_dict()
            X, txn_amount = build_features(request.form)

            # RF doesn't need scaling; LR does — model_name tells us which
            if MODEL_NAME == "LogisticRegression":
                X_input = scaler.transform(X)
            else:
                X_input = X

            prob       = model.predict_proba(X_input)[0][1]
            prediction = int(prob >= 0.5)
            label      = "High-Value Transaction 💰" if prediction else "Normal Transaction ✅"
            insight    = make_insight(prob, txn_amount, float(request.form["balance"]))

            result = {
                "label":      label,
                "prob":       f"{prob:.1%}",
                "prob_raw":   round(prob * 100, 1),
                "is_high":    prediction,
                "threshold":  f"₹{THRESHOLD:,.2f}",
                "model_name": MODEL_NAME,
                "model_auc":  f"{MODEL_AUC:.4f}",
                "insight":    insight,
            }
        except Exception as exc:
            error = f"⚠️ Prediction error: {exc}"

    return render_template("index.html",
                           result=result,
                           error=error,
                           form_data=form_data,
                           cities=ALL_CITIES)

if __name__ == "__main__":
    app.run(debug=True)
