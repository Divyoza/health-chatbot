# app.py  (use this exact snippet / adapt your existing code into this)
import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)   # allow cross-origin requests so other sites can call the API

# --- load your model / data (keep your training/testing files in repo) ---
MODEL_PATH = "disease_model.pkl"

# Try to load a pre-saved model; otherwise, train from Training.csv (like your dev flow)
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    # minimal training fallback (assumes Training.csv & Testing.csv are present)
    train_df = pd.read_csv("Training.csv").loc[:, ~pd.read_csv("Training.csv").columns.str.contains("^Unnamed")]
    target_col = train_df.columns[-1]
    feature_cols = [c for c in train_df.columns if c != target_col]
    X_train = train_df[feature_cols].astype(int)
    y_train = train_df[target_col].astype(str)
    from sklearn.naive_bayes import MultinomialNB
    model = MultinomialNB()
    model.fit(X_train, y_train)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

# --- simple endpoints (same as your local app) ---
@app.route("/")
def home():
    # optional: pass symptom list for UI
    try:
        train_df = pd.read_csv("Training.csv").loc[:, ~pd.read_csv("Training.csv").columns.str.contains("^Unnamed")]
        target_col = train_df.columns[-1]
        feature_cols = [c for c in train_df.columns if c != target_col]
    except Exception:
        feature_cols = []
    return render_template("index.html", symptoms=feature_cols[:80])

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    msg = data.get("message", "")
    # very simple text -> features matching (you can keep your previous implementation)
    # Here we assume feature names are the Training.csv columns (except target).
    try:
        train_df = pd.read_csv("Training.csv").loc[:, ~pd.read_csv("Training.csv").columns.str.contains("^Unnamed")]
        target_col = train_df.columns[-1]
        feature_cols = [c for c in train_df.columns if c != target_col]
        canonical = [c.strip().lower().replace("_"," ") for c in feature_cols]
    except Exception:
        canonical = []

    text = (msg or "").lower()
    vec = np.zeros(len(canonical), dtype=int)
    matched = []
    for i,canon in enumerate(canonical):
        if canon and canon in text:
            vec[i] = 1
            matched.append(canon)

    if vec.sum()==0:
        return jsonify({"reply":"Tell me your symptoms (e.g., fever, cough).", "matched_symptoms": []})

    pred = model.predict([vec])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba([vec])[0].max().item()
        except Exception:
            proba = None

    reply = f"Based on {', '.join(matched)}, you may have {pred}. This is not a diagnosis; consult a medical professional."
    return jsonify({"reply": reply, "prediction": pred, "matched_symptoms": matched, "confidence": round(proba,4) if proba else None})

# small helper to return features
@app.route("/features", methods=["GET"])
def features_list():
    try:
        train_df = pd.read_csv("Training.csv").loc[:, ~pd.read_csv("Training.csv").columns.str.contains("^Unnamed")]
        target_col = train_df.columns[-1]
        feature_cols = [c for c in train_df.columns if c != target_col]
    except Exception:
        feature_cols = []
    return jsonify({"features": feature_cols, "target": target_col if feature_cols else "prognosis"})

# production-friendly run (gunicorn will be used in host)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
