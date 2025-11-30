
# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
from pathlib import Path

st.set_page_config(layout="centered", page_title="T20 Win Predictor (Two-Model System)", page_icon="🏏")

MODEL_PATHS = {
    "first_model": "first_innings_model_with_crr.joblib",
    "first_features": "first_innings_features_with_crr.json",
    "second_model": "second_innings_model_with_crr_calibrated.joblib",
    "second_features": "second_innings_features_with_crr.json"
}

def load_model(path):
    return joblib.load(path) if Path(path).exists() else None

def load_json(path):
    if Path(path).exists():
        with open(path, "r") as f:
            return json.load(f)
    return None

def compute_common_features(state):
    over = int(state.get("over", 0))
    ball = int(state.get("ball_in_over", 0))
    balls_bowled = over * 6 + ball
    overs_bowled = balls_bowled / 6.0 if balls_bowled > 0 else 0.0

    cum_runs = float(state.get("cum_runs", 0))
    cum_wkts = int(state.get("cum_wkts", 0))
    crr = cum_runs / overs_bowled if overs_bowled > 0 else 0.0

    phase_powerplay = 1 if over < 6 else 0
    phase_middle = 1 if 6 <= over < 15 else 0
    phase_death = 1 if over >= 15 else 0

    return {
        "cum_runs": cum_runs,
        "cum_wkts": cum_wkts,
        "balls_bowled": balls_bowled,
        "overs_bowled": overs_bowled,
        "crr": crr,
        "phase_powerplay": phase_powerplay,
        "phase_middle": phase_middle,
        "phase_death": phase_death
    }

def prepare_first_model_input(state, feature_order):
    base = compute_common_features(state)
    base["runs_last_6"] = float(state.get("runs_last_6", 0))
    base["runs_last_12"] = float(state.get("runs_last_12", 0))
    row = [base.get(f, 0.0) for f in feature_order]
    return np.array(row).reshape(1, -1), base

def prepare_second_model_input(state, feature_order):
    base = compute_common_features(state)
    target = state.get("target", 0)
    target = float(target)

    runs_left = target - base["cum_runs"]
    balls_left = max(0, 120 - base["balls_bowled"])
    rrr = (runs_left / (balls_left / 6)) if balls_left > 0 else 0

    vals = {
        **base,
        "target": target,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "rrr": rrr
    }

    row = [vals.get(f, 0.0) for f in feature_order]
    return np.array(row).reshape(1, -1), vals

first_model = load_model(MODEL_PATHS["first_model"])
first_features = load_json(MODEL_PATHS["first_features"])
second_model = load_model(MODEL_PATHS["second_model"])
second_features = load_json(MODEL_PATHS["second_features"])

st.title("🏏 T20 Match Predictor (Two-Model System)")

st.sidebar.header("Model Status")
st.sidebar.success("First innings model loaded" if first_model else "❌ Missing first innings model")
st.sidebar.success("Second innings model loaded" if second_model else "❌ Missing second innings model")

st.markdown("### Enter Current Match State")

col1, col2 = st.columns(2)

with col1:
    innings = st.selectbox("Innings", [1, 2])
    over = st.number_input("Over (0-based)", 0, 19, 5)
    ball = st.number_input("Ball (0-based)", 0, 5, 3)
    cum_runs = st.number_input("Runs so far", 0, 400, 50)
    cum_wkts = st.number_input("Wickets fallen", 0, 10, 2)

with col2:
    target = st.number_input("Target (2nd innings)", 0, 500, 160)
    runs_last_6 = st.number_input("Runs in last 6 balls", 0, 36, 8)
    runs_last_12 = st.number_input("Runs in last 12 balls", 0, 72, 14)

state = {
    "innings": innings,
    "over": over,
    "ball_in_over": ball,
    "cum_runs": cum_runs,
    "cum_wkts": cum_wkts,
    "target": target,
    "runs_last_6": runs_last_6,
    "runs_last_12": runs_last_12
}

st.markdown("---")

# FIRST INNINGS MODEL
if first_model and first_features:
    st.subheader("📌 First Innings Predicted Total")
    X, vals = prepare_first_model_input(state, first_features)
    pred_total = float(first_model.predict(X)[0])
    st.metric("Predicted Total", f"{pred_total:.1f}")
    st.json(vals)

# SECOND INNINGS MODEL
if second_model and second_features:
    st.subheader("📌 Second Innings Win Probability")
    if innings == 1 and target == 0:
        st.info("Provide a target to simulate win probability during first innings.")
    else:
        X2, vals2 = prepare_second_model_input(state, second_features)
        prob = float(second_model.predict_proba(X2)[0][1])
        st.metric("Win Probability (Batting Team)", f"{prob*100:.2f}%")
        st.json(vals2)

st.caption("Upload this to GitHub → Deploy on Streamlit Cloud.")
