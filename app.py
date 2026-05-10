
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Insurance Claim Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Styling
# -----------------------------
st.markdown(
    """
    <style>
        :root {
            --bg: #0b1020;
            --bg2: #111a33;
            --card: rgba(255,255,255,0.08);
            --card-border: rgba(255,255,255,0.12);
            --text: #eef2ff;
            --muted: #b9c2e4;
            --accent: #7c3aed;
            --accent2: #22c55e;
            --warn: #f59e0b;
            --shadow: 0 18px 50px rgba(0,0,0,0.28);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(124, 58, 237, 0.35), transparent 28%),
                radial-gradient(circle at top right, rgba(34, 197, 94, 0.20), transparent 24%),
                linear-gradient(180deg, var(--bg), var(--bg2));
            color: var(--text);
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }

        .hero {
            border: 1px solid var(--card-border);
            background: linear-gradient(135deg, rgba(124,58,237,0.22), rgba(17,24,39,0.62));
            backdrop-filter: blur(16px);
            border-radius: 28px;
            padding: 28px 28px 24px 28px;
            box-shadow: var(--shadow);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.5rem;
            line-height: 1.05;
            color: white;
            letter-spacing: -0.02em;
        }

        .hero p {
            margin-top: 10px;
            margin-bottom: 0;
            color: var(--muted);
            font-size: 1.02rem;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 16px;
        }

        .pill {
            padding: 8px 12px;
            border-radius: 999px;
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.12);
            color: white;
            font-size: 0.88rem;
        }

        .glass-card {
            border: 1px solid var(--card-border);
            background: var(--card);
            backdrop-filter: blur(14px);
            border-radius: 22px;
            padding: 20px;
            box-shadow: var(--shadow);
        }

        .section-title {
            font-size: 1.05rem;
            color: white;
            margin-bottom: 10px;
            letter-spacing: 0.02em;
        }

        .muted {
            color: var(--muted);
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
        }

        .metric-card {
            border: 1px solid rgba(255,255,255,0.11);
            background: rgba(255,255,255,0.06);
            border-radius: 18px;
            padding: 16px;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.86rem;
            margin-bottom: 6px;
        }

        .metric-value {
            color: white;
            font-size: 1.45rem;
            font-weight: 700;
        }

        .metric-sub {
            color: #dbe4ff;
            font-size: 0.86rem;
            margin-top: 6px;
        }

        .result-box {
            border-radius: 22px;
            padding: 22px;
            border: 1px solid rgba(255,255,255,0.14);
            background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(124,58,237,0.16));
            box-shadow: var(--shadow);
        }

        .result-box h2 {
            margin: 0 0 8px 0;
            color: white;
            font-size: 1.5rem;
        }

        .result-box .big {
            font-size: 2.2rem;
            color: white;
            font-weight: 800;
            margin: 6px 0 10px;
            letter-spacing: -0.03em;
        }

        .small-note {
            color: var(--muted);
            font-size: 0.88rem;
        }

        .feature-bar {
            margin-bottom: 10px;
        }

        .feature-name {
            display: flex;
            justify-content: space-between;
            color: white;
            font-size: 0.92rem;
            margin-bottom: 6px;
        }

        .bar-track {
            height: 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.10);
            overflow: hidden;
        }

        .bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #7c3aed, #22c55e);
        }

        .footer-note {
            text-align: center;
            color: var(--muted);
            margin-top: 24px;
            font-size: 0.88rem;
        }

        .stButton>button {
            background: linear-gradient(90deg, #7c3aed, #4f46e5);
            color: white;
            border: 0;
            border-radius: 14px;
            padding: 0.75rem 1rem;
            font-weight: 700;
            box-shadow: 0 12px 26px rgba(79,70,229,0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .stButton>button:hover {
            transform: translateY(-1px);
            box-shadow: 0 16px 32px rgba(79,70,229,0.42);
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(17,24,39,0.96), rgba(11,16,32,0.98));
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        div[data-testid="stSidebar"] * {
            color: white;
        }

        .stDataFrame {
            border-radius: 16px;
        }

        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }
            .hero h1 {
                font-size: 2rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
MODEL_PATH = BASE_DIR / "model.pkl"
CSV_PATH = BASE_DIR / "insurance_data.csv"

# -----------------------------
# Data / model helpers
# -----------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Required file not found: {CSV_PATH.name}. Upload it to the same folder as app.py."
        )

    df = pd.read_csv(CSV_PATH)

    if "index" in df.columns:
        df = df.drop(columns=["index"])

    if "age" in df.columns:
        df["age"] = df["age"].fillna(df["age"].median())

    if "region" in df.columns:
        df["region"] = df["region"].fillna(df["region"].mode(dropna=True)[0])

    return df


def _safe_label_map(series: pd.Series, positive_values) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map(
        lambda x: 1 if x in positive_values else 0
    ).astype(int)


def preprocess_input_form(user_input: dict, feature_names: list[str]) -> pd.DataFrame:
    row = {
        "age": float(user_input["age"]),
        "gender": 1 if user_input["gender"].lower() == "male" else 0,
        "bmi": float(user_input["bmi"]),
        "bloodpressure": int(user_input["bloodpressure"]),
        "diabetic": 1 if user_input["diabetic"].lower() == "yes" else 0,
        "children": int(user_input["children"]),
        "smoker": 1 if user_input["smoker"].lower() == "yes" else 0,
        "region_northeast": 1 if user_input["region"] == "northeast" else 0,
        "region_northwest": 1 if user_input["region"] == "northwest" else 0,
        "region_southeast": 1 if user_input["region"] == "southeast" else 0,
        "region_southwest": 1 if user_input["region"] == "southwest" else 0,
    }

    df = pd.DataFrame([row])

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    return df[feature_names]


@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            return model, list(getattr(model, "feature_names_in_", []))
        except Exception:
            pass

    # Fallback: retrain a model from the CSV if the pickle is unavailable or incompatible.
    df = load_data().copy()

    from sklearn.ensemble import GradientBoostingRegressor

    model_df = df.copy()
    if "PatientID" in model_df.columns:
        model_df = model_df.drop(columns=["PatientID"])

    for col in ["gender", "diabetic", "smoker"]:
        if col in model_df.columns:
            model_df[col] = _safe_label_map(
                model_df[col], positive_values={"male", "yes"}
            ) if col == "gender" else _safe_label_map(model_df[col], positive_values={"yes", "1", "true"})
    model_df = pd.get_dummies(model_df, columns=["region"], prefix="region")

    X = model_df.drop(columns=["claim"])
    y = model_df["claim"]

    model = GradientBoostingRegressor(
        learning_rate=0.01,
        n_estimators=300,
        random_state=42,
    )
    model.fit(X, y)
    return model, list(X.columns)


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        imp = pd.DataFrame(
            {"Feature": feature_names, "Importance": model.feature_importances_}
        ).sort_values("Importance", ascending=False)
        return imp
    return pd.DataFrame({"Feature": feature_names, "Importance": np.zeros(len(feature_names))})


# -----------------------------
# Main app
# -----------------------------
def main():
    st.markdown(
        """
        <div class="hero">
            <h1>Insurance Claim Predictor</h1>
            <p>Modern Streamlit dashboard with a clean UI, safe preprocessing, and a ready-to-deploy prediction workflow.</p>
            <div class="pill-row">
                <div class="pill">Gradient Boosting Model</div>
                <div class="pill">Streamlit Cloud Ready</div>
                <div class="pill">HTML + CSS Styling</div>
                <div class="pill">Safe Input Encoding</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    try:
        df = load_data()
        model, feature_names = load_model()
    except Exception as e:
        st.error(f"App could not start because a required file is missing or invalid: {e}")
        st.stop()

    # Sidebar form
    with st.sidebar:
        st.markdown("## 🧾 Patient Details")
        st.caption("Enter the values below to estimate the expected insurance claim.")

        with st.form("prediction_form", clear_on_submit=False):
            age = st.slider("Age", 18, 80, 35)
            gender = st.selectbox("Gender", ["male", "female"], index=0)
            bmi = st.slider("BMI", 15.0, 45.0, 28.0, 0.1)
            bloodpressure = st.slider("Blood Pressure", 80, 200, 120)
            diabetic = st.selectbox("Diabetic", ["No", "Yes"], index=0)
            children = st.slider("Children", 0, 5, 1)
            smoker = st.selectbox("Smoker", ["No", "Yes"], index=0)
            region = st.selectbox(
                "Region",
                ["northeast", "northwest", "southeast", "southwest"],
                index=2,
            )

            submitted = st.form_submit_button("Predict Claim")

    # Layout
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Dataset Snapshot</div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Rows</div>
                    <div class="metric-value">{len(df):,}</div>
                    <div class="metric-sub">records loaded successfully</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Columns</div>
                    <div class="metric-value">{len(df.columns):,}</div>
                    <div class="metric-sub">input features available</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            target_mean = df["claim"].mean() if "claim" in df.columns else 0
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Average Claim</div>
                    <div class="metric-value">{format_currency(target_mean)}</div>
                    <div class="metric-sub">training target baseline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Top Model Features</div>
            """,
            unsafe_allow_html=True,
        )
        importance_df = get_feature_importance(model, feature_names)
        top_features = importance_df.head(6).copy()
        max_imp = float(top_features["Importance"].max()) if not top_features.empty else 1.0
        if max_imp == 0:
            max_imp = 1.0

        for _, row in top_features.iterrows():
            pct = (row["Importance"] / max_imp) * 100
            st.markdown(
                f"""
                <div class="feature-bar">
                    <div class="feature-name">
                        <span>{row["Feature"]}</span>
                        <span>{row["Importance"]:.3f}</span>
                    </div>
                    <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Model Health</div>
                <p class="muted" style="margin-top:0">This app uses the uploaded <b>model.pkl</b> file when available. If the pickle is not compatible, it safely retrains a fallback model from <b>insurance_data.csv</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        if submitted:
            user_input = {
                "age": age,
                "gender": gender,
                "bmi": bmi,
                "bloodpressure": bloodpressure,
                "diabetic": diabetic,
                "children": children,
                "smoker": smoker,
                "region": region,
            }

            input_df = preprocess_input_form(user_input, feature_names)
            prediction = float(model.predict(input_df)[0])

            premium_band = "Low" if prediction < 20000 else "Medium" if prediction < 40000 else "High"

            st.markdown(
                f"""
                <div class="result-box">
                    <h2>Predicted Insurance Claim</h2>
                    <div class="big">{format_currency(prediction)}</div>
                    <div class="small-note">Estimated claim amount based on the selected medical and demographic inputs.</div>
                    <div style="height:14px"></div>
                    <div class="pill-row">
                        <div class="pill">Risk Band: {premium_band}</div>
                        <div class="pill">Gender: {gender.title()}</div>
                        <div class="pill">Region: {region.title()}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write("")
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Encoded Input Preview</div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(input_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">How to use</div>
                    <p class="muted" style="margin-top:0">
                        Fill the patient details in the sidebar and click <b>Predict Claim</b>.
                        The model will return an estimated claim amount and show the encoded inputs used for prediction.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="footer-note">
            Built for Streamlit Cloud deployment • Fast • Clean • Responsive • Safe to run
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
