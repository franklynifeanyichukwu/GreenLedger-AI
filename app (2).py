"""
GreenLedger AI | Loan Intelligence Platform
Developed by Franklin

A Streamlit interface for a Logistic Regression loan repayment model.
The included model was trained on a synthetic demonstration dataset.
This application is a decision-support prototype, not an automated lending decision system.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="GreenLedger AI | Loan Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "logistic_regression_pipeline.joblib"

FEATURES = [
    "monthly_income_k",
    "loan_amount_k",
    "years_employed",
    "previous_defaults",
]

FEATURE_LABELS = {
    "monthly_income_k": "Monthly income",
    "loan_amount_k": "Requested loan",
    "years_employed": "Employment tenure",
    "previous_defaults": "Previous defaults",
}

# ---------------------------------------------------------------------
# THEME / RESPONSIVE DESIGN
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --forest: #103b2d;
      --forest-2: #174d3a;
      --mint: #c8f169;
      --mint-soft: #eaf6d8;
      --ink: #14251e;
      --muted: #6c7c73;
      --surface: #ffffff;
      --canvas: #f3f7f3;
      --line: #e1eae3;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(243,247,243,0.92); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #103b2d 0%, #0b2d23 100%);
      border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * { color: #f4fff6 !important; }
    [data-testid="stSidebar"] .stCaption { color: #b9d4c4 !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #e7f3eb; }
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1440px; }

    .hero {
      background: linear-gradient(115deg, #103b2d 0%, #174d3a 58%, #246348 100%);
      border-radius: 26px;
      padding: 30px 34px;
      color: white;
      position: relative;
      overflow: hidden;
      box-shadow: 0 16px 38px rgba(16,59,45,.16);
      margin-bottom: 22px;
    }
    .hero:after {
      content: ""; position:absolute; width:300px; height:300px; border-radius:50%;
      right:-80px; top:-150px; background:rgba(200,241,105,.12);
      border:1px solid rgba(200,241,105,.22);
    }
    .eyebrow { color:#c8f169; text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:800; }
    .hero h1 { color:white; font-family:Manrope,sans-serif; font-size:clamp(2rem,4vw,3.15rem); line-height:1.08; margin:.45rem 0 .7rem; font-weight:800; }
    .hero p { color:#dcece1; font-size:1rem; max-width:760px; margin:0; }
    .hero-pill {
      display:inline-block; margin-top:18px; padding:7px 12px; border-radius:30px;
      color:#eaffc6; background:rgba(200,241,105,.12); border:1px solid rgba(200,241,105,.28);
      font-size:.78rem; font-weight:700;
    }
    .section-kicker { color:#47745d; text-transform:uppercase; letter-spacing:1.6px; font-size:.72rem; font-weight:800; margin-bottom:5px; }
    .section-title { color:#153b2b; font-family:Manrope,sans-serif; font-weight:800; font-size:1.45rem; margin:0 0 12px; }
    .info-card {
      background:white; border:1px solid var(--line); border-radius:18px; padding:18px 20px;
      box-shadow:0 5px 18px rgba(21,58,42,.045); height:100%;
    }
    .info-card h3 { color:#173e2e; font-size:1rem; margin:0 0 7px; }
    .info-card p { color:#6c7c73; font-size:.88rem; margin:0; }
    .metric-card {
      background:white; border:1px solid var(--line); border-radius:18px; padding:18px 20px;
      box-shadow:0 5px 18px rgba(21,58,42,.045);
    }
    .metric-label { color:#718078; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
    .metric-value { color:#153b2b; font-family:Manrope,sans-serif; font-size:1.8rem; font-weight:800; margin-top:4px; }
    .metric-sub { color:#839087; font-size:.76rem; margin-top:3px; }
    .result-panel {
      border-radius:22px; padding:23px; background:linear-gradient(145deg,#103b2d,#1c6044);
      color:white; box-shadow:0 14px 30px rgba(16,59,45,.16);
    }
    .result-panel h2 { color:white; font-size:1.45rem; margin:0 0 5px; }
    .result-panel p { color:#d6e9dc; margin:0; }
    .result-number { color:#c8f169; font-family:Manrope,sans-serif; font-size:2.7rem; font-weight:800; line-height:1.2; }
    .small-note { color:#7b8a81; font-size:.76rem; }
    div.stButton > button, div.stFormSubmitButton > button {
      background:#174d3a; color:white; border:0; border-radius:12px; font-weight:800;
      padding:.68rem 1.2rem; min-height:46px; transition:all .2s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
      background:#246348; color:white; transform:translateY(-1px); box-shadow:0 7px 18px rgba(16,59,45,.16);
    }
    .stTabs [data-baseweb="tab-list"] { gap:8px; }
    .stTabs [data-baseweb="tab"] { background:#e8efe9; border-radius:10px 10px 0 0; padding:10px 16px; }
    .stTabs [aria-selected="true"] { background:white !important; color:#174d3a !important; font-weight:800; }
    [data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:16px; padding:14px; }
    div[data-testid="stAlert"] { border-radius:14px; }
    footer { visibility:hidden; }
    @media (max-width: 700px) {
      .block-container { padding: .8rem .8rem 2rem; }
      .hero { padding:23px 20px; border-radius:19px; }
      .hero h1 { font-size:2rem; }
      .metric-value { font-size:1.45rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load and validate the trained pipeline from the repository root."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file was not found at: {MODEL_PATH}. "
            "Upload logistic_regression_pipeline.joblib beside app.py."
        )

    loaded_model = joblib.load(MODEL_PATH)

    if not hasattr(loaded_model, "predict_proba"):
        raise TypeError("The saved model does not provide predict_proba().")

    if not hasattr(loaded_model, "named_steps"):
        raise TypeError("The saved model is not the expected Scikit-learn Pipeline.")

    required_steps = {"standardscaler", "logisticregression"}
    if not required_steps.issubset(set(loaded_model.named_steps)):
        raise ValueError(
            "The pipeline must contain StandardScaler and LogisticRegression."
        )

    saved_features = list(getattr(loaded_model, "feature_names_in_", []))
    if saved_features != FEATURES:
        raise ValueError(
            "Model input features do not match the app. "
            f"Expected {FEATURES}; found {saved_features}."
        )

    if 1 not in list(loaded_model.classes_):
        raise ValueError("The trained model does not contain repayment class 1.")

    return loaded_model


try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = f"{type(exc).__name__}: {exc}"

# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:8px 2px 22px;">
          <div style="font-size:2rem;">🌿</div>
          <div style="font-family:Manrope,sans-serif;font-size:1.25rem;font-weight:800;color:#fff;">GreenLedger <span style="color:#c8f169;">AI</span></div>
          <div style="font-size:.72rem;letter-spacing:1.4px;color:#b9d4c4;text-transform:uppercase;">Loan Intelligence Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigation",
        ["Overview", "Applicant assessment", "Model insights", "About the platform"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    if model is not None:
        st.success("Pipeline loaded")
        st.caption("StandardScaler + Logistic Regression")
    else:
        st.error("Model could not be loaded")
        st.caption("Expected: logistic_regression_pipeline.joblib beside app.py.")
    st.markdown("---")
    st.caption("DEVELOPED BY")
    st.markdown("**Franklin**")
    st.caption("GreenLedger AI · Decision intelligence")

# ---------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Intelligent lending · Risk insights · Decision support</div>
      <h1>See the signal.<br>Make smarter lending decisions.</h1>
      <p>Evaluate applicant repayment likelihood with a streamlined machine-learning workflow.
      Explore applicant profiles, review probability signals and generate clear assessment briefs.</p>
      <span class="hero-pill">● &nbsp; LOGISTIC REGRESSION ENGINE &nbsp; · &nbsp; INTERACTIVE ANALYTICS</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error("GreenLedger AI could not load its saved model.")
    st.write("Expected model file:")
    st.code(str(MODEL_PATH))
    st.write("Files currently available beside app.py:")
    try:
        st.code("\n".join(sorted(item.name for item in APP_DIR.iterdir())))
    except OSError:
        st.write("The application directory could not be listed.")
    st.write("Technical details:")
    st.code(model_error or "Unknown model-loading error")
    st.info(
        "Upload `logistic_regression_pipeline.joblib` into the main "
        "greenledger-ai repository, at the same level as `app.py`."
    )
    st.stop()

# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def applicant_frame(income, loan, tenure, defaults):
    return pd.DataFrame([{
        "monthly_income_k": income,
        "loan_amount_k": loan,
        "years_employed": tenure,
        "previous_defaults": defaults,
    }], columns=FEATURES)

def make_assessment_brief(probability, prediction, income, loan, tenure, defaults, threshold):
    ratio = loan / income if income else float("inf")
    if probability >= threshold:
        outcome = "higher predicted repayment likelihood"
        action = "The applicant meets the selected probability threshold. Consider progressing the application to the organisation's normal affordability, identity and policy checks."
    else:
        outcome = "lower predicted repayment likelihood"
        action = "The applicant is below the selected probability threshold. Consider a manual review and additional affordability evidence rather than relying on this model alone."

    signals = []
    if defaults >= 2:
        signals.append(f"{defaults} previous defaults are a notable adverse signal in this profile")
    elif defaults == 0:
        signals.append("no previous defaults were reported in this profile")
    if tenure >= 5:
        signals.append(f"{tenure:.1f} years of employment indicates a longer employment history")
    elif tenure < 2:
        signals.append("the reported employment history is relatively short")
    if ratio >= 2.5:
        signals.append("the requested loan is high relative to the monthly income entered")
    elif ratio <= 1.0:
        signals.append("the requested loan is at or below one month's stated income")

    signal_text = "; ".join(signals) if signals else "the entered profile does not contain an extreme value among the simple indicators shown"
    return (
        f"The model estimates a {probability:.1%} probability of repayment, which represents "
        f"{outcome} against the selected {threshold:.0%} threshold. "
        f"Profile review: {signal_text}. {action}"
    )

def gauge_chart(probability, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 38, "color": "#153b2b"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9aac9f"},
            "bar": {"color": "#174d3a", "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#fbe5e2"},
                {"range": [40, 70], "color": "#fff2d8"},
                {"range": [70, 100], "color": "#e5f3d7"},
            ],
            "threshold": {
                "line": {"color": "#d28b24", "width": 4},
                "thickness": 0.8,
                "value": threshold * 100,
            },
        },
        title={"text": "Estimated repayment probability", "font": {"size": 14, "color": "#66766d"}},
    ))
    fig.update_layout(height=260, margin=dict(l=18, r=18, t=55, b=8), paper_bgcolor="rgba(0,0,0,0)")
    return fig

# ---------------------------------------------------------------------
# PAGE: OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    st.markdown('<div class="section-kicker">Workspace overview</div><div class="section-title">Your lending intelligence workspace</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">AI engine</div><div class="metric-value">Logistic<br>Regression</div><div class="metric-sub">Binary classification model</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">Preprocessing</div><div class="metric-value">StandardScaler</div><div class="metric-sub">Built into the saved pipeline</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Input signals</div><div class="metric-value">04</div><div class="metric-sub">Income · Loan · Tenure · Defaults</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="info-card"><h3>✦ Applicant assessment</h3><p>Enter an applicant profile and receive a repayment probability, a threshold-based classification and an automated assessment brief. The model processes raw inputs through its saved preprocessing pipeline.</p></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="info-card"><h3>⌁ Model intelligence</h3><p>Review the model inputs, coefficient direction and the role of the probability threshold. Use the insights to support human review, not replace it.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="info-card"><h3>How the workflow operates</h3><p><b>01 · Capture</b> — applicant financial and employment details.<br><br><b>02 · Transform</b> — StandardScaler prepares the features.<br><br><b>03 · Predict</b> — Logistic Regression estimates repayment probability.<br><br><b>04 · Review</b> — the platform generates an interpretable assessment brief.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.info("Prototype notice: the model supplied with this deployment was trained on a synthetic demonstration dataset. Validate it on representative, authorised business data before any real lending use.")

# ---------------------------------------------------------------------
# PAGE: APPLICANT ASSESSMENT
# ---------------------------------------------------------------------
elif page == "Applicant assessment":
    st.markdown('<div class="section-kicker">Risk evaluation workspace</div><div class="section-title">Applicant assessment</div>', unsafe_allow_html=True)
    st.write("Enter the applicant's details below. All monetary values are in **₦ thousands**.")
    with st.form("applicant_form"):
        a, b = st.columns(2)
        with a:
            income = st.number_input("Monthly income (₦ thousands)", min_value=30.0, max_value=10000.0, value=120.0, step=5.0, help="For example, enter 120 for ₦120,000.")
            loan = st.number_input("Requested loan (₦ thousands)", min_value=1.0, max_value=100000.0, value=250.0, step=5.0, help="For example, enter 250 for ₦250,000.")
        with b:
            tenure = st.number_input("Years employed", min_value=0.0, max_value=60.0, value=3.0, step=0.5)
            defaults = st.number_input("Previous loan defaults", min_value=0, max_value=30, value=1, step=1)
        threshold = st.slider("Repayment probability threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05,
                              help="The predicted class is 1 when repayment probability is greater than or equal to this threshold.")
        submitted = st.form_submit_button("✦  Generate applicant assessment", use_container_width=True)

    if submitted:
        applicant = applicant_frame(income, loan, tenure, defaults)
        repayment_class_index = list(model.classes_).index(1)
        probability = float(
            model.predict_proba(applicant)[0, repayment_class_index]
        )
        prediction = int(probability >= threshold)
        st.session_state["last_assessment"] = {
            "income": income, "loan": loan, "tenure": tenure, "defaults": defaults,
            "threshold": threshold, "probability": probability, "prediction": prediction
        }

    if "last_assessment" in st.session_state:
        result = st.session_state["last_assessment"]
        probability = result["probability"]
        prediction = result["prediction"]
        st.write("")
        st.markdown('<div class="section-kicker">Assessment output</div><div class="section-title">Model-generated decision brief</div>', unsafe_allow_html=True)
        gauge_col, detail_col = st.columns([1, 1.15])
        with gauge_col:
            st.plotly_chart(gauge_chart(probability, result["threshold"]), use_container_width=True, config={"displayModeBar": False})
        with detail_col:
            if prediction == 1:
                st.markdown(
                    f'<div class="result-panel"><div class="eyebrow">MODEL CLASSIFICATION</div><h2>Higher predicted likelihood</h2><div class="result-number">{probability:.1%}</div><p>Probability of repayment</p><br><p>At or above the selected {result["threshold"]:.0%} threshold.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-panel"><div class="eyebrow">MODEL CLASSIFICATION</div><h2>Below selected threshold</h2><div class="result-number">{probability:.1%}</div><p>Probability of repayment</p><br><p>Below the selected {result["threshold"]:.0%} threshold.</p></div>',
                    unsafe_allow_html=True,
                )
        brief = make_assessment_brief(
            probability, prediction, result["income"], result["loan"],
            result["tenure"], result["defaults"], result["threshold"]
        )
        st.markdown("#### ✨ Automated assessment brief")
        st.write(brief)
        st.caption("This is a deterministic, model-informed narrative generated by the app from the prediction and entered profile. It is not a response from a hosted generative-AI service.")
        profile = pd.DataFrame({
            "Applicant indicator": ["Monthly income", "Requested loan", "Employment tenure", "Previous defaults"],
            "Entered value": [
                f"₦{result['income'] * 1000:,.0f}",
                f"₦{result['loan'] * 1000:,.0f}",
                f"{result['tenure']:g} years",
                str(result["defaults"]),
            ]
        })
        with st.expander("View applicant profile"):
            st.dataframe(profile, use_container_width=True, hide_index=True)
        st.warning("A model prediction is not a credit approval or rejection. Apply affordability checks, fair-lending controls, verification and human review.")

# ---------------------------------------------------------------------
# PAGE: MODEL INSIGHTS
# ---------------------------------------------------------------------
elif page == "Model insights":
    st.markdown('<div class="section-kicker">Explainability & transparency</div><div class="section-title">Understand the model</div>', unsafe_allow_html=True)
    st.write("The saved pipeline applies feature scaling and then Logistic Regression. Coefficients show the direction of association learned by the model; they do not establish causation.")
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    coef = classifier.coef_[0]
    coef_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in FEATURES],
        "Standardised coefficient": coef,
        "Direction": ["Positive association" if x >= 0 else "Negative association" for x in coef],
    }).sort_values("Standardised coefficient")
    fig = px.bar(
        coef_df, x="Standardised coefficient", y="Feature", color="Direction",
        color_discrete_map={"Positive association": "#77a84a", "Negative association": "#d28b62"},
        orientation="h", template="plotly_white",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=20), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("#### Pipeline components")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown('<div class="info-card"><h3>01 · StandardScaler</h3><p>Uses the training-set mean and standard deviation to standardise each feature before classification. This is already included in the saved pipeline.</p></div>', unsafe_allow_html=True)
    with p2:
        st.markdown('<div class="info-card"><h3>02 · Logistic Regression</h3><p>Estimates the probability of the positive class (repaid = 1). The selected threshold converts that probability into a class label.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("#### Feature scaling parameters")
    scale_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in FEATURES],
        "Training mean": scaler.mean_,
        "Training standard deviation": scaler.scale_,
    })
    st.dataframe(scale_df.round(3), use_container_width=True, hide_index=True)
    st.caption("Coefficient signs describe the model's learned direction after standardisation. They should be interpreted in the context of the training data and validation results.")

# ---------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------
else:
    st.markdown('<div class="section-kicker">Platform information</div><div class="section-title">Built for clearer lending workflows</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="info-card">
          <h3>GreenLedger AI — Loan Intelligence Platform</h3>
          <p>A machine-learning decision-support prototype designed to estimate loan repayment likelihood from applicant income, requested loan amount, employment tenure and previous defaults.</p>
          <br>
          <p><b>Developer:</b> Franklin</p>
          <p><b>Model:</b> Logistic Regression</p>
          <p><b>Preprocessing:</b> StandardScaler</p>
          <p><b>Application:</b> Streamlit</p>
          <p><b>Output:</b> Repayment probability, threshold-based class and automated assessment brief</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("#### Responsible-use statement")
    st.info(
        "The supplied model was trained using synthetic, randomly generated data for demonstration. "
        "It has not been validated for a real financial institution and must not be used as the sole basis "
        "for approving, declining, pricing or limiting credit. Before production use, retrain and validate "
        "with lawful, representative data; assess bias and calibration; document governance; and include "
        "human oversight and applicable regulatory controls."
    )

st.markdown(
    """
    <div style="border-top:1px solid #dfe8e1;margin-top:35px;padding-top:16px;text-align:center;color:#809087;font-size:.76rem;">
      GREENLEDGER AI &nbsp; · &nbsp; LOAN INTELLIGENCE PLATFORM &nbsp; · &nbsp; DEVELOPED BY FRANKLIN
    </div>
    """,
    unsafe_allow_html=True,
)
