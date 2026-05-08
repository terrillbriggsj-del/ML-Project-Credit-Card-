import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Approval Predictor",
    page_icon="💳",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* Main card */
.main-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2.5rem;
    margin: 1rem 0;
}

/* Header */
.header-container {
    text-align: center;
    padding: 2rem 0 1rem 0;
}
.header-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}
.header-sub {
    color: rgba(255,255,255,0.5);
    font-size: 1rem;
    font-weight: 300;
}

/* Section headers */
.section-label {
    color: rgba(255,255,255,0.4);
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin: 1.5rem 0 0.5rem 0;
}

/* Result cards */
.result-approved {
    background: linear-gradient(135deg, rgba(52,211,153,0.2), rgba(16,185,129,0.1));
    border: 1px solid rgba(52,211,153,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.result-denied {
    background: linear-gradient(135deg, rgba(239,68,68,0.2), rgba(220,38,38,0.1));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.result-label {
    font-size: 1rem;
    font-weight: 500;
    color: rgba(255,255,255,0.6);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.5rem;
}
.result-decision {
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.result-approved .result-decision { color: #34d399; }
.result-denied  .result-decision { color: #f87171; }
.result-confidence {
    font-size: 1rem;
    color: rgba(255,255,255,0.5);
}

/* Factor cards */
.factor-positive {
    background: rgba(52,211,153,0.1);
    border-left: 3px solid #34d399;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 1rem;
    margin: 0.4rem 0;
    color: rgba(255,255,255,0.85);
    font-size: 0.9rem;
}
.factor-negative {
    background: rgba(239,68,68,0.1);
    border-left: 3px solid #f87171;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 1rem;
    margin: 0.4rem 0;
    color: rgba(255,255,255,0.85);
    font-size: 0.9rem;
}

/* Explanation box */
.explanation-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.5rem;
    color: rgba(255,255,255,0.75);
    font-size: 0.95rem;
    line-height: 1.7;
    margin: 1rem 0;
}

/* Divider */
.divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.08);
    margin: 1.5rem 0;
}

/* Override Streamlit widget labels */
label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: rgba(255,255,255,0.75) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
}

/* Submit button */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.9rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    cursor: pointer;
    transition: all 0.2s;
    margin-top: 1rem;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #4338ca);
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(124,58,237,0.4);
}

/* Model badge */
.model-badge {
    display: inline-block;
    background: rgba(124,58,237,0.2);
    border: 1px solid rgba(124,58,237,0.4);
    color: #a78bfa;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    letter-spacing: 0.05em;
    margin-bottom: 1rem;
}

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('credit_approval_model.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Feature mappings ──────────────────────────────────────────────────────────
# UCI dataset uses anonymised codes — map to human-readable labels
GENDER_MAP        = {"Female": "a", "Male": "b"}
MARITAL_MAP       = {"Married": "u", "Single": "y", "Other": "l"}
BANKCUSTOMER_MAP  = {"Yes": "g", "No": "p", "Other Bank": "gg"}
EDUCATION_MAP     = {
    "Bachelor's Degree": "c", "Master's / Professional": "cc",
    "High School": "d", "Associate's Degree": "e",
    "Some College": "ff", "Vocational / Trade": "i",
    "Doctoral Degree": "j", "Less than High School": "k",
    "Professional Certification": "m", "GED / Equivalent": "q",
    "Online / Self-taught": "r", "Graduate Coursework": "w",
    "No Formal Education": "x", "Other": "aa"
}
CITIZEN_MAP       = {"By Birth": "g", "By Other Means": "p", "Temporary Resident": "s"}
BINARY_YES_NO     = {"Yes": "t", "No": "f"}

# ── Explanation generator ─────────────────────────────────────────────────────
def generate_explanation(decision, confidence, top_factors, inputs):
    """Rule-based explanation using top feature importances."""

    decision_word = "approved" if decision == 1 else "denied"
    conf_pct = f"{confidence*100:.0f}%"

    # Build factor sentences
    factor_lines = []
    for fname, fval, direction in top_factors[:3]:
        if direction == "positive":
            factor_lines.append(f"**{fname}** ({fval}) worked in your favour")
        else:
            factor_lines.append(f"**{fname}** ({fval}) was a concern")

    factors_text = "; ".join(factor_lines) + "."

    # Prior default is the strongest single signal — call it out specifically
    prior_default = inputs.get('PriorDefault', 'No')
    employed      = inputs.get('Employed', 'No')
    years_emp     = inputs.get('YearsEmployed', 0)
    credit_score  = inputs.get('CreditScore', 0)

    if decision == 1:
        if prior_default == "No":
            risk_line = "Your clean credit history with no prior defaults is a strong positive signal."
        else:
            risk_line = "Despite a prior default, other factors in your profile were sufficiently strong."
        if years_emp >= 3:
            stability = f"Your {years_emp:.1f} years of employment demonstrates financial stability."
        else:
            stability = "Building a longer employment history would further strengthen future applications."
    else:
        if prior_default == "Yes":
            risk_line = "A prior default on record is the single strongest negative factor in credit decisions."
        elif not employed == "Yes":
            risk_line = "Current unemployment significantly increases perceived credit risk."
        elif credit_score < 2:
            risk_line = "A low credit score indicates limited or problematic credit history."
        else:
            risk_line = "The combination of factors in your profile did not meet the approval threshold."
        stability = "Improving your credit score and maintaining steady employment would help future applications."

    explanation = (
        f"This application was **{decision_word}** with **{conf_pct} confidence**. "
        f"The key factors were: {factors_text} "
        f"{risk_line} {stability}"
    )
    return explanation


def get_top_factors(model, input_df, decision, n=5):
    """Extract top contributing features with direction."""
    preprocessor  = model.named_steps['preprocessor']
    classifier    = model.named_steps['classifier']

    # Get transformed feature names
    ohe_names = (preprocessor.named_transformers_['ohe']
                 .named_steps['encoder']
                 .get_feature_names_out(['MaritalStatus','BankCustomer','EducationLevel','Citizen'])
                 .tolist())
    scale_names = ['Age','Debt','YearsEmployed','CreditScore','Income']
    pt_names    = ['Gender','PriorDefault','Employed','DriversLicense']
    all_names   = ohe_names + scale_names + pt_names

    importances = classifier.feature_importances_
    imp_df = pd.DataFrame({'feature': all_names, 'importance': importances})
    imp_df = imp_df.sort_values('importance', ascending=False).head(n)

    # Transform input to get actual values
    X_transformed = preprocessor.transform(input_df)
    transformed_vals = X_transformed[0]

    # Map feature index to transformed value
    feat_idx = {name: i for i, name in enumerate(all_names)}

    factors = []
    for _, row in imp_df.iterrows():
        fname = row['feature']
        idx   = feat_idx.get(fname, -1)
        val   = transformed_vals[idx] if idx >= 0 else 0

        # Determine direction based on decision and value
        if decision == 1:
            direction = "positive" if val >= 0 else "negative"
        else:
            direction = "negative" if val >= 0 else "positive"

        # Make the value human-readable
        clean_name = fname.replace('_', ' ').replace('  ', ': ')
        factors.append((clean_name, f"{val:.2f}", direction))

    return factors


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <div class="header-title">💳 Credit Approval AI</div>
    <div class="header-sub">Instant credit card approval prediction powered by machine learning</div>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️ Model file `credit_approval_model.pkl` not found. Make sure it's in the same folder as `app.py`.")
    st.stop()

st.markdown('<div class="model-badge">🌲 Random Forest · UCI Credit Dataset · AUC 0.956</div>', unsafe_allow_html=True)

# ── Form ───────────────────────────────────────────────────────────────────────
with st.form("application_form"):

    st.markdown('<div class="section-label">Personal Information</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", list(GENDER_MAP.keys()))
        age    = st.number_input("Age", min_value=18, max_value=85, value=30)
    with col2:
        marital  = st.selectbox("Marital Status", list(MARITAL_MAP.keys()))
        citizen  = st.selectbox("Citizenship Status", list(CITIZEN_MAP.keys()))

    st.markdown('<div class="section-label">Employment & Finances</div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        employed      = st.selectbox("Currently Employed?", ["Yes", "No"])
        years_emp     = st.number_input("Years Employed", min_value=0.0, max_value=40.0, value=2.0, step=0.5)
        income        = st.number_input("Annual Income ($)", min_value=0, max_value=200000, value=30000, step=1000)
    with col4:
        debt         = st.number_input("Debt-to-Income Ratio", min_value=0.0, max_value=30.0, value=2.0, step=0.5,
                                        help="Total debt divided by annual income")
        credit_score = st.number_input("Credit Score (0–67 scale)", min_value=0, max_value=67, value=5,
                                        help="Internal credit score from bureau records")
        prior_default = st.selectbox("Prior Default on Record?", ["No", "Yes"])

    st.markdown('<div class="section-label">Additional Information</div>', unsafe_allow_html=True)
    col5, col6 = st.columns(2)
    with col5:
        bank_customer = st.selectbox("Existing Bank Customer?", list(BANKCUSTOMER_MAP.keys()))
        education     = st.selectbox("Education Level", list(EDUCATION_MAP.keys()))
    with col6:
        drivers_license = st.selectbox("Has Driver's License?", ["Yes", "No"])

    submitted = st.form_submit_button("⚡ Check Approval")

# ── Prediction ─────────────────────────────────────────────────────────────────
if submitted:
    # Build input dataframe using raw codes the model was trained on
    input_data = {
        'Gender':         [GENDER_MAP[gender]],
        'Age':            [float(age)],
        'Debt':           [float(debt)],
        'MaritalStatus':  [MARITAL_MAP[marital]],
        'BankCustomer':   [BANKCUSTOMER_MAP[bank_customer]],
        'EducationLevel': [EDUCATION_MAP[education]],
        'YearsEmployed':  [float(years_emp)],
        'PriorDefault':   ["t" if prior_default == "Yes" else "f"],
        'Employed':       ["t" if employed == "Yes" else "f"],
        'CreditScore':    [int(credit_score)],
        'DriversLicense': ["t" if drivers_license == "Yes" else "f"],
        'Citizen':        [CITIZEN_MAP[citizen]],
        'Income':         [float(income)],
    }
    input_df = pd.DataFrame(input_data)

    # Label encode binary columns (same as training)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    binary_raw = ['Gender', 'PriorDefault', 'Employed', 'DriversLicense']
    for col in binary_raw:
        # Fit on known values so encoding matches training
        known = sorted(['a','b']) if col == 'Gender' else sorted(['f','t'])
        le.fit(known)
        input_df[col] = le.transform(input_df[col])

    # Predict
    prediction   = model.predict(input_df)[0]
    proba        = model.predict_proba(input_df)[0]
    confidence   = proba[prediction]

    # Get top factors
    top_factors = get_top_factors(model, input_df, prediction)

    # Generate explanation
    user_inputs = {
        'PriorDefault':  prior_default,
        'Employed':      employed,
        'YearsEmployed': years_emp,
        'CreditScore':   credit_score
    }
    explanation = generate_explanation(prediction, confidence, top_factors, user_inputs)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ── Decision result ────────────────────────────────────────────────────────
    if prediction == 1:
        st.markdown(f"""
        <div class="result-approved">
            <div class="result-label">Application Decision</div>
            <div class="result-decision">✅ Approved</div>
            <div class="result-confidence">Confidence: {confidence*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-denied">
            <div class="result-label">Application Decision</div>
            <div class="result-decision">❌ Denied</div>
            <div class="result-confidence">Confidence: {confidence*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Top factors ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Key Decision Factors</div>', unsafe_allow_html=True)
    for fname, fval, direction in top_factors:
        css_class = "factor-positive" if direction == "positive" else "factor-negative"
        icon      = "↑" if direction == "positive" else "↓"
        st.markdown(
            f'<div class="{css_class}">{icon} <strong>{fname}</strong> — score: {fval}</div>',
            unsafe_allow_html=True
        )

    # ── AI Explanation ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">AI Explanation</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="explanation-box">{explanation}</div>', unsafe_allow_html=True)

    # ── Probability breakdown ──────────────────────────────────────────────────
    st.markdown('<div class="section-label">Probability Breakdown</div>', unsafe_allow_html=True)
    prob_df = pd.DataFrame({
        'Outcome':     ['Approved', 'Denied'],
        'Probability': [f"{proba[1]*100:.1f}%", f"{proba[0]*100:.1f}%"]
    })
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Approval Probability", f"{proba[1]*100:.1f}%")
    with col_b:
        st.metric("Denial Probability", f"{proba[0]*100:.1f}%")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(
        '<div style="text-align:center;color:rgba(255,255,255,0.25);font-size:0.75rem;">'
        'Predictions based on UCI Credit Approval Dataset · Random Forest Model · AUC 0.956'
        '</div>',
        unsafe_allow_html=True
    )
