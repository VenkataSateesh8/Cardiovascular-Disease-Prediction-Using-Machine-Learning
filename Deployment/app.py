import streamlit as st
import pandas as pd
import joblib
import os


# =========================================================
# LOAD MODEL
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(
    BASE_DIR,
    "cardiovascular_disease_adaboost_pipeline.pkl"
)

model_bundle = joblib.load(model_path)

model = model_bundle["pipeline"]
label_encoder = model_bundle["label_encoder"]
features = model_bundle["features"]

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Cardiovascular Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Main title */
    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        opacity: 0.75;
        margin-bottom: 30px;
    }

    /* Section headings */
    .section-title {
        font-size: 22px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    /* Info cards */
    .info-card {
        padding: 18px;
        border-radius: 14px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(128,128,128,0.08);
        text-align: center;
        margin-bottom: 15px;
    }

    .card-value {
        font-size: 28px;
        font-weight: 700;
    }

    .card-label {
        font-size: 14px;
        opacity: 0.7;
    }

    /* Prediction box */
    .prediction-box {
        padding: 25px;
        border-radius: 18px;
        text-align: center;
        margin-top: 25px;
        margin-bottom: 20px;
    }

    .prediction-title {
        font-size: 30px;
        font-weight: 700;
    }

    .prediction-text {
        font-size: 17px;
        margin-top: 8px;
    }

    /* Disclaimer */
    .disclaimer {
        font-size: 13px;
        opacity: 0.7;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.2);
        margin-top: 25px;
    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ❤️ About")

    st.write(
        """
        This application uses a machine learning model to
        predict whether cardiovascular disease is detected
        based on selected health and lifestyle features.
        """
    )

    st.divider()

    st.markdown("### 🤖 Model")

    st.info(
        """
        **AdaBoost Classifier**

        Base Estimator: Logistic Regression

        Test Recall: **70.70%**
        """
    )

    st.divider()

    st.markdown("### 📌 Model Features")

    st.write("• Systolic Blood Pressure")
    st.write("• Cholesterol Level")
    st.write("• Smoking")
    st.write("• Alcohol Consumption")
    st.write("• Physical Activity")
    st.write("• BMI")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">❤️ Cardiovascular Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Enter patient information to generate a machine-learning prediction.'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# PATIENT HEALTH INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🩺 Patient Health Information</div>',
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


# ---------------------------------------------------------
# BLOOD PRESSURE
# ---------------------------------------------------------

with col1:

    st.markdown("#### 🩸 Blood Pressure")

    systolic_bp = st.slider(
        "Systolic Blood Pressure",
        min_value=70,
        max_value=250,
        value=120,
        step=1
    )

    diastolic_bp = st.slider(
        "Diastolic Blood Pressure",
        min_value=40,
        max_value=150,
        value=80,
        step=1
    )


# ---------------------------------------------------------
# HEIGHT / WEIGHT
# ---------------------------------------------------------

with col2:

    st.markdown("#### ⚖️ Body Measurements")

    height = st.slider(
        "Height (cm)",
        min_value=120,
        max_value=200,
        value=165,
        step=1
    )

    weight = st.slider(
        "Weight (kg)",
        min_value=30.0,
        max_value=200.0,
        value=65.0,
        step=0.5
    )


# =========================================================
# BMI
# =========================================================

BMI = weight / ((height / 100) ** 2)


if BMI < 18.5:
    bmi_category = "Underweight"
elif BMI < 25:
    bmi_category = "Normal"
elif BMI < 30:
    bmi_category = "Overweight"
else:
    bmi_category = "Obese"


st.markdown("### 📊 Body Mass Index")

bmi_col1, bmi_col2, bmi_col3 = st.columns(3)

with bmi_col1:

    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-value">{BMI:.2f}</div>
            <div class="card-label">BMI</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with bmi_col2:

    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-value">{bmi_category}</div>
            <div class="card-label">BMI Category</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with bmi_col3:

    st.markdown(
        f"""
        <div class="info-card">
            <div class="card-value">{systolic_bp}/{diastolic_bp}</div>
            <div class="card-label">Blood Pressure</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# LIFESTYLE INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🏃 Lifestyle Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


# ---------------------------------------------------------
# CHOLESTEROL
# ---------------------------------------------------------

with col1:

    cholesterol_level = st.selectbox(
        "🧪 Cholesterol Level",
        options=[
            "Normal",
            "Above_Normal",
            "Well_Above_Normal"
        ],
        format_func=lambda x: {
            "Normal": "Normal",
            "Above_Normal": "Above Normal",
            "Well_Above_Normal": "Well Above Normal"
        }[x]
    )


# ---------------------------------------------------------
# SMOKING
# ---------------------------------------------------------

with col2:

    smoke = st.selectbox(
        "🚬 Smoking",
        options=["NO", "YES"],
        format_func=lambda x:
            "No" if x == "NO" else "Yes"
    )


# ---------------------------------------------------------
# ALCOHOL
# ---------------------------------------------------------

with col3:

    alcohol = st.selectbox(
        "🍺 Alcohol Consumption",
        options=["NO", "YES"],
        format_func=lambda x:
            "No" if x == "NO" else "Yes"
    )


# ---------------------------------------------------------
# PHYSICAL ACTIVITY
# ---------------------------------------------------------

physical_activity = st.radio(
    "🏃 Physical Activity",
    options=["NO", "YES"],
    format_func=lambda x:
        "No" if x == "NO" else "Yes",
    horizontal=True
)


# =========================================================
# VALIDATION
# =========================================================

st.divider()

if systolic_bp <= diastolic_bp:

    st.warning(
        "⚠️ Systolic blood pressure should be greater "
        "than diastolic blood pressure."
    )

    valid_input = False

else:

    valid_input = True


# =========================================================
# PREDICTION BUTTONS
# =========================================================

col1, col2, col3 = st.columns([1, 1, 1])

with col2:

    predict_button = st.button(
        "🔍 Predict Cardiovascular Disease",
        use_container_width=True,
        type="primary"
    )


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    if not valid_input:

        st.error(
            "Please correct the blood pressure values before prediction."
        )

    else:

        # Create input DataFrame
        input_data = pd.DataFrame({

            "systolic_bp": [systolic_bp],

            "cholesterol_level": [
                cholesterol_level
            ],

            "smoke": [smoke],

            "alcohol": [alcohol],

            "physical_activity": [
                physical_activity
            ],

            "BMI": [BMI]
        })


        # Make prediction
        prediction = model.predict(input_data)


        # Convert prediction back to original label
        result = label_encoder.inverse_transform(
            prediction
        )[0]


        # =================================================
        # RESULT
        # =================================================

        st.divider()

        st.markdown("## 🔎 Prediction Result")


        if result == "YES":

            st.error(
                "⚠️ Cardiovascular Disease Detected"
            )

            st.write(
                "The model predicted **YES** for cardiovascular disease."
            )

        else:

            st.success(
                "✅ No Cardiovascular Disease Detected"
            )

            st.write(
                "The model predicted **NO** for cardiovascular disease."
            )


        # =================================================
        # INPUT SUMMARY
        # =================================================

        st.markdown("### 📋 Input Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.metric(
                "Systolic BP",
                f"{systolic_bp} mmHg"
            )

            st.metric(
                "BMI",
                f"{BMI:.2f}"
            )

        with summary_col2:

            st.metric(
                "Cholesterol",
                cholesterol_level.replace("_", " ")
            )

            st.metric(
                "Smoking",
                "Yes" if smoke == "YES" else "No"
            )

        with summary_col3:

            st.metric(
                "Alcohol",
                "Yes" if alcohol == "YES" else "No"
            )

            st.metric(
                "Physical Activity",
                "Yes" if physical_activity == "YES" else "No"
            )


# =========================================================
# DISCLAIMER
# =========================================================

st.markdown(
    """
    <div class="disclaimer">

    ⚠️ <b>Disclaimer:</b>
    This application is an educational machine-learning project.
    Its prediction should not be considered a medical diagnosis
    or a substitute for professional medical advice.

    </div>
    """,
    unsafe_allow_html=True
)