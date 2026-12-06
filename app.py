"""
Streamlit interface for the XGBoost diabetes-risk model.

Run:
    streamlit run app.py

First train the model with:
    python train_model.py
"""
from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"

st.set_page_config(page_title="Diabetes Risk Estimator", layout="wide")
st.title("Diabetes Mellitus Risk Estimator")
st.caption(
    "Academic machine-learning project. This tool is for educational purposes "
    "only and is not a medical diagnosis or a substitute for professional care."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

try:
    with MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)  # Only load a model file you created/trust.
    model = artifact["model"]
    features = artifact["features"]
    train_means = artifact["train_means"]
except Exception as exc:
    st.error(f"Could not load the model artifact: {exc}")
    st.stop()

st.sidebar.header("Enter the record's information")
st.sidebar.caption("Choose the encoded values that match the dataset.")

with st.sidebar.expander("Health indicators", expanded=True):
    high_bp = st.selectbox("High blood pressure (HighBP)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    high_chol = st.selectbox("High cholesterol (HighChol)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    chol_check = st.selectbox("Cholesterol check (CholCheck)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0, step=0.1)
    gen_hlth = st.selectbox("General health (GenHlth)", [1, 2, 3, 4, 5], index=2,
                            help="Dataset scale: 1 to 5. Check the dataset documentation for exact labels.")
    ment_hlth = st.slider("Mental health: days not good (MentHlth)", 0, 30, 2)
    phys_hlth = st.slider("Physical health: days not good (PhysHlth)", 0, 30, 3)
    diff_walk = st.selectbox("Difficulty walking (DiffWalk)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

with st.sidebar.expander("Lifestyle and habits"):
    smoker = st.selectbox("Smoker", [0, 1], help="Use the 0/1 coding in your dataset.")
    phys_activity = st.selectbox("Physical activity (PhysActivity)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    fruits = st.selectbox("Fruit consumption (Fruits)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    veggies = st.selectbox("Vegetable consumption (Veggies)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    heavy_alcohol = st.selectbox("Heavy alcohol consumption (HvyAlcoholConsump)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

with st.sidebar.expander("Medical history and healthcare"):
    stroke = st.selectbox("Stroke", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    heart_disease = st.selectbox("Heart disease or attack", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    any_healthcare = st.selectbox("Any healthcare coverage", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    no_doc_cost = st.selectbox("Could not see a doctor due to cost", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

with st.sidebar.expander("Demographics"):
    sex = st.selectbox("Sex (encoded)", [0, 1], help="Select the numeric code used in your dataset; confirm its meaning from the dataset documentation.")
    age = st.selectbox(
        "Age group (Age)",
        list(range(1, 14)),
        format_func=lambda x: f"{x} — " + {
            1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39",
            5: "40–44", 6: "45–49", 7: "50–54", 8: "55–59",
            9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79",
            13: "80 or older"
        }[x],
        help="Common BRFSS age-group coding. Verify that this matches the source/version of your dataset."
    )
    education = st.selectbox(
        "Education level (Education)", list(range(1, 7)),
        help="Encoded category 1–6. Confirm exact category labels against your dataset documentation."
    )
    income = st.selectbox(
        "Income category (Income)", list(range(1, 9)),
        help="Encoded category 1–8. Confirm exact category labels against your dataset documentation."
    )

input_values = {
    "HighBP": high_bp,
    "HighChol": high_chol,
    "CholCheck": chol_check,
    "BMI": bmi,
    "Smoker": smoker,
    "Stroke": stroke,
    "HeartDiseaseorAttack": heart_disease,
    "PhysActivity": phys_activity,
    "Fruits": fruits,
    "Veggies": veggies,
    "HvyAlcoholConsump": heavy_alcohol,
    "AnyHealthcare": any_healthcare,
    "NoDocbcCost": no_doc_cost,
    "GenHlth": gen_hlth,
    "MentHlth": ment_hlth,
    "PhysHlth": phys_hlth,
    "DiffWalk": diff_walk,
    "Sex": sex,
    "Age": age,
    "Education": education,
    "Income": income,
}

# Preserve the exact training feature order.
input_df = pd.DataFrame([[input_values[column] for column in features]], columns=features)

st.subheader("Input summary")
st.dataframe(input_df, use_container_width=True)

if st.button("Estimate risk", type="primary"):
    # Apply the same training-set mean imputation values used during training.
    input_df = input_df.fillna(pd.Series(train_means)).fillna(0)
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    st.subheader("Model output")
    st.metric("Model-estimated positive-class probability", f"{probability * 100:.1f}%")
    st.progress(max(0, min(100, int(round(probability * 100)))))

    if prediction == 1:
        st.warning("The model classified this input as class 1.")
    else:
        st.success("The model classified this input as class 0.")

    st.info(
        "This is a machine-learning output based on the dataset's labels. "
        "It does not establish whether a person has diabetes. Consult a qualified "
        "healthcare professional for medical assessment."
    )
