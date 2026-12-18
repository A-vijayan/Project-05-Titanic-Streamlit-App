import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Predictor")
st.write("An educational ML demo using a Decision Tree trained on historical Titanic data.")
st.info("For learning only. Predictions are estimates, not facts about real people.")

@st.cache_resource
def load_artifact():
    return joblib.load(os.path.join(os.path.dirname(__file__), "model.joblib"))

with st.form("passenger"):
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
    age = st.slider("Age", 1, 80, 30)
    fare = st.slider("Fare", 0.0, 500.0, 30.0)
    submitted = st.form_submit_button("Predict survival")

if submitted:
    artifact = load_artifact()
    row = pd.DataFrame([[pclass, 1 if sex == "Female" else 0, age, fare]],
                       columns=artifact["features"])
    model = artifact["model"]
    probs = model.predict_proba(row)[0]
    survival_prob = float(probs[list(model.classes_).index(1)])
    prediction = int(model.predict(row)[0])
    st.metric("Estimated chance of survival", f"{survival_prob:.0%}")
    if prediction:
        st.success("The model predicts: survived.")
    else:
        st.warning("The model predicts: did not survive.")

with st.expander("About this model"):
    st.write("DecisionTreeClassifier(max_depth=4, random_state=42).")
    st.write("Training data: cleaned Titanic passenger records.")
    st.write("Project 04 held-out test accuracy: 79.7%.")
