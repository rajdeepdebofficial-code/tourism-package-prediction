from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_tourism_model.joblib"

st.set_page_config(page_title="Tourism package prediction", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Wellness tourism package prediction")
st.write("Enter the customer details to check whether they are likely to buy the package.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run the GitHub Actions pipeline first.")
    st.stop()

model = load_model()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Customer details")
    age = st.number_input("Age", 18, 100, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly income", 1000, 100000, 22000, step=500)

with col2:
    st.subheader("Travel profile")
    city_tier = st.selectbox("City tier", [1, 2, 3])
    persons = st.number_input("Number of persons visiting", 1, 10, 3)
    children = st.number_input("Children below 5 visiting", 0, 5, 1)
    star = st.selectbox("Preferred property star", [3, 4, 5])
    trips = st.number_input("Trips per year", 0, 30, 3)
    passport = st.selectbox("Has passport", ["No", "Yes"])
    own_car = st.selectbox("Owns a car", ["No", "Yes"])

with col3:
    st.subheader("Sales interaction")
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = st.selectbox("Product pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    duration = st.number_input("Duration of pitch (minutes)", 1, 150, 15)
    followups = st.number_input("Number of follow-ups", 0, 10, 4)
    satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# column names must match the training data
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups,
    "ProductPitched": product,
    "PreferredPropertyStar": star,
    "MaritalStatus": marital,
    "NumberOfTrips": trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children,
    "Designation": designation,
    "MonthlyIncome": income,
}])

if st.button("Predict"):
    probability = model.predict_proba(input_df)[0, 1]
    if probability >= 0.5:
        st.success(f"This customer is likely to buy the package (probability {probability:.1%}).")
    else:
        st.warning(f"This customer is unlikely to buy the package (probability {probability:.1%}).")
    st.write("Input data")
    st.dataframe(input_df)
