
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Restaurant Rating Prediction",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ Restaurant Rating Prediction")
st.write("Enter restaurant details to predict its rating out of 5.")

# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load("rating.pkl")
    return model

model = load_model()

st.subheader("Enter Restaurant Details")

col1, col2 = st.columns(2)

with col1:
    online_order = st.selectbox(
        "Online Order Availability",
        ["Yes", "No"]
    )

    book_table = st.selectbox(
        "Book Table Availability",
        ["Yes", "No"]
    )

    votes = st.number_input(
        "Number of Customer Votes",
        min_value=0,
        value=100
    )

    location = st.text_input(
        "Restaurant Location",
        "Indiranagar"
    )

    rest_type = st.selectbox(
        "Restaurant Type",
        ["Casual Dining", "Cafe", "Quick Bites",
         "Delivery", "Fine Dining", "Dessert Parlour"]
    )

with col2:
    cuisines = st.text_input(
        "Cuisine",
        "North Indian, Chinese"
    )

    cost = st.number_input(
        "Approximate Cost for Two People (₹)",
        min_value=0,
        value=800
    )

    listed_type = st.selectbox(
        "Restaurant Category",
        ["Delivery", "Dine-out", "Desserts",
         "Cafes", "Drinks & nightlife"]
    )

    listed_city = st.text_input(
        "Listed City",
        "Bangalore"
    )

# Prediction
if st.button("Predict Restaurant Rating"):

    restaurant = pd.DataFrame([{
        "online_order": online_order,
        "book_table": book_table,
        "votes": votes,
        "location": location,
        "rest_type": rest_type,
        "cuisines": cuisines,
        "approx_cost(for two people)": cost,
        "listed_in(type)": listed_type,
        "listed_in(city)": listed_city
    }])

    prediction = model.predict(restaurant)[0]

    st.subheader("Prediction Result")

    st.success(
        f"Predicted Restaurant Rating: {prediction:.2f} / 5"
    )

    if prediction >= 4:
        st.info("This restaurant has a high predicted rating.")
    elif prediction >= 3:
        st.info("This restaurant has a moderate predicted rating.")
    else:
        st.warning("This restaurant has a low predicted rating.")
