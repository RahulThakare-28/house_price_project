
import streamlit as st
from src.inference import predict_price

st.set_page_config(
    page_title=" House Price Prediction",
    layout="centered"
)


# App Title
st.title(" House Price Prediction App")
st.write("Enter house details to predict the price")

# Placeholder for prediction popup (TOP)
prediction_placeholder = st.empty()


# Numeric Inputs 2 Columns
col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=100, step=10)
    bedrooms = st.number_input("Bedrooms", min_value=1, step=1)
    parking = st.number_input("Parking Spaces", min_value=0, step=1)

with col2:
    bathrooms = st.number_input("Bathrooms", min_value=1, step=1)
    stories = st.number_input("Stories", min_value=1, step=1)



col3, col4, col5 = st.columns(3)

with col3:
    mainroad = st.selectbox("Main Road Access", ["yes", "no"])
    basement = st.selectbox("Basement", ["yes", "no"])

with col4:
    guestroom = st.selectbox("Guest Room", ["yes", "no"])
    hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])

with col5:
    airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
    prefarea = st.selectbox("Preferred Area", ["yes", "no"])


furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

st.divider()

# Prediction Button

if st.button(" Predict Price", use_container_width=True):
    input_data = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }

    try:
        prediction = predict_price(input_data)

        # Top popup-style result
        prediction_placeholder.success(
            f" Estimated House Price: ₹ {prediction:,.2f}"
        )

        # Toast notification (popup feel)
        st.toast("Prediction Successful!")

    except Exception as e:
        prediction_placeholder.error(f" Error: {e}")
