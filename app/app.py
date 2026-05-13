import streamlit as st
import joblib

from src.data.preprocess import clean_text


model = joblib.load(
    "models/sentiment_model.pkl"
)

st.title(
    "Sentiment Analysis App"
)

user_input = st.text_area(
    "Enter your text"
)

if st.button("Predict"):

    cleaned_text = clean_text(
        user_input
    )

    prediction = model.predict(
        [cleaned_text]
    )

    st.success(
        f"Prediction: {prediction[0]}"
    )
