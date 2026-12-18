
import streamlit as st
import joblib

from preprocessing import clean_text

st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("imdb_sentiment_model.pkl")

model = load_model()

st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review to predict its sentiment."
)

review = st.text_area(
    "Enter your movie review:",
    height=150,
    placeholder="Type your movie review here..."
)

if st.button("Predict Sentiment"):

    if not review.strip():

        st.warning("Please enter a movie review.")

    else:

        cleaned_review = clean_text(review)

        prediction = model.predict([cleaned_review])[0]

        probabilities = model.predict_proba(
            [cleaned_review]
        )[0]

        if prediction == 1:
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")

        st.subheader("Prediction Confidence")

        st.write(
            f"Negative: {probabilities[0] * 100:.2f}%"
        )

        st.write(
            f"Positive: {probabilities[1] * 100:.2f}%"
        )

st.divider()

st.caption("IMDb Movie Reviews | NLP Machine Learning Project")
