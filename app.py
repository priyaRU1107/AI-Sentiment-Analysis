
import streamlit as st
import joblib

# Load the trained model
model = joblib.load("models/sentiment_model.pkl")

# Page configuration
st.set_page_config(
    page_title="AI Sentiment Analysis",
    page_icon="🤖",
    layout="centered"
)

# Application heading
st.title("🤖 AI Sentiment Analysis System")

st.write(
    "Enter a customer review below. "
    "Our AI model will predict whether it is "
    "Positive, Negative or Neutral."
)

# User input
review = st.text_area(
    "Enter your customer review:",
    placeholder="Example: The product quality is excellent..."
)

# Analyse button
if st.button("Analyse Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a customer review.")

    else:
        # Predict sentiment
        prediction = model.predict([review])[0]

        # Calculate prediction confidence
        probabilities = model.predict_proba([review])[0]
        confidence = max(probabilities) * 100

        st.subheader("Analysis Result")

        if prediction == "Positive":
            st.success("😊 Positive Sentiment")

        elif prediction == "Negative":
            st.error("😞 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        st.write("Predicted Sentiment:", prediction)

        st.write(
            "Prediction Confidence:",
            f"{confidence:.2f}%"
        )

        st.progress(float(confidence / 100))

        st.caption(
            "Confidence is the model's estimated probability, "
            "not a guarantee that the prediction is correct."
        )

st.divider()

st.caption(
    "Developed using Python, TF-IDF and Logistic Regression."
)
