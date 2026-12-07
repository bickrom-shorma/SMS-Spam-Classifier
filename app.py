
import streamlit as st
import pickle
from pathlib import Path

# Load Model and Vectorizer
BASE_DIR = Path(__file__).parent

with open(BASE_DIR / "model" / "model.pkl", "rb") as file:
    model = pickle.load(file)

with open(BASE_DIR / "model" / "vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# Page Configuration
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Classifier")
st.write("Detect whether a message is Spam or Ham.")

# User Input
message = st.text_area(
    "Enter your message:",
    placeholder="Type your SMS message here..."
)

if st.button("Predict", use_container_width=True):

    if message.strip():

        # Convert text into numerical features
        transformed_text = vectorizer.transform([message])

        # Prediction
        prediction = model.predict(transformed_text)[0]

        # Display Result
        prediction = model.predict(transformed_text)[0]

        if prediction == 1:
               st.error("🚨 This is a SPAM message!")
        else:
              st.success("✅ This is a HAM message!")

        # Prediction Probability
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(transformed_text)[0]
            confidence = max(probabilities) * 100

            st.write(f"Confidence: {confidence:.2f}%")

    else:
        st.warning("Please enter a message first.")
