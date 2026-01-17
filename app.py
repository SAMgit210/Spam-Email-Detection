import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="centered"
)

# Title
st.title("📧 Spam Email Detection")
st.write("Paste an email below to check whether it is **Spam** or **Not Spam**.")

# Input
email_text = st.text_area("Email Content", height=200)

# Button
if st.button("Check Email"):
    if email_text.strip() == "":
        st.warning("Please enter email text.")
    else:
        X = vectorizer.transform([email_text])
        prediction = model.predict(X)[0]

        if prediction == 1:
            st.error("🚨 This email is **SPAM**")
        else:
            st.success("✅ This email is **NOT SPAM**")
