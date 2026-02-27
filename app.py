import streamlit as st
import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("📰 Fake News Detection App")
st.write("Enter a news headline or content below to check if it is Real or Fake.")

text = st.text_area("Enter News Content")

if st.button("Predict"):
    if text.strip() != "":
        text_vec = vectorizer.transform([text])
        prediction = model.predict(text_vec)
        probability = model.predict_proba(text_vec)

        confidence = round(max(probability[0]) * 100, 2)

        if prediction[0] == 1:
            st.success(f"✅ This is Real News")
        else:
            st.error(f"❌ This is Fake News")

        st.info(f"Prediction Confidence: {confidence}%")
    else:
        st.warning("Please enter some text.")