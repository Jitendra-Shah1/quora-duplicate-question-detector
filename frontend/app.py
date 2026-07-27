import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Quora Duplicate Question Detector", page_icon="🔍")
st.title("🔍 Quora Duplicate Question Detector")
st.write("Enter two questions to check whether they mean the same thing.")

col1, col2 = st.columns(2)
with col1:
    question1 = st.text_area("Question 1", placeholder="How do I learn Python?")
with col2:
    question2 = st.text_area("Question 2", placeholder="What is the best way to learn Python programming?")

if st.button("Check for duplicate", type="primary"):
    if not question1.strip() or not question2.strip():
        st.warning("Please enter both questions.")
    else:
        with st.spinner("Analyzing..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question1": question1, "question2": question2},
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()
            except requests.exceptions.ConnectionError:
                st.error(
                    "Couldn't reach the API. Make sure it's running: "
                )
                st.stop()
            except requests.exceptions.RequestException as e:
                st.error(f"API request failed: {e}")
                st.stop()

        prob = result["probability"]
        if result["prediction"]:
            st.success(f"✅ Likely duplicates — confidence: {prob:.1%}")
        else:
            st.info(f"❌ Likely different questions — duplicate probability: {prob:.1%}")

        st.progress(prob)