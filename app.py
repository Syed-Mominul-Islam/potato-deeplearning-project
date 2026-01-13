import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import pandas as pd
from PIL import Image

# ================= ১. পেজ কনফিগারেশন =================
st.set_page_config(
    page_title="Potato Doctor AI",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= ২. কাস্টম CSS =================
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px;
        border-radius: 10px;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    .result-box {
        padding: 20px;
        background-color: #ffffff;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .prediction-text {
        font-size: 24px;
        font-weight: bold;
        color: #2c3e50;
    }
    .confidence-text {
        font-size: 18px;
        color: #7f8c8d;
    }
    </style>
    """, unsafe_allow_html=True)

# ================= ৩. মডেল লোড =================
MODEL_PATH = "d:/Anwar_Vi/project/potato_model_v2.keras"
CLASS_NAMES = ['Black Scurf', 'Blackleg', 'Blackspot Bruising', 'Brown Rot', 
               'Common Scab', 'Dry Rot', 'Healthy Potatoes', 'Pink Rot', 'Soft Rot']

@st.cache_resource
def load_trained_model():
    model = load_model(MODEL_PATH)
    return model

try:
    model = load_trained_model()
except Exception as e:
    st.error(f"Error loading model: {e}")

# ================= ৪. সাইডবার =================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1134/1134447.png", width=100)
    st.title("Potato Doctor")
    st.info("This AI system detects potato tuber diseases using Deep Learning (CNN).")
    st.markdown("---")
    st.write("**Developed for:** PMIT Project")
    st.write("**Accuracy:** 95%+")

# ================= ৫. মেইন ইন্টারফেস =================

st.markdown("<h2 style='text-align: center; color: #2E86C1;'>🥔 Potato Disease Detection System</h2>", unsafe_allow_html=True)
st.write("---")

col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.subheader("1. Upload Image")
    uploaded_file = st.file_uploader("Select a potato image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption='Uploaded Image', width=350) 
    else:
        st.info("Please upload an image to proceed.")

with col2:
    st.subheader("2. Analysis Result")
    
    if uploaded_file is not None:
        analyze_button = st.button("🔍 Analyze Disease")
        
        if analyze_button:
            with st.spinner('AI is analyzing the skin texture...'):
                # ইমেজ প্রসেসিং (FIXED)
                img_resized = img.resize((256, 256))
                img_array = image.img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)
                # এখানে / 255.0 লাইনটি বাদ দেওয়া হয়েছে

                # প্রেডিকশন
                predictions = model.predict(img_array)
                score = tf.nn.softmax(predictions[0])
                
                predicted_class = CLASS_NAMES[np.argmax(score)]
                confidence = 100 * np.max(score)

            # রেজাল্ট দেখানো
            result_color = "#2ecc71" if "Healthy" in predicted_class else "#e74c3c"
            
            st.markdown(f"""
                <div class="result-box" style="border-left: 5px solid {result_color};">
                    <p class="confidence-text">Diagnosis Result:</p>
                    <p class="prediction-text" style="color: {result_color};">{predicted_class}</p>
                    <p class="confidence-text">Confidence: <b>{confidence:.2f}%</b></p>
                </div>
            """, unsafe_allow_html=True)

            st.write("📊 **Prediction Probability Details:**")
            chart_data = pd.DataFrame({
                'Disease': CLASS_NAMES,
                'Probability': predictions[0]
            })
            st.bar_chart(chart_data.set_index('Disease'))
    else:
        st.write("waiting for image upload...")