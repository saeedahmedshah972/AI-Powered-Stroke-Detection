import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Stroke Detection System",
    page_icon="🧠",
    layout="wide",
)

# ---------------- CUSTOM CSS (MEDICAL UI) ----------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: #ffffff;
}
.main-title {
    font-size: 40px;
    font-weight: bold;
    color: #00d4ff;
}
.card {
    background-color: #161b22;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 0px 10px rgba(0,212,255,0.2);
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
}
.success {
    background-color: #0f5132;
    color: #d1e7dd;
}
.error {
    background-color: #842029;
    color: #f8d7da;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
interpreter = tf.lite.Interpreter(model_path="stroke_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🩺 AI Stroke Detection")
st.sidebar.markdown("""
### Instructions
- Upload MRI/CT Scan  
- Model will analyze image  
- Get instant prediction  

⚠️ *For research use only*
""")

# ---------------- HEADER ----------------
st.markdown('<p class="main-title">🧠 AI Stroke Detection Dashboard</p>', unsafe_allow_html=True)
st.markdown("### Advanced Deep Learning System for Brain Stroke Analysis")

# ---------------- UPLOAD SECTION ----------------
st.markdown("## 📤 Upload Brain Scan")

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    col1, col2 = st.columns(2)

    # ---------------- IMAGE DISPLAY ----------------
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        image = Image.open(uploaded_file).convert("L")
        st.image(image, caption="Uploaded Scan", use_column_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- PREPROCESS ----------------
    img = image.resize((256, 256))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    img_array = np.expand_dims(img_array, axis=-1)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        st.markdown("### 🔬 Preprocessed Image")
        st.image(img, caption="Resized for Model")

        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- PREDICTION ----------------
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    result = output[0]
    confidence = np.max(result)

    st.markdown("## 🧪 Prediction Result")

    if confidence > 0.5:
        st.markdown(
            f'<div class="result-box error">❌ Stroke Detected<br>Confidence: {confidence*100:.2f}%</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-box success">✅ No Stroke Detected<br>Confidence: {confidence*100:.2f}%</div>',
            unsafe_allow_html=True
        )

    # ---------------- PROGRESS BAR ----------------
    st.progress(float(confidence))

    # ---------------- MEDICAL ADVICE ----------------
    st.markdown("## 📋 Clinical Recommendations")

    st.info("""
- If stroke is detected, consult a neurologist immediately  
- Compare with previous scans  
- Perform additional diagnostic tests (MRI, CT Angiography)  
- Do not rely solely on AI prediction  
""")

    st.markdown("---")
    st.caption("© 2026 AI Stroke Detection System | Deep Learning in Healthcare")