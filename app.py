import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model("pneumonia_detector.h5")

st.title("🩺 Pneumonia Detection from X-ray")
uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg","png","jpeg"])

if uploaded_file:
    img = image.load_img(uploaded_file, target_size=(150,150))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)
    result = "PNEUMONIA" if prediction[0][0] > 0.5 else "NORMAL"
    
    st.image(uploaded_file, caption="Uploaded X-ray", use_container_width=True)
    st.subheader(f"Prediction: {result}")
