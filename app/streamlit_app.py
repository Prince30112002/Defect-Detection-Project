# app/streamlit_app.py

import streamlit as st
import numpy as np
import cv2
from keras.models import load_model

IMG_SIZE = 128
CLASSES = ["defect", "no_defect"]

# -------------------------
# Load trained model
# -------------------------
model = load_model("../models/defect_detector.h5")

# -------------------------
# Streamlit UI
# -------------------------
st.title("Defect Detection App")
st.write("Upload an image and check if it's a defect or not")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_resized = img_resized.astype(np.float32) / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    # Predict
    pred = model.predict(img_resized)
    class_idx = np.argmax(pred)
    st.write(f"Prediction: **{CLASSES[class_idx]}**")
