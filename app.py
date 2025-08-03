import os
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
os.environ["XDG_CACHE_HOME"] = "./.cache"
import streamlit as st
from ultralytics import YOLO
import numpy as np
import cv2
import pandas as pd
from PIL import Image
from utils.reference_utils import get_reference_scale
from utils.calorie_utils import estimate_total_nutrition

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Load nutrition data
nutrition_df = pd.read_csv("nutrition_db/food_data.csv")

# UI
st.set_page_config(page_title="NutriLens 3.0", layout="centered")
st.title("📸 NutriLens 3.0 - Real-Time Food Nutrition Estimator")
st.write("Take a photo of food using your camera.")

# 🔴 Real-time camera input
uploaded_file = st.camera_input("Take a photo of food")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image)
    st.image(image, caption="Captured Image", channels="RGB")

    # Detection
    results = model(image)
    result_img = results[0].plot()
    st.image(result_img, caption="Detected Food", channels="BGR")

    # Portion scale detection (optional)
    scale = get_reference_scale(image)
    if scale:
        st.success(f"📏 Reference scale detected: {scale:.4f} cm/pixel")
    else:
        st.info("Reference object not found. Using default size estimate.")

    # Nutrition estimation
    total, table = estimate_total_nutrition(results[0], scale, nutrition_df)
    st.subheader("🧾 Nutrition Info")
    st.write(total)
    st.dataframe(table)

st.markdown("---")
st.caption("NutriLens 3.0 - Real-Time Edition")

