import os
import streamlit as st
from roboflow import Roboflow
import cv2
import numpy as np
from PIL import Image

# Set up clean web browser configurations
st.set_page_config(page_title="Fruit Quality Detector", page_icon="🍎", layout="centered")

st.title("🍎 AI-Based Fruit Freshness & Quality Detector")
st.write("Upload an image of fruits to automatically detect targets and assess quality features in real-time.")

# --- STEP 1: INITIALIZE ROBOFLOW HOSTED INFERENCE API ---
@st.cache_resource
def get_roboflow_model():
    rf = Roboflow(api_key="8sVrcaAVcYQREtiYPQ2H")
    project = rf.workspace("master-pfe-2025").project("fruits-fresh-and-rotten")
    model = project.version(3).model
    return model

model = get_roboflow_model()

# --- STEP 2: USER INTERFACE IMAGE UPLOADER ---
uploaded_file = st.file_uploader("Drop a fruit image asset (.jpg, .jpeg, .png)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    temp_path = "temp_upload.jpg"
    image = Image.open(uploaded_file)
    image.save(temp_path)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📸 Original Image")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("🤖 Custom YOLOv8 Output")
        with st.spinner("Querying Roboflow custom vision servers..."):
            # 🔒 FIX: confidence=80 filters out non-fruit objects that look vaguely like fruits
            prediction_response = model.predict(temp_path, confidence=80).json()
            predictions = prediction_response.get("predictions", [])
            
            # --- NON-FRUIT CHECK ---
            if len(predictions) == 0:
                # If no predictions match above 80%, it triggers this error block
                st.error("❌ Error: Detected object is not a recognized fruit!")
                img_rgb = np.array(image) # Show the plain original image without boxes
            else:
                # If it IS a fruit, draw the bounding boxes as normal
                img_bgr = cv2.imread(temp_path)
                for pred in predictions:
                    x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
                    label = pred["class"]
                    confidence = pred["confidence"] * 100
                    
                    x1 = int(x - w/2)
                    y1 = int(y - h/2)
                    x2 = int(x + w/2)
                    y2 = int(y + h/2)
                    
                    color = (0, 255, 0) if "fresh" in label.lower() else (0, 0, 255)
                    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
                    
                    text = f"{label.upper()} {confidence:.1f}%"
                    cv2.putText(img_bgr, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            st.image(img_rgb, use_container_width=True)
            
    if os.path.exists(temp_path):
        os.remove(temp_path)

    # --- STEP 3: SUMMARY DISPLAY LOGIC ---
    if len(predictions) > 0:
        st.success("Analysis executed successfully!")
        st.subheader("📊 Detected Object Summary Metrics")
        for pred in predictions:
            label_name = pred["class"]
            confidence_val = pred["confidence"] * 100
            st.info(f"✨ **Result:** This is a fruit! | **Type:** {label_name.upper()} ({confidence_val:.1f}%)")