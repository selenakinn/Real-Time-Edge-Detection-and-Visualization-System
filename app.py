import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Real-Time Edge Detection and Visualization System", layout="wide")

st.sidebar.header("⚙️ System Settings")

source = st.sidebar.selectbox("Select Image Source:", ["Upload Image", "Use Webcam"])
algorithm = st.sidebar.selectbox("Select Algorithm:", ["Canny Edge Detection", "Laplacian of Gaussian (LoG)"])

st.sidebar.subheader("🎛️ Parameter Tuning")

if algorithm == "Canny Edge Detection":
    st.sidebar.write("Adjust Canny Thresholds:")
    min_val = st.sidebar.slider("Min Threshold (Min Val)", 0, 255, 100)
    max_val = st.sidebar.slider("Max Threshold (Max Val)", 0, 255, 200)

elif algorithm == "Laplacian of Gaussian (LoG)":
    st.sidebar.write("LoG Settings:")
    kernel_size = st.sidebar.slider("Blur (Kernel Size)", 3, 15, 3, step=2)
    log_threshold = st.sidebar.slider("Clarity Threshold", 0, 255, 30)

if source == "Upload Image":
    uploaded_file = st.file_uploader("Drag and drop or select an image to process", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        gray_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🖼️ Original Image")
            st.image(image, use_container_width=True)
            
        with col2:
            st.markdown("### 🖍️ Processed Image")
            if algorithm == "Canny Edge Detection":
                edges = cv2.Canny(gray_img, min_val, max_val)
                st.image(edges, use_container_width=True, channels="GRAY")
                
            elif algorithm == "Laplacian of Gaussian (LoG)":
                blur = cv2.GaussianBlur(gray_img, (kernel_size, kernel_size), 0)
                laplacian = cv2.Laplacian(blur, cv2.CV_64F)
                abs_laplacian = cv2.convertScaleAbs(laplacian)
                _, edges = cv2.threshold(abs_laplacian, log_threshold, 255, cv2.THRESH_BINARY)
                st.image(edges, use_container_width=True, channels="GRAY")

elif source == "Use Webcam":
    run_camera = st.checkbox("Start Camera")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📷 Original Camera")
        original_camera = st.image([])

    with col2:
        st.markdown("### 🖍️ Processed Camera")
        processed_camera = st.image([])

    if run_camera:
        camera = cv2.VideoCapture(0)

        while run_camera:
            is_successful, frame = camera.read()
            if not is_successful:
                st.error("Camera not accessible!")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            original_camera.image(rgb_frame)

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if algorithm == "Canny Edge Detection":
                edges = cv2.Canny(gray_frame, min_val, max_val)
                processed_camera.image(edges, channels="GRAY")

            elif algorithm == "Laplacian of Gaussian (LoG)":
                blur = cv2.GaussianBlur(gray_frame, (kernel_size, kernel_size), 0)
                laplacian = cv2.Laplacian(blur, cv2.CV_64F)
                abs_laplacian = cv2.convertScaleAbs(laplacian)
                _, edges = cv2.threshold(abs_laplacian, log_threshold, 255, cv2.THRESH_BINARY)

                processed_camera.image(edges, channels="GRAY")

        camera.release()
