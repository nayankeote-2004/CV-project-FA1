import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
from pathlib import Path
import random
import glob
import itertools

# Import functions from your existing app
from app import (
    load_image,
    to_color_spaces, apply_filters, detect_edges,
    extract_glcm_features, extract_harris_corners, extract_sift_keypoints,
    extract_contours_and_hu_moments, apply_kmeans_segmentation, 
    apply_ransac_line_fitting, apply_pca_to_image
)

# Set page configuration
st.set_page_config(
    page_title="Computer Vision Basics Demo",
    page_icon="🔍",
    layout="wide"
)

# Page title and description
st.title("Computer Vision Basics Demo")
st.markdown("""
This interactive application demonstrates fundamental computer vision techniques.
Upload an image or select from examples to visualize different concepts.
""")

# Sidebar for controls
st.sidebar.header("Controls")

# Image input options
input_option = st.sidebar.radio(
    "Select image source:",
    ["Upload Image", "Use Example Image"]
)

# Get default dataset path
dataset_path = "archive/animals/animals"

if input_option == "Upload Image":
    uploaded_file = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        # Save the uploaded file to disk temporarily
        with open("temp_uploaded_image.jpg", "wb") as f:
            f.write(uploaded_file.getbuffer())
        image_path = "temp_uploaded_image.jpg"
    else:
        st.warning("Please upload an image to proceed.")
        st.stop()
else:
    # Choose random images from dataset
    def choose_random_images_from_dataset(dataset_path, num_images=10):
        """Select random images from the dataset"""
        if os.path.exists(dataset_path):
            # Get all class directories
            animal_classes = sorted([d for d in Path(dataset_path).iterdir() if d.is_dir()])
            
            if not animal_classes:
                return []
            
            # Get all images from all classes
            all_images = []
            for class_dir in animal_classes:
                # Get all images for this class
                image_files = list(itertools.chain.from_iterable(
                    [glob.glob(str(class_dir / f"*.{ext}")) for ext in ["jpg", "jpeg", "png", "bmp"]]
                ))
                all_images.extend(image_files)
            
            # Select random images
            if all_images:
                return random.sample(all_images, min(num_images, len(all_images)))
        return []
    
    # Get example images - changed to 10 images
    if os.path.exists(dataset_path):
        example_images = choose_random_images_from_dataset(dataset_path, 10)
        if example_images:
            # Get image paths and display names (showing class/category info)
            image_names = [f"{Path(img).parent.name}/{Path(img).name}" for img in example_images]
            selected_image_name = st.sidebar.selectbox("Select an example image:", image_names)
            # Extract just the filename part to match with paths
            selected_image_filename = selected_image_name.split("/")[1]
            image_path = next(img for img in example_images if Path(img).name == selected_image_filename)
        else:
            st.sidebar.error(f"No images found in {dataset_path}")
            st.stop()
    else:
        st.sidebar.error(f"Dataset not found at {dataset_path}")
        st.stop()

# Load the selected image
try:
    img = load_image(image_path)
    spaces = to_color_spaces(img)
    gray = spaces['gray']
    
    # Display the original image
    st.subheader("Original Image")
    st.image(img, caption="Original Image", use_column_width=True)
    
    # Technique selection in sidebar
    st.sidebar.header("Techniques")
    technique = st.sidebar.selectbox(
        "Select a computer vision technique:",
        ["Color Spaces", "Image Filtering", "Edge Detection", 
         "Feature Extraction", "Segmentation", "PCA Analysis"]  # Removed "Binary & Morphology"
    )
    
    # Display selected technique
    st.header(f"{technique}")
    
    if technique == "Color Spaces":
        # Show color space options
        color_space = st.selectbox(
            "Select color space:",
            ["All Color Spaces", "RGB", "BGR", "Grayscale", "HSV", "LAB"]
        )
        
        if color_space == "All Color Spaces":
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(img, caption="RGB")
                st.image(spaces['gray'], caption="Grayscale", use_column_width=True)
            with col2:
                st.image(spaces['bgr'][..., ::-1], caption="BGR (displayed as RGB)")
                st.image(cv2.cvtColor(spaces['hsv'], cv2.COLOR_HSV2RGB), caption="HSV")
            with col3:
                st.image(cv2.cvtColor(spaces['lab'], cv2.COLOR_LAB2RGB), caption="LAB")
        elif color_space == "RGB":
            st.image(img, caption="RGB", use_column_width=True)
        elif color_space == "BGR":
            st.image(spaces['bgr'][..., ::-1], caption="BGR (displayed as RGB)", use_column_width=True)
        elif color_space == "Grayscale":
            st.image(spaces['gray'], caption="Grayscale", use_column_width=True)
        elif color_space == "HSV":
            st.image(cv2.cvtColor(spaces['hsv'], cv2.COLOR_HSV2RGB), caption="HSV", use_column_width=True)
        elif color_space == "LAB":
            st.image(cv2.cvtColor(spaces['lab'], cv2.COLOR_LAB2RGB), caption="LAB", use_column_width=True)
    
    elif technique == "Image Filtering":
        filters = apply_filters(gray)
        filter_type = st.selectbox(
            "Select filter:",
            ["All Filters", "Original", "Gaussian Blur", "Median Blur", "Bilateral Filter"]
        )
        
        if filter_type == "All Filters":
            col1, col2 = st.columns(2)
            with col1:
                st.image(gray, caption="Original", use_column_width=True)
                st.image(filters['gaussian'], caption="Gaussian Blur", use_column_width=True)
            with col2:
                st.image(filters['median'], caption="Median Blur", use_column_width=True)
                st.image(filters['bilateral'], caption="Bilateral Filter", use_column_width=True)
        elif filter_type == "Original":
            st.image(gray, caption="Original", use_column_width=True)
        elif filter_type == "Gaussian Blur":
            st.image(filters['gaussian'], caption="Gaussian Blur", use_column_width=True)
        elif filter_type == "Median Blur":
            st.image(filters['median'], caption="Median Blur", use_column_width=True)
        elif filter_type == "Bilateral Filter":
            st.image(filters['bilateral'], caption="Bilateral Filter", use_column_width=True)
    
    elif technique == "Edge Detection":
        edges = detect_edges(gray)
        edge_type = st.selectbox(
            "Select edge detection method:",
            ["All Edge Methods", "Original", "Sobel Magnitude", "Laplacian", "Canny"]
        )
        
        if edge_type == "All Edge Methods":
            col1, col2 = st.columns(2)
            with col1:
                st.image(gray, caption="Original", use_column_width=True)
                st.image(edges['sobel_magnitude'], caption="Sobel Magnitude", use_column_width=True)
            with col2:
                st.image(edges['laplacian'], caption="Laplacian", use_column_width=True)
                st.image(edges['canny'], caption="Canny", use_column_width=True)
        elif edge_type == "Original":
            st.image(gray, caption="Original", use_column_width=True)
        elif edge_type == "Sobel Magnitude":
            st.image(edges['sobel_magnitude'], caption="Sobel Magnitude", use_column_width=True)
        elif edge_type == "Laplacian":
            st.image(edges['laplacian'], caption="Laplacian", use_column_width=True)
        elif edge_type == "Canny":
            st.image(edges['canny'], caption="Canny", use_column_width=True)
    
    elif technique == "Feature Extraction":
        feature_type = st.selectbox(
            "Select feature extraction method:",
            ["All Features", "Harris Corners", "SIFT Keypoints", "Contours"]  # Removed LBP Features
        )
        
        # Extract features
        _, corner_image = extract_harris_corners(gray)
        _, _, sift_image = extract_sift_keypoints(gray)
        # Binary image for contours
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, contour_img, _ = extract_contours_and_hu_moments(binary)
        
        if feature_type == "All Features":
            col1, col2 = st.columns(2)
            with col1:
                st.image(corner_image, caption="Harris Corners", use_column_width=True)
                st.image(cv2.cvtColor(sift_image, cv2.COLOR_BGR2RGB), caption="SIFT Keypoints", use_column_width=True)
            with col2:
                st.image(contour_img, caption="Contours", use_column_width=True)
                st.image(img, caption="Original", use_column_width=True)
        elif feature_type == "Harris Corners":
            st.image(corner_image, caption="Harris Corners", use_column_width=True)
        elif feature_type == "SIFT Keypoints":
            st.image(cv2.cvtColor(sift_image, cv2.COLOR_BGR2RGB), caption="SIFT Keypoints", use_column_width=True)
        elif feature_type == "Contours":
            st.image(contour_img, caption="Contours", use_column_width=True)
    
    elif technique == "Segmentation":
        seg_type = st.selectbox(
            "Select segmentation method:",
            ["All Methods", "K-Means", "RANSAC Line Fitting"]
        )
        
        # Apply segmentation methods
        kmeans_img, _ = apply_kmeans_segmentation(img, k=3)
        edges = cv2.Canny(gray, 100, 200)
        _, ransac_img = apply_ransac_line_fitting(edges)
        
        if seg_type == "All Methods":
            col1, col2 = st.columns(2)
            with col1:
                st.image(kmeans_img, caption="K-Means (k=3)", use_column_width=True)
                st.image(img, caption="Original", use_column_width=True)
            with col2:
                st.image(ransac_img, caption="RANSAC Line Fitting", use_column_width=True)
        elif seg_type == "K-Means":
            st.image(kmeans_img, caption="K-Means (k=3)", use_column_width=True)
        elif seg_type == "RANSAC Line Fitting":
            st.image(ransac_img, caption="RANSAC Line Fitting", use_column_width=True)
    
    elif technique == "PCA Analysis":
        pca_rgb, components, explained_variance = apply_pca_to_image(img)
        
        pca_type = st.selectbox(
            "Select PCA visualization:",
            ["All PCA Visualizations", "PCA RGB", "1st Component", "2nd Component", "3rd Component"]
        )
        
        if pca_type == "All PCA Visualizations":
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(pca_rgb, caption="PCA RGB Visualization", use_column_width=True)
            with col2:
                st.image(components[0], caption=f"1st Component ({explained_variance[0]:.2%} variance)", use_column_width=True)
                st.image(components[2], caption=f"3rd Component ({explained_variance[2]:.2%} variance)", use_column_width=True)
            with col3:
                st.image(components[1], caption=f"2nd Component ({explained_variance[1]:.2%} variance)", use_column_width=True)
        elif pca_type == "PCA RGB":
            st.image(pca_rgb, caption="PCA RGB Visualization", use_column_width=True)
        elif pca_type == "1st Component":
            st.image(components[0], caption=f"1st Component ({explained_variance[0]:.2%} variance)", use_column_width=True)
        elif pca_type == "2nd Component":
            st.image(components[1], caption=f"2nd Component ({explained_variance[1]:.2%} variance)", use_column_width=True)
        elif pca_type == "3rd Component":
            st.image(components[2], caption=f"3rd Component ({explained_variance[2]:.2%} variance)", use_column_width=True)

except Exception as e:
    st.error(f"Error processing image: {e}")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Computer Vision")