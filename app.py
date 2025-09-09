import os
import cv2
import sys
import argparse
import warnings
import random
import itertools
import glob
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib import gridspec

from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops
from skimage.util import img_as_float, img_as_ubyte
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

def load_image(path, size=(224, 224)):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Failed to read: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img

def to_color_spaces(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    return {"rgb": img_rgb, "bgr": img_bgr, "gray": gray, "hsv": hsv, "lab": lab}

def apply_filters(gray):
    gaussian = cv2.GaussianBlur(gray, (5, 5), 1.0)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    return {"gaussian": gaussian, "median": median, "bilateral": bilateral}

def detect_edges(gray):
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_magnitude = cv2.magnitude(sobelx, sobely)
    sobel_magnitude = cv2.normalize(sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    canny = cv2.Canny(gray, 100, 200)
    
    return {
        "sobelx": sobelx,
        "sobely": sobely,
        "sobel_magnitude": sobel_magnitude,
        "laplacian": laplacian,
        "canny": canny
    }

def extract_glcm_features(gray, visualize=True):
    """Extract Gray-Level Co-occurrence Matrix texture features"""
    gray_q = (gray // 4).astype(np.uint8)
    
    glcm = graycomatrix(
        gray_q, 
        distances=[1, 2, 4], 
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=64,
        symmetric=True,
        normed=True
    )
    
    properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    features = {}
    
    for prop in properties:
        features[prop] = graycoprops(glcm, prop).flatten()
    
    if visualize:
        glcm_vis = glcm[:16, :16, 0, 0]
        return features, glcm_vis
    return features

def detect_harris_corners(gray, visualize=True):
    """Detect corners using Harris corner detector"""
    # Convert to float32
    gray_float = np.float32(gray)
    
    corner_response = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
    
    if visualize:
        corner_threshold = 0.01 * corner_response.max()
        corner_image = np.zeros_like(gray)
        corner_image[corner_response > corner_threshold] = 255
        return corner_response, corner_image
    return corner_response

def extract_sift_keypoints(gray, visualize=True):
    # Scale Inveriant Feature Transform (SIFT)
    try:
        if hasattr(cv2, 'SIFT_create'):
            sift = cv2.SIFT_create()
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            
            if visualize:
                kp_image = cv2.drawKeypoints(
                    gray, keypoints, None, 
                    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
                )                pip freeze > requirements.txt
                return keypoints, descriptors, kp_image
            return keypoints, descriptors
        else:
            return None, None, gray if visualize else (None, None)
    except:
        return None, None, gray if visualize else (None, None)

def extract_surf_keypoints(gray, visualize=True):
    try:
        if hasattr(cv2, 'xfeatures2d') and hasattr(cv2.xfeatures2d, 'SURF_create'):
            surf = cv2.xfeatures2d.SURF_create(400)
            keypoints, descriptors = surf.detectAndCompute(gray, None)
            
            if visualize:
                kp_image = cv2.drawKeypoints(
                    gray, keypoints, None, 
                    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
                )
                return keypoints, descriptors, kp_image
            return keypoints, descriptors
        else:
            return None, None, gray if visualize else (None, None)
    except:
        return None, None, gray if visualize else (None, None)

def extract_contours_and_hu_moments(binary_img):
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    contour_img = np.zeros((binary_img.shape[0], binary_img.shape[1], 3), dtype=np.uint8)
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(largest_contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
    else:
        hu_moments = np.zeros(7)
    
    return contours, contour_img, hu_moments

def apply_kmeans_segmentation(img_rgb, k=3):
    pixels = img_rgb.reshape((-1, 3)).astype(np.float32)
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    centers = np.uint8(centers)
    segmented_img = centers[labels.flatten()]
    segmented_img = segmented_img.reshape(img_rgb.shape)
    
    labels_img = labels.reshape(img_rgb.shape[:2])
    
    return segmented_img, labels_img

def apply_ransac_line_fitting(edge_img, n_lines=3, visualize=True):
    y_coords, x_coords = np.where(edge_img > 0)
    points = np.column_stack((x_coords, y_coords))
    
    if len(points) < 10:
        return None, edge_img
    
    vis_img = cv2.cvtColor(edge_img, cv2.COLOR_GRAY2RGB) if visualize else None
    
    best_lines = []
    remaining_points = points.copy()
    for _ in range(min(n_lines, 3)):
        if len(remaining_points) < 10:
            break
            
        best_inliers = []
        best_model = None
        
        for _ in range(100):
            sample_indices = np.random.choice(len(remaining_points), 2, replace=False)
            p1, p2 = remaining_points[sample_indices]
            
            if np.linalg.norm(p1 - p2) < 20:
                continue
                
            a = p2[1] - p1[1]
            b = p1[0] - p2[0]
            c = p2[0]*p1[1] - p1[0]*p2[1]
            norm = np.sqrt(a*a + b*b)
            
            if norm < 1e-10:
                continue
                
            a, b, c = a/norm, b/norm, c/norm
            
            distances = np.abs(a*remaining_points[:, 0] + b*remaining_points[:, 1] + c)
            
            threshold = 2.0
            inlier_indices = np.where(distances < threshold)[0]
            inliers = remaining_points[inlier_indices]
            
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_model = (a, b, c)
        
        if best_model and len(best_inliers) > 10:
            best_lines.append((best_model, best_inliers))
            mask = np.ones(len(remaining_points), dtype=bool)
            for idx in range(len(remaining_points)):
                if any(np.array_equal(remaining_points[idx], inlier) for inlier in best_inliers):
                    mask[idx] = False
            remaining_points = remaining_points[mask]
    
    if visualize and best_lines:
        # Draw lines on the visualization image
        h, w = edge_img.shape
        for (a, b, c), _ in best_lines:
            if abs(b) > 1e-10:  # Non-vertical line
                x1, x2 = 0, w-1
                y1 = int((-c - a*x1) / b)
                y2 = int((-c - a*x2) / b)
                cv2.line(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            else:  # Vertical line
                x = int(-c / a)
                cv2.line(vis_img, (x, 0), (x, h-1), (0, 0, 255), 2)
    
    return best_lines, vis_img

def apply_pca_to_image(img_rgb):
    h, w, c = img_rgb.shape
    pixels = img_rgb.reshape(-1, c).astype(np.float32)
    
    mean_pixel = np.mean(pixels, axis=0)
    centered_pixels = pixels - mean_pixel
    
    pca = PCA(n_components=3)
    pca.fit(centered_pixels)
    
    transformed = pca.transform(centered_pixels)
    
    pca_img = np.zeros_like(pixels, dtype=np.float32)
    
    pca_img[:, 0] = transformed[:, 0]
    component1 = ((pca_img[:, 0] - pca_img[:, 0].min()) / 
                 (pca_img[:, 0].max() - pca_img[:, 0].min() + 1e-10) * 255).astype(np.uint8)
    
    pca_img[:, 1] = transformed[:, 1]
    component2 = ((pca_img[:, 1] - pca_img[:, 1].min()) / 
                 (pca_img[:, 1].max() - pca_img[:, 1].min() + 1e-10) * 255).astype(np.uint8)
    
    pca_img[:, 2] = transformed[:, 2]
    component3 = ((pca_img[:, 2] - pca_img[:, 2].min()) / 
                 (pca_img[:, 2].max() - pca_img[:, 2].min() + 1e-10) * 255).astype(np.uint8)
    
    component1_img = component1.reshape(h, w)
    component2_img = component2.reshape(h, w)
    component3_img = component3.reshape(h, w)
    
    pca_rgb = np.stack([component1_img, component2_img, component3_img], axis=2)
    
    return pca_rgb, (component1_img, component2_img, component3_img), pca.explained_variance_ratio_


def display_color_spaces(img_rgb):
    spaces = to_color_spaces(img_rgb)
    
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    axes[0].imshow(spaces['rgb'])
    axes[0].set_title('Original (RGB)')
    
    axes[1].imshow(spaces['bgr'][..., ::-1])  
    axes[1].set_title('BGR (displayed as RGB)')
    
    axes[2].imshow(spaces['gray'], cmap='gray')
    axes[2].set_title('Grayscale')
    
    axes[3].imshow(cv2.cvtColor(spaces['hsv'], cv2.COLOR_HSV2RGB))  
    axes[3].set_title('HSV')
    
    axes[4].imshow(cv2.cvtColor(spaces['lab'], cv2.COLOR_LAB2RGB)) 
    axes[4].set_title('LAB')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def display_filters(gray_img):
    filters = apply_filters(gray_img)
    
    fig, axes = plt.subplots(1, 4, figsize=(15, 3))
    axes[0].imshow(gray_img, cmap='gray')
    axes[0].set_title('Original')
    
    axes[1].imshow(filters['gaussian'], cmap='gray')
    axes[1].set_title('Gaussian Blur')
    
    axes[2].imshow(filters['median'], cmap='gray')
    axes[2].set_title('Median Blur')
    
    axes[3].imshow(filters['bilateral'], cmap='gray')
    axes[3].set_title('Bilateral Filter')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def display_edges(gray_img):
    edges = detect_edges(gray_img)
    
    fig, axes = plt.subplots(1, 4, figsize=(15, 3))
    axes[0].imshow(gray_img, cmap='gray')
    axes[0].set_title('Original')
    
    axes[1].imshow(edges['sobel_magnitude'], cmap='gray')
    axes[1].set_title('Sobel Magnitude')
    
    axes[2].imshow(edges['laplacian'], cmap='gray')
    axes[2].set_title('Laplacian')
    
    axes[3].imshow(edges['canny'], cmap='gray')
    axes[3].set_title('Canny')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def extract_harris_corners(gray, visualize=True):
    
    gray_float = np.float32(gray)
    
    
    corner_response = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
    
    if visualize:
        corner_threshold = 0.01 * corner_response.max()
        corner_image = np.zeros_like(gray)
        corner_image[corner_response > corner_threshold] = 255
        return corner_response, corner_image
    return corner_response

def display_features(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    
    # Extract features with visualization
    _, keypoints_image = extract_harris_corners(gray)
    _, _, sift_image = extract_sift_keypoints(gray)
    
    # Binary image for contours
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, contour_img, _ = extract_contours_and_hu_moments(binary)
    
    # Adjust layout to a 2x2 grid without LBP
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()  # Make it easier to index
    
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    
    axes[1].imshow(keypoints_image, cmap='gray')
    axes[1].set_title('Harris Corners')
    
    axes[2].imshow(cv2.cvtColor(sift_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title('SIFT Keypoints')
    
    axes[3].imshow(contour_img)
    axes[3].set_title('Contours')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def display_segmentation(img_rgb):
   
    kmeans_img, _ = apply_kmeans_segmentation(img_rgb, k=3)
    
    # Edge-based segmentation using Canny edges
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    _, ransac_img = apply_ransac_line_fitting(edges)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    
    axes[1].imshow(kmeans_img)
    axes[1].set_title('K-Means (k=3)')
    
    axes[2].imshow(ransac_img)
    axes[2].set_title('RANSAC Line Fitting')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def display_pca_analysis(img_rgb):
    """Display PCA dimensionality reduction"""
    pca_rgb, components, explained_variance = apply_pca_to_image(img_rgb)
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    
    axes[1].imshow(pca_rgb)
    axes[1].set_title('PCA RGB Visualization')
    
    axes[2].imshow(components[0], cmap='gray')
    axes[2].set_title(f'1st Component\n{explained_variance[0]:.2%} variance')
    
    axes[3].imshow(components[1], cmap='gray')
    axes[3].set_title(f'2nd Component\n{explained_variance[1]:.2%} variance')
    
    axes[4].imshow(components[2], cmap='gray')
    axes[4].set_title(f'3rd Component\n{explained_variance[2]:.2%} variance')
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    return fig


def process_and_visualize_image(image_path):
    """Process an image through all computer vision techniques and visualize the results"""
    try:
        img = load_image(image_path)
        print(f"Processing image: {image_path}")
        
        # Get color spaces
        spaces = to_color_spaces(img)
        gray = spaces['gray']
        
        # Create subplots for visualization
        plt.figure(figsize=(16, 12))
        plt.suptitle(f"Computer Vision Techniques - {Path(image_path).name}", fontsize=16)
        
        # 1. Color Spaces
        fig1 = display_color_spaces(img)
        plt.figure(fig1.number)
        plt.suptitle("1. Image Formation - Color Spaces", fontsize=14)
        plt.show()
        
        # 2. Image Filtering
        fig2 = display_filters(gray)
        plt.figure(fig2.number)
        plt.suptitle("2. Image Filtering", fontsize=14)
        plt.show()
        
        # 3. Edge Detection
        fig3 = display_edges(gray)
        plt.figure(fig3.number)
        plt.suptitle("3. Edge Detection", fontsize=14)
        plt.show()
        
        # 4. Feature Extraction (removed Binary & Morphology)
        fig5 = display_features(img)
        plt.figure(fig5.number)
        plt.suptitle("4. Feature Extraction & Corner Detection", fontsize=14)
        plt.show()
        
        # 5. Segmentation & Model Fitting (updated numbering)
        fig6 = display_segmentation(img)
        plt.figure(fig6.number)
        plt.suptitle("5. Segmentation & Model Fitting", fontsize=14)
        plt.show()
        
        # 6. PCA Analysis (updated numbering)
        fig7 = display_pca_analysis(img)
        plt.figure(fig7.number)
        plt.suptitle("6. Principal Component Analysis", fontsize=14)
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return False

def choose_random_images_from_dataset(dataset_path, num_images=2):
    """Select random images from the dataset"""
    animal_classes = sorted([d for d in Path(dataset_path).iterdir() if d.is_dir()])
    
    if not animal_classes:
        return []
    

    selected_classes = random.sample(animal_classes, min(num_images, len(animal_classes)))
    
    image_paths = []
    for class_dir in selected_classes:
        image_files = list(itertools.chain.from_iterable(
            [glob.glob(str(class_dir / f"*.{ext}")) for ext in ["jpg", "jpeg", "png", "bmp"]]
        ))
        
        if image_files:
            image_paths.append(random.choice(image_files))
    
    return image_paths

def main():
    parser = argparse.ArgumentParser(description='Computer Vision Techniques Visualization')
    parser.add_argument('--image', help='Path to the image to process')
    parser.add_argument('--dataset', default='archive/animals/animals', help='Path to dataset for random image selection')
    parser.add_argument('--num_images', type=int, default=2, help='Number of random images to process from dataset')
    args = parser.parse_args()

    if args.image:
        process_and_visualize_image(args.image)
    else:
        image_paths = choose_random_images_from_dataset(args.dataset, args.num_images)
        
        if not image_paths:
            print(f"No images found in dataset: {args.dataset}")
            return
        
        for img_path in image_paths:
            print(f"\nProcessing random image: {img_path}")
            process_and_visualize_image(img_path)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        dataset_path = "archive/animals/animals"
        if os.path.exists(dataset_path):
            print(f"Selecting random images from: {dataset_path}")
            main()
        else:
            print(f"Dataset not found at {dataset_path}. Please specify path with --dataset.")
            main()
    else:
        main()
