import numpy as np
import cv2
import pickle  # For loading the saved models
import json
import os
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model

# --- 1. Setup CNN model ---
base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
cnn_model = Model(inputs=base_model.input, outputs=base_model.output)

# --- 2. Feature extractor for satellite images ---
def extract_satellite_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    features = cnn_model.predict(img, verbose=0)
    return features.flatten()

# --- 3. Feature extractor for masks ---
def extract_mask_features(mask_path):
    mask = cv2.imread(mask_path, 0)  # Grayscale
    mask = cv2.resize(mask, (224, 224))
    mask = (mask > 128).astype(np.uint8)

    area = np.sum(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        perimeter = cv2.arcLength(contours[0], True)
        compactness = (perimeter ** 2) / (area + 1e-6)
    else:
        perimeter = 0
        compactness = 0

    return np.array([area, perimeter, compactness])

# --- 4. Load pre-trained KMeans and scaler ---
with open("Scaler.pkl","rb") as f:
    scaler = pickle.load(f)  # Make sure this path is correct
with open("K_Means.pkl","rb") as f:
    kmeans = pickle.load(f)  # Make sure this path is correct
with open("cluster_label_map.json",'r') as f:
    cluster_label_map = json.load(f)

def get_mask_path(image_path, base_path='./archive/Bijie-landslide-dataset/'):
    img_name = os.path.basename(image_path)
    mask_path = base_path + "landslide/mask/" + img_name

    if os.path.exists(mask_path):
        return mask_path
    else:
        return None

# --- 5. Single image and mask prediction ---
def predict_cluster(image_path):
    # Extract features from the satellite image and mask
    mask_path = get_mask_path(image_path)

    sat_feat = extract_satellite_features(image_path)
    mask_feat = extract_mask_features(mask_path)
    
    # Combine the features
    combined_feat = np.concatenate((sat_feat, mask_feat))
    
    # Scale the combined features using the previously fitted scaler
    combined_feat_scaled = scaler.transform([combined_feat])
    
    # Predict the cluster using the loaded KMeans model
    predicted_cluster = kmeans.predict(combined_feat_scaled)[0]
    
    return cluster_label_map[str(predicted_cluster)]
