"""
Data Preprocessing for Esophageal Adenocarcinoma Detection
Handles medical image preprocessing and dataset preparation
"""

import pandas as pd
import numpy as np
import cv2
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path

class MedicalImagePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.label_encoder = LabelEncoder()
        
    def load_clinical_data(self, csv_path):
        """Load and preprocess clinical data"""
        df = pd.read_csv(r"C:\Users\Tejashwini\Documents\mini project\Esophageal_Dataset.csv")
        
        # Focus on esophageal adenocarcinoma cases
        adenocarcinoma_df = df[df['primary_pathology_histological_type'].str.contains(
            'Adenocarcinoma', na=False)]
        
        # Extract relevant features
        features = [
            'gender', 'primary_pathology_age_at_initial_pathologic_diagnosis', 
            'primary_pathology_neoplasm_histologic_grade',
            'stage_event_clinical_stage', 'vital_status',
            'primary_pathology_esophageal_tumor_cental_location'
        ]
        
        processed_df = adenocarcinoma_df[features].copy()
        
        # Create binary classification target
        processed_df['cancer_present'] = (processed_df['vital_status'] == 'Dead').astype(int)
        
        return processed_df
    
    def preprocess_image(self, image_path):
        """Preprocess medical images for model input"""
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        image = cv2.resize(image, self.target_size)
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        # Apply medical image specific preprocessing
        image = self.enhance_contrast(image)
        image = self.reduce_noise(image)
        
        return image
    
    def enhance_contrast(self, image):
        """Enhance contrast for better feature visibility"""
        # Convert to LAB color space
        lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return enhanced.astype(np.float32) / 255.0
    
    def reduce_noise(self, image):
        """Reduce noise while preserving important features"""
        # Apply bilateral filter
        denoised = cv2.bilateralFilter(
            (image * 255).astype(np.uint8), 9, 75, 75)
        return denoised.astype(np.float32) / 255.0
    
    def create_dataset_structure(self, base_dir):
        """Create directory structure for organized dataset"""
        
        directories = [
            'train/adenocarcinoma',
            'train/normal',
            'validation/adenocarcinoma', 
            'validation/normal',
            'test/adenocarcinoma',
            'test/normal'
        ]
        
        for directory in directories:
            Path(os.path.join(base_dir, directory)).mkdir(parents=True, exist_ok=True)
        
        print("Dataset directory structure created successfully!")
    
    def augment_medical_images(self, image):
        """Apply medical-specific data augmentation"""
        augmented_images = []
        
        # Original image
        augmented_images.append(image)
        
        # Rotation (small angles to preserve medical context)
        for angle in [-5, 5]:
            rotated = self.rotate_image(image, angle)
            augmented_images.append(rotated)
        
        # Brightness adjustment
        for factor in [0.9, 1.1]:
            brightened = np.clip(image * factor, 0, 1)
            augmented_images.append(brightened)
        
        # Horizontal flip (if anatomically appropriate)
        flipped = cv2.flip(image, 1)
        augmented_images.append(flipped)
        
        return augmented_images
    
    def rotate_image(self, image, angle):
        """Rotate image by specified angle"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        return rotated
    
    def extract_roi(self, image, roi_coords=None):
        """Extract region of interest from medical image"""
        if roi_coords is None:
            # Default to center region
            h, w = image.shape[:2]
            roi_coords = (w//4, h//4, 3*w//4, 3*h//4)
        
        x1, y1, x2, y2 = roi_coords
        roi = image[y1:y2, x1:x2]
        
        # Resize ROI to target size
        roi_resized = cv2.resize(roi, self.target_size)
        
        return roi_resized
    
    def analyze_image_quality(self, image):
        """Analyze medical image quality metrics"""
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # Calculate metrics
        metrics = {
            'mean_intensity': np.mean(gray),
            'std_intensity': np.std(gray),
            'contrast': np.std(gray) / np.mean(gray) if np.mean(gray) > 0 else 0,
            'sharpness': cv2.Laplacian(gray, cv2.CV_64F).var()
        }
        
        return metrics

def create_sample_dataset():
    """Create sample dataset structure and preprocessing pipeline"""
    
    # Initialize preprocessor
    preprocessor = MedicalImagePreprocessor()
    
    # Create dataset structure
    base_dir = "esophageal_dataset"
    preprocessor.create_dataset_structure(base_dir)
    
    # Load clinical data
    clinical_data = preprocessor.load_clinical_data("Esophageal_Dataset.csv")
    
    print(f"Processed clinical data: {len(clinical_data)} samples")
    print(f"Cancer cases: {clinical_data['cancer_present'].sum()}")
    print(f"Normal cases: {len(clinical_data) - clinical_data['cancer_present'].sum()}")
    
    # Display sample statistics
    print("\nClinical Data Summary:")
    print(clinical_data.describe())
    
    return preprocessor, clinical_data

if __name__ == "__main__":
    preprocessor, data = create_sample_dataset()
    print("\nData preprocessing pipeline ready for esophageal adenocarcinoma detection!")