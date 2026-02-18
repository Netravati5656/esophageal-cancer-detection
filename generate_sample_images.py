"""
Generate sample medical images for testing the esophageal cancer detection system
"""

import numpy as np
import cv2
import os
from pathlib import Path

def generate_sample_medical_image(size=(224, 224), image_type='normal'):
    """Generate synthetic medical images for testing"""
    
    # Create base image with medical-like texture
    image = np.random.normal(0.3, 0.1, (*size, 3))
    
    if image_type == 'adenocarcinoma':
        # Add cancer-like features (irregular patterns, higher contrast areas)
        center_x, center_y = size[0]//2, size[1]//2
        
        # Add irregular bright spots (simulating abnormal tissue)
        for _ in range(3):
            x = np.random.randint(50, size[0]-50)
            y = np.random.randint(50, size[1]-50)
            radius = np.random.randint(15, 30)
            cv2.circle(image, (x, y), radius, (0.8, 0.7, 0.6), -1)
        
        # Add texture variations
        noise = np.random.normal(0, 0.2, (*size, 3))
        image += noise
        
    else:  # normal tissue
        # Add normal tissue patterns (more uniform, smoother)
        # Add some gentle gradients
        x, y = np.meshgrid(np.linspace(0, 1, size[0]), np.linspace(0, 1, size[1]))
        gradient = 0.1 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        image[:, :, 0] += gradient
        image[:, :, 1] += gradient * 0.8
        image[:, :, 2] += gradient * 0.6
    
    # Normalize to [0, 1] range
    image = np.clip(image, 0, 1)
    
    # Convert to uint8
    image = (image * 255).astype(np.uint8)
    
    return image

def populate_dataset_folders():
    """Generate sample images for all dataset folders"""
    
    base_dir = "esophageal_dataset"
    
    # Define number of images per category
    train_samples = 50
    val_samples = 15
    test_samples = 10
    
    folders = {
        'train': train_samples,
        'validation': val_samples,
        'test': test_samples
    }
    
    for split, num_samples in folders.items():
        for class_name in ['adenocarcinoma', 'normal']:
            folder_path = os.path.join(base_dir, split, class_name)
            
            for i in range(num_samples):
                # Generate image
                image = generate_sample_medical_image(image_type=class_name)
                
                # Save image
                filename = f"{class_name}_{i:03d}.jpg"
                filepath = os.path.join(folder_path, filename)
                cv2.imwrite(filepath, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            print(f"Generated {num_samples} {class_name} images in {split} set")

if __name__ == "__main__":
    populate_dataset_folders()
    print("Sample medical images generated successfully!")