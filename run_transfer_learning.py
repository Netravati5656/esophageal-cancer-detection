"""
Execute Transfer Learning for Esophageal Adenocarcinoma Detection
"""

import os
import sys
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

def create_model():
    """Create transfer learning model"""
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(2, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model():
    """Train the model with your dataset"""
    print("🏥 Esophageal Adenocarcinoma Transfer Learning")
    print("=" * 50)
    
    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        'esophageal_dataset/train',
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical'
    )
    
    val_generator = val_datagen.flow_from_directory(
        'esophageal_dataset/validation',
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical'
    )
    
    # Create and train model
    model = create_model()
    print(f"✓ Model created with {model.count_params():,} parameters")
    
    history = model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        verbose=1
    )
    
    # Save model
    model.save('esophageal_model.h5')
    print("✓ Model saved as 'esophageal_model.h5'")
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.show()
    
    print("✓ Training complete! Results saved as 'training_results.png'")

if __name__ == "__main__":
    train_model()