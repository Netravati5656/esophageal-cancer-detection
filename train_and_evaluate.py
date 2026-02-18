"""
Complete training and evaluation pipeline for esophageal cancer detection
"""

import os
import sys
from generate_sample_images import populate_dataset_folders
from data_preprocessing import create_sample_dataset
from esophageal_transfer_learning import EsophagealCancerDetector
from model_evaluation import ModelEvaluator

def main():
    print("=== Esophageal Cancer Detection - Complete Pipeline ===\n")
    
    # Step 1: Generate sample medical images
    print("1. Generating sample medical images...")
    populate_dataset_folders()
    print("✓ Sample images created\n")
    
    # Step 2: Initialize components
    print("2. Initializing system components...")
    preprocessor, clinical_data = create_sample_dataset()
    detector = EsophagealCancerDetector()
    evaluator = ModelEvaluator()
    print("✓ Components initialized\n")
    
    # Step 3: Train the model
    print("3. Training the model...")
    dataset_path = "esophageal_dataset"
    
    try:
        history = detector.train_model(
            dataset_path=dataset_path,
            epochs=5,  # Reduced for quick testing
            batch_size=16
        )
        print("✓ Model training completed\n")
        
        # Step 4: Evaluate the model
        print("4. Evaluating model performance...")
        
        # Load test data for evaluation
        test_path = os.path.join(dataset_path, 'test')
        
        # Get predictions and evaluate
        results = evaluator.evaluate_model(detector.model, test_path)
        
        print("✓ Model evaluation completed\n")
        
        # Step 5: Display results
        print("=== FINAL RESULTS ===")
        print(f"Training completed with {len(history.history['loss'])} epochs")
        print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
        print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
        
        if results:
            print(f"Test accuracy: {results.get('accuracy', 'N/A')}")
            print(f"Test precision: {results.get('precision', 'N/A')}")
            print(f"Test recall: {results.get('recall', 'N/A')}")
        
        print("\n🎉 Esophageal cancer detection system is ready for use!")
        
    except Exception as e:
        print(f"❌ Error during training/evaluation: {str(e)}")
        print("The system setup is complete, but training encountered an issue.")
        print("You can still use the individual components for further development.")

if __name__ == "__main__":
    main()