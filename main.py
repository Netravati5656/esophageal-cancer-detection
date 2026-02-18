"""
Main execution script for Esophageal Adenocarcinoma Detection Project
"""

from data_preprocessing import MedicalImagePreprocessor, create_sample_dataset
from esophageal_transfer_learning import EsophagealCancerDetector
from model_evaluation import ModelEvaluator

def main():
    print("Esophageal Adenocarcinoma Detection System")
    print("=" * 50)
    
    # Step 1: Data Preprocessing
    print("\n1. Data Preprocessing...")
    preprocessor, clinical_data = create_sample_dataset()
    
    # Step 2: Model Creation
    print("\n2. Creating Transfer Learning Model...")
    detector = EsophagealCancerDetector(model_name='resnet50')
    model = detector.create_transfer_model(num_classes=2)
    print(f"Model created with {model.count_params():,} parameters")
    
    # Step 3: Evaluation Setup
    print("\n3. Evaluation Framework Ready...")
    evaluator = ModelEvaluator()
    
    print("\nProject Setup Complete!")
    print("Next steps:")
    print("- Add medical images to dataset folders")
    print("- Train the model using detector.train_model()")
    print("- Evaluate performance using evaluator methods")

if __name__ == "__main__":
    main()