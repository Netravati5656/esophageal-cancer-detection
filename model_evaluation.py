"""
Model Evaluation and Performance Analysis
Comprehensive evaluation metrics for esophageal adenocarcinoma detection
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        self.results = {}
        
    def evaluate_model(self, model, test_path):
        """Evaluate model using test directory"""
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            test_path,
            target_size=(224, 224),
            batch_size=32,
            class_mode='binary',
            shuffle=False
        )
        
        predictions = model.predict(test_generator)
        predicted_classes = (predictions > 0.5).astype(int).flatten()
        test_labels = test_generator.classes
        
        accuracy = accuracy_score(test_labels, predicted_classes)
        precision = precision_score(test_labels, predicted_classes, zero_division=0)
        recall = recall_score(test_labels, predicted_classes, zero_division=0)
        f1 = f1_score(test_labels, predicted_classes, zero_division=0)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        print(f"\nTest Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        return results
    
    def comprehensive_evaluation(self, y_true, y_pred, y_pred_proba=None, model_name="Transfer Learning"):
        """Perform comprehensive model evaluation"""
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        # Store results
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        # AUC if probabilities available
        if y_pred_proba is not None:
            auc = roc_auc_score(y_true, y_pred_proba[:, 1])
            self.results[model_name]['auc'] = auc
        
        # Print results
        print(f"\n{model_name} Performance Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        if y_pred_proba is not None:
            print(f"AUC-ROC: {auc:.4f}")
        
        return self.results[model_name]
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=['Normal', 'Adenocarcinoma']):
        """Plot detailed confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.title('Confusion Matrix - Esophageal Adenocarcinoma Detection', fontsize=16)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add performance metrics as text
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        
        plt.figtext(0.02, 0.02, f'Accuracy: {accuracy:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f}',
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        plt.savefig('detailed_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_names=None):
        """Plot ROC curve for model comparison"""
        
        plt.figure(figsize=(10, 8))
        
        if model_names is None:
            model_names = ['Transfer Learning Model']
            y_pred_proba = [y_pred_proba]
        
        for i, (proba, name) in enumerate(zip(y_pred_proba, model_names)):
            fpr, tpr, _ = roc_curve(y_true, proba[:, 1])
            auc = roc_auc_score(y_true, proba[:, 1])
            
            plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Esophageal Adenocarcinoma Detection', fontsize=16)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba):
        """Plot precision-recall curve"""
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, linewidth=2, color='blue')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve - Esophageal Adenocarcinoma Detection', fontsize=16)
        plt.grid(True, alpha=0.3)
        
        # Add average precision score
        avg_precision = np.mean(precision)
        plt.figtext(0.02, 0.02, f'Average Precision: {avg_precision:.3f}',
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        plt.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def clinical_performance_analysis(self, y_true, y_pred, clinical_data=None):
        """Analyze performance from clinical perspective"""
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Clinical metrics
        sensitivity = tp / (tp + fn)  # True Positive Rate
        specificity = tn / (tn + fp)  # True Negative Rate
        ppv = tp / (tp + fp)  # Positive Predictive Value
        npv = tn / (tn + fn)  # Negative Predictive Value
        
        clinical_metrics = {
            'Sensitivity (Recall)': sensitivity,
            'Specificity': specificity,
            'Positive Predictive Value': ppv,
            'Negative Predictive Value': npv,
            'True Positives': tp,
            'True Negatives': tn,
            'False Positives': fp,
            'False Negatives': fn
        }
        
        print("\nClinical Performance Analysis:")
        print("=" * 40)
        for metric, value in clinical_metrics.items():
            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")
        
        # Clinical interpretation
        print("\nClinical Interpretation:")
        if sensitivity >= 0.9:
            print("✓ Excellent sensitivity - Low risk of missing cancer cases")
        elif sensitivity >= 0.8:
            print("⚠ Good sensitivity - Acceptable for screening")
        else:
            print("⚠ Low sensitivity - May miss cancer cases")
            
        if specificity >= 0.9:
            print("✓ Excellent specificity - Low false positive rate")
        elif specificity >= 0.8:
            print("⚠ Good specificity - Acceptable false positive rate")
        else:
            print("⚠ Low specificity - High false positive rate")
        
        return clinical_metrics
    
    def compare_models(self, results_dict):
        """Compare multiple model performances"""
        
        df = pd.DataFrame(results_dict).T
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        titles = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i//2, i%2]
            if metric in df.columns:
                df[metric].plot(kind='bar', ax=ax, color='skyblue')
                ax.set_title(f'{title} Comparison')
                ax.set_ylabel(title)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print comparison table
        print("\nModel Performance Comparison:")
        print("=" * 50)
        print(df.round(4))
        
        return df
    
    def save_evaluation_report(self, model_name, metrics, save_path="evaluation_report.txt"):
        """Save comprehensive evaluation report"""
        
        with open(save_path, 'w') as f:
            f.write(f"Model Evaluation Report: {model_name}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Performance Metrics:\n")
            for metric, value in metrics.items():
                f.write(f"{metric.capitalize()}: {value:.4f}\n")
            
            f.write("\nGenerated by ModelEvaluator\n")
        
        print(f"Evaluation report saved to {save_path}")
    
    def get_best_model(self):
        """Return the best performing model based on F1-score"""
        
        if not self.results:
            return None
            
        best_model = max(self.results.items(), key=lambda x: x[1].get('f1_score', 0))
        return best_model[0], best_model[1]
    
    def generate_classification_report(self, y_true, y_pred, class_names=['Normal', 'Adenocarcinoma']):
        """Generate detailed classification report"""
        
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        
        # Convert to DataFrame for better visualization
        df_report = pd.DataFrame(report).transpose()
        
        print("\nDetailed Classification Report:")
        print("=" * 50)
        print(df_report.round(4))
        
        return df_report

def demonstrate_evaluation():
    """Demonstrate evaluation capabilities with sample data"""
    
    # Create sample predictions for demonstration
    np.random.seed(42)
    n_samples = 200
    
    # Simulate realistic medical detection scenario
    y_true = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])  # 30% positive cases
    
    # Simulate model predictions with some accuracy
    y_pred_proba = np.random.rand(n_samples, 2)
    y_pred_proba[:, 1] = y_true * 0.8 + np.random.rand(n_samples) * 0.4  # Add some noise
    y_pred_proba[:, 0] = 1 - y_pred_proba[:, 1]
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Perform comprehensive evaluation
    results = evaluator.comprehensive_evaluation(y_true, y_pred, y_pred_proba)
    
    # Generate visualizations
    evaluator.plot_confusion_matrix(y_true, y_pred)
    evaluator.plot_roc_curve(y_true, y_pred_proba)
    evaluator.plot_precision_recall_curve(y_true, y_pred_proba)
    
    # Clinical analysis
    clinical_metrics = evaluator.clinical_performance_analysis(y_true, y_pred)
    
    # Classification report
    report = evaluator.generate_classification_report(y_true, y_pred)
    
    print("\nEvaluation complete! Check generated plots for detailed analysis.")

if __name__ == "__main__":
    demonstrate_evaluation()