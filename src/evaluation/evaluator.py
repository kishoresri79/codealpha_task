"""
Evaluation metrics and utilities for emotion recognition
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple


class Evaluator:
    """Evaluate emotion recognition models."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                         emotion_labels: list = None) -> Dict:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels (or probabilities)
            emotion_labels: List of emotion names
            
        Returns:
            Dictionary of metrics
        """
        # Convert probabilities to labels if needed
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        return metrics
    
    @staticmethod
    def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Calculate confusion matrix."""
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray, 
                                  emotion_labels: list = None) -> str:
        """Get detailed classification report."""
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        
        return classification_report(y_true, y_pred, target_names=emotion_labels)
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                             emotion_labels: list = None, save_path: str = None) -> None:
        """Plot confusion matrix heatmap."""
        cm = Evaluator.get_confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=emotion_labels, yticklabels=emotion_labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_metrics(history: Dict, metrics: list = ['accuracy', 'loss'], 
                    save_path: str = None) -> None:
        """Plot training metrics."""
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        
        if len(metrics) == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metrics):
            if metric in history:
                axes[idx].plot(history[metric], label=f'Train {metric}')
                if f'val_{metric}' in history:
                    axes[idx].plot(history[f'val_{metric}'], label=f'Val {metric}')
                axes[idx].set_xlabel('Epoch')
                axes[idx].set_ylabel(metric.capitalize())
                axes[idx].set_title(f'{metric.capitalize()} over Epochs')
                axes[idx].legend()
                axes[idx].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                               emotion_labels: list = None, save_path: str = None) -> None:
        """Plot per-class precision, recall, and F1-score."""
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)
        
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Use only classes that are present in data
        n_classes = min(len(emotion_labels), len(precision), len(recall), len(f1))
        precision = precision[:n_classes]
        recall = recall[:n_classes]
        f1 = f1[:n_classes]
        emotion_labels = emotion_labels[:n_classes]
        
        x = np.arange(n_classes)
        width = 0.25
        
        plt.figure(figsize=(12, 6))
        plt.bar(x - width, precision, width, label='Precision')
        plt.bar(x, recall, width, label='Recall')
        plt.bar(x + width, f1, width, label='F1-Score')
        
        plt.xlabel('Emotion')
        plt.ylabel('Score')
        plt.title('Per-Class Performance Metrics')
        plt.xticks(x, emotion_labels, rotation=45)
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, 
                      emotion_labels: list = None) -> Dict:
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained Keras model
            X_test: Test features
            y_test: Test labels
            emotion_labels: List of emotion names
            
        Returns:
            Dictionary with evaluation results
        """
        # Predictions
        y_pred_proba = model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Convert y_test to labels if one-hot encoded
        if len(y_test.shape) > 1 and y_test.shape[1] > 1:
            y_test_labels = np.argmax(y_test, axis=1)
        else:
            y_test_labels = y_test
        
        # Calculate metrics
        metrics = Evaluator.calculate_metrics(y_test_labels, y_pred, emotion_labels)
        cm = Evaluator.get_confusion_matrix(y_test_labels, y_pred)
        
        return {
            'metrics': metrics,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'true_labels': y_test_labels
        }
