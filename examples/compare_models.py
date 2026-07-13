"""
Example script: Compare different model architectures
This script demonstrates how to:
1. Train multiple model types (CNN, LSTM, GRU, CNN-LSTM)
2. Compare their performance
3. Visualize results
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath('.'))

from src.models.emotion_models import EmotionRecognitionModel
from src.training.trainer import ModelTrainer
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import normalize_array


def generate_synthetic_data(n_samples: int = 500, n_features: int = 52,
                          n_mels: int = 128, time_steps: int = 44,
                          n_classes: int = 8):
    """Generate synthetic data for demonstration."""
    
    # For CNN: (n_samples, n_mels, time_steps, 1)
    cnn_data = np.random.randn(n_samples, n_mels, time_steps, 1).astype('float32')
    
    # For LSTM/GRU: (n_samples, time_steps, n_features)
    rnn_data = np.random.randn(n_samples, time_steps, 13).astype('float32')
    
    # Labels: one-hot encoded
    labels = np.eye(n_classes)[np.random.randint(0, n_classes, n_samples)]
    
    return {
        'cnn': cnn_data,
        'lstm': rnn_data,
        'gru': rnn_data,
        'cnn_lstm': np.random.randn(n_samples, 10, n_mels, time_steps, 1).astype('float32')
    }, labels


def train_and_evaluate_model(model_type: str, X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray,
                            X_test: np.ndarray, y_test: np.ndarray,
                            epochs: int = 20) -> dict:
    """
    Train a single model and evaluate it.
    
    Args:
        model_type: 'cnn', 'lstm', 'gru', or 'cnn_lstm'
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        epochs: Number of training epochs
        
    Returns:
        Dictionary with results
    """
    
    print(f"\n{'=' * 70}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'=' * 70}")
    
    # Determine input shape
    input_shapes = {
        'cnn': (128, 44, 1),
        'lstm': (44, 13),
        'gru': (44, 13),
        'cnn_lstm': (10, 128, 44, 1)
    }
    
    input_shape = input_shapes.get(model_type)
    
    # Create model
    print(f"\nBuilding {model_type.upper()} model...")
    model = EmotionRecognitionModel.create(
        model_type=model_type,
        input_shape=input_shape,
        num_classes=8,
        dropout_rate=0.3,
        learning_rate=0.001
    )
    
    print(f"Model parameters: {model.count_params():,}")
    
    # Train model
    print(f"\nTraining...")
    trainer = ModelTrainer(model, model_name=f"comparison_{model_type}")
    
    start_time = time.time()
    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        batch_size=32,
        verbose=0
    )
    training_time = time.time() - start_time
    
    # Evaluate
    print(f"Evaluating...")
    evaluator = Evaluator()
    results = evaluator.evaluate_model(model, X_test, y_test)
    
    return {
        'model_type': model_type,
        'model': model,
        'history': history,
        'metrics': results['metrics'],
        'training_time': training_time,
        'parameters': model.count_params(),
        'history_dict': history if isinstance(history, dict) else history.history
    }


def compare_models(X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray,
                  epochs: int = 20) -> list:
    """
    Train and compare all model types.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        epochs: Number of epochs
        
    Returns:
        List of results for each model
    """
    
    model_types = ['cnn', 'lstm', 'gru']  # 'cnn_lstm' requires different data shape
    results = []
    
    for model_type in model_types:
        try:
            result = train_and_evaluate_model(
                model_type, X_train, y_train,
                X_val, y_val, X_test, y_test,
                epochs=epochs
            )
            results.append(result)
        except Exception as e:
            print(f"Error training {model_type}: {str(e)}")
    
    return results


def plot_comparison(results: list, save_dir: str = 'results') -> None:
    """Plot comparison of model performance."""
    
    os.makedirs(save_dir, exist_ok=True)
    
    model_types = [r['model_type'] for r in results]
    accuracies = [r['metrics']['accuracy'] for r in results]
    precisions = [r['metrics']['precision'] for r in results]
    recalls = [r['metrics']['recall'] for r in results]
    f1_scores = [r['metrics']['f1_score'] for r in results]
    training_times = [r['training_time'] for r in results]
    parameters = [r['parameters'] / 1e6 for r in results]  # Convert to millions
    
    # ========================================================================
    # Plot 1: Accuracy Comparison
    # ========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Metrics
    ax = axes[0, 0]
    x = np.arange(len(model_types))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
    ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
    ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
    ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Model Type')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in model_types])
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    # ========================================================================
    # Plot 2: Training Time Comparison
    # ========================================================================
    ax = axes[0, 1]
    ax.bar([m.upper() for m in model_types], training_times, color='coral', alpha=0.8)
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Training Time Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # Plot 3: Model Size Comparison
    # ========================================================================
    ax = axes[1, 0]
    ax.bar([m.upper() for m in model_types], parameters, color='lightblue', alpha=0.8)
    ax.set_ylabel('Parameters (Millions)')
    ax.set_title('Model Size Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # Plot 4: Efficiency (Accuracy vs Training Time)
    # ========================================================================
    ax = axes[1, 1]
    for i, model_type in enumerate(model_types):
        ax.scatter(training_times[i], accuracies[i], s=200, alpha=0.6, label=model_type.upper())
        ax.annotate(model_type.upper(), (training_times[i], accuracies[i]),
                   xytext=(5, 5), textcoords='offset points', fontsize=10)
    
    ax.set_xlabel('Training Time (seconds)')
    ax.set_ylabel('Accuracy')
    ax.set_title('Efficiency: Accuracy vs Training Time')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved to {save_dir}/model_comparison.png")
    
    # ========================================================================
    # Plot 5: Training Curves
    # ========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    for result in results:
        history = result['history_dict']
        if 'accuracy' in history and 'val_accuracy' in history:
            axes[0].plot(history['accuracy'], label=f"{result['model_type'].upper()} Train", alpha=0.7)
            axes[0].plot(history['val_accuracy'], label=f"{result['model_type'].upper()} Val", alpha=0.7, linestyle='--')
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training Accuracy Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    for result in results:
        history = result['history_dict']
        if 'loss' in history:
            axes[1].plot(history['loss'], label=f"{result['model_type'].upper()} Train", alpha=0.7)
            axes[1].plot(history['val_loss'], label=f"{result['model_type'].upper()} Val", alpha=0.7, linestyle='--')
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/training_curves.png', dpi=300, bbox_inches='tight')
    print(f"✓ Training curves plot saved to {save_dir}/training_curves.png")


def print_comparison_summary(results: list) -> None:
    """Print comparison summary table."""
    
    print("\n" + "=" * 100)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 100)
    print(f"{'Model':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Time (s)':<10} {'Params':<15}")
    print("-" * 100)
    
    for result in results:
        model_type = result['model_type'].upper()
        accuracy = f"{result['metrics']['accuracy']:.4f}"
        precision = f"{result['metrics']['precision']:.4f}"
        recall = f"{result['metrics']['recall']:.4f}"
        f1_score = f"{result['metrics']['f1_score']:.4f}"
        training_time = f"{result['training_time']:.2f}"
        parameters = f"{result['parameters']:,}"
        
        print(f"{model_type:<10} {accuracy:<12} {precision:<12} {recall:<12} {f1_score:<12} {training_time:<10} {parameters:<15}")
    
    print("=" * 100)


def main():
    """Main comparison pipeline."""
    
    print("=" * 100)
    print("MODEL COMPARISON: CNN vs LSTM vs GRU")
    print("=" * 100)
    
    # ========================================================================
    # 1. GENERATE SYNTHETIC DATA
    # ========================================================================
    print("\n[1] Generating synthetic data for comparison...")
    
    data, labels = generate_synthetic_data(n_samples=500, n_classes=8)
    
    # Split data
    train_size = int(0.7 * len(labels))
    val_size = int(0.15 * len(labels))
    
    y_train = labels[:train_size]
    y_val = labels[train_size:train_size + val_size]
    y_test = labels[train_size + val_size:]
    
    print(f"✓ Train set: {y_train.shape}")
    print(f"✓ Val set:   {y_val.shape}")
    print(f"✓ Test set:  {y_test.shape}")
    
    # ========================================================================
    # 2. TRAIN AND EVALUATE MODELS
    # ========================================================================
    print("\n[2] Training and evaluating models...")
    
    # CNN
    X_train_cnn = data['cnn'][:train_size]
    X_val_cnn = data['cnn'][train_size:train_size + val_size]
    X_test_cnn = data['cnn'][train_size + val_size:]
    
    # LSTM/GRU
    X_train_rnn = data['lstm'][:train_size]
    X_val_rnn = data['lstm'][train_size:train_size + val_size]
    X_test_rnn = data['lstm'][train_size + val_size:]
    
    results = []
    
    # Train CNN
    result_cnn = train_and_evaluate_model(
        'cnn', X_train_cnn, y_train, X_val_cnn, y_val, X_test_cnn, y_test, epochs=10
    )
    results.append(result_cnn)
    
    # Train LSTM
    result_lstm = train_and_evaluate_model(
        'lstm', X_train_rnn, y_train, X_val_rnn, y_val, X_test_rnn, y_test, epochs=10
    )
    results.append(result_lstm)
    
    # Train GRU
    result_gru = train_and_evaluate_model(
        'gru', X_train_rnn, y_train, X_val_rnn, y_val, X_test_rnn, y_test, epochs=10
    )
    results.append(result_gru)
    
    # ========================================================================
    # 3. PRINT SUMMARY
    # ========================================================================
    print_comparison_summary(results)
    
    # ========================================================================
    # 4. VISUALIZE RESULTS
    # ========================================================================
    print("\n[3] Generating comparison visualizations...")
    plot_comparison(results, save_dir='results')
    
    print("\n" + "=" * 100)
    print("Comparison complete!")
    print("=" * 100)
    
    return results


if __name__ == '__main__':
    results = main()
