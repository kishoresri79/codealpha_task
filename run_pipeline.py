"""
Complete Emotion Recognition from Speech Pipeline
This script demonstrates the end-to-end workflow for building emotion recognition models
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add source to path
sys.path.insert(0, os.path.abspath('.'))

from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.emotion_models import EmotionRecognitionModel
from src.training.trainer import ModelTrainer
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import (
    load_config, save_config, get_emotion_label, get_emotion_name,
    normalize_array, split_data
)


def main():
    """
    Main pipeline execution
    """
    
    print("=" * 80)
    print("EMOTION RECOGNITION FROM SPEECH - COMPLETE PIPELINE")
    print("=" * 80)
    
    # ========================================================================
    # 1. CONFIGURATION
    # ========================================================================
    print("\n[1] Loading Configuration...")
    
    config = {
        'model_type': 'lstm',  # Options: 'cnn', 'lstm', 'gru', 'cnn_lstm'
        'sample_rate': 22050,
        'n_mfcc': 13,
        'n_mels': 128,
        'n_fft': 2048,
        'hop_length': 512,
        'num_classes': 8,
        'batch_size': 32,
        'epochs': 50,
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'augmentation': True,
        'emotion_labels': [
            'neutral', 'calm', 'happy', 'sad',
            'angry', 'fearful', 'disgust', 'surprised'
        ],
        'data_dir': 'data/raw',
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs',
        'results_dir': 'results'
    }
    
    print(f"✓ Configuration loaded: {config['model_type'].upper()} model")
    print(f"✓ Emotions: {', '.join(config['emotion_labels'])}")
    
    # ========================================================================
    # 2. INITIALIZE COMPONENTS
    # ========================================================================
    print("\n[2] Initializing Components...")
    
    # Audio processor
    audio_processor = AudioProcessor(
        sample_rate=config['sample_rate'],
        mono=True
    )
    print("✓ Audio Processor initialized")
    
    # Feature extractor
    feature_extractor = FeatureExtractor(
        sample_rate=config['sample_rate'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length']
    )
    print("✓ Feature Extractor initialized")
    
    # ========================================================================
    # 3. FEATURE EXTRACTION (Example with dummy data)
    # ========================================================================
    print("\n[3] Feature Extraction & Data Preparation...")
    
    # For demonstration, create synthetic data
    # In production, load real audio files from data directory
    n_samples = 100
    features_list = []
    labels_list = []
    
    print("✓ Creating synthetic dataset for demonstration...")
    
    for label in range(config['num_classes']):
        for i in range(n_samples // config['num_classes']):
            # Create synthetic audio features
            # MFCC features
            mfcc = np.random.randn(config['n_mfcc'], 100)
            
            # Statistical features
            mfcc_stats = np.concatenate([
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.min(mfcc, axis=1),
                np.max(mfcc, axis=1)
            ])
            
            features_list.append(mfcc_stats)
            labels_list.append(label)
    
    features = np.array(features_list)
    labels = np.array(labels_list)
    
    print(f"✓ Features shape: {features.shape}")
    print(f"✓ Labels shape: {labels.shape}")
    
    # ========================================================================
    # 4. DATA NORMALIZATION & SPLITTING
    # ========================================================================
    print("\n[4] Data Normalization & Splitting...")
    
    # Normalize features
    features = normalize_array(features, axis=0)
    
    # Convert labels to one-hot encoding
    labels_onehot = np.eye(config['num_classes'])[labels]
    
    # Split data
    train_features, val_features, test_features, train_labels, val_labels, test_labels = split_data(
        list(features),
        list(labels_onehot),
        split_ratio=(0.7, 0.15, 0.15),
        random_state=42
    )
    
    train_features = np.array(train_features)
    val_features = np.array(val_features)
    test_features = np.array(test_features)
    train_labels = np.array(train_labels)
    val_labels = np.array(val_labels)
    test_labels = np.array(test_labels)
    
    print(f"✓ Train set: {train_features.shape}")
    print(f"✓ Val set: {val_features.shape}")
    print(f"✓ Test set: {test_features.shape}")
    
    # ========================================================================
    # 5. MODEL CREATION
    # ========================================================================
    print("\n[5] Building Model...")
    
    # Prepare input shape based on model type
    if config['model_type'] == 'cnn':
        # Reshape for CNN
        input_shape = (train_features.shape[1], 1, 1)
        train_features = train_features.reshape(train_features.shape[0], train_features.shape[1], 1, 1)
        val_features = val_features.reshape(val_features.shape[0], val_features.shape[1], 1, 1)
        test_features = test_features.reshape(test_features.shape[0], test_features.shape[1], 1, 1)
    elif config['model_type'] in ['lstm', 'gru']:
        # Reshape for LSTM/GRU - create sequence of 10 timesteps
        n_features = train_features.shape[1]
        seq_len = 10
        feature_dim = max(1, n_features // seq_len)
        input_shape = (seq_len, feature_dim)
        
        # Pad features if needed
        target_size = seq_len * feature_dim
        if n_features < target_size:
            train_features = np.pad(train_features, ((0, 0), (0, target_size - n_features)), mode='constant')
            val_features = np.pad(val_features, ((0, 0), (0, target_size - n_features)), mode='constant')
            test_features = np.pad(test_features, ((0, 0), (0, target_size - n_features)), mode='constant')
        
        train_features = train_features[:, :target_size].reshape(train_features.shape[0], seq_len, feature_dim)
        val_features = val_features[:, :target_size].reshape(val_features.shape[0], seq_len, feature_dim)
        test_features = test_features[:, :target_size].reshape(test_features.shape[0], seq_len, feature_dim)
    else:
        input_shape = train_features.shape[1:]
    
    # Create model
    model = EmotionRecognitionModel.create(
        model_type=config['model_type'],
        input_shape=input_shape,
        num_classes=config['num_classes'],
        dropout_rate=config['dropout_rate'],
        learning_rate=config['learning_rate']
    )
    
    print(f"✓ {config['model_type'].upper()} model created")
    print(f"✓ Input shape: {input_shape}")
    print(f"✓ Total parameters: {model.count_params():,}")
    
    # ========================================================================
    # 6. MODEL TRAINING
    # ========================================================================
    print("\n[6] Training Model...")
    
    trainer = ModelTrainer(
        model=model,
        model_name=f"emotion_{config['model_type']}",
        checkpoint_dir=config['checkpoint_dir'],
        log_dir=config['log_dir']
    )
    
    history = trainer.train(
        X_train=train_features,
        y_train=train_labels,
        X_val=val_features,
        y_val=val_labels,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        verbose=1
    )
    
    print("✓ Model training completed")
    
    # Save model and config
    model_path = trainer.save_model()
    config_path = trainer.save_training_config(config)
    
    print(f"✓ Model saved to: {model_path}")
    print(f"✓ Config saved to: {config_path}")
    
    # ========================================================================
    # 7. MODEL EVALUATION
    # ========================================================================
    print("\n[7] Model Evaluation...")
    
    evaluator = Evaluator()
    
    # Test set evaluation
    test_results = evaluator.evaluate_model(
        model,
        test_features,
        test_labels,
        emotion_labels=config['emotion_labels']
    )
    
    print("\n--- Test Set Metrics ---")
    for metric, value in test_results['metrics'].items():
        print(f"✓ {metric.capitalize()}: {value:.4f}")
    
    # ========================================================================
    # 8. VISUALIZATION
    # ========================================================================
    print("\n[8] Generating Visualizations...")
    
    os.makedirs(config['results_dir'], exist_ok=True)
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history['accuracy'], label='Train Accuracy')
    axes[0].plot(history['val_accuracy'], label='Val Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history['loss'], label='Train Loss')
    axes[1].plot(history['val_loss'], label='Val Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f"{config['results_dir']}/training_history.png", dpi=300, bbox_inches='tight')
    print("✓ Training history plot saved")
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(
        test_results['true_labels'],
        test_results['predictions'],
        emotion_labels=config['emotion_labels'],
        save_path=f"{config['results_dir']}/confusion_matrix.png"
    )
    print("✓ Confusion matrix plot saved")
    
    # Plot per-class metrics
    evaluator.plot_per_class_metrics(
        test_results['true_labels'],
        test_results['predictions'],
        emotion_labels=config['emotion_labels'],
        save_path=f"{config['results_dir']}/per_class_metrics.png"
    )
    print("✓ Per-class metrics plot saved")
    
    # ========================================================================
    # 9. SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION COMPLETE")
    print("=" * 80)
    print(f"\nModel Performance on Test Set:")
    print(f"  - Accuracy:  {test_results['metrics']['accuracy']:.4f}")
    print(f"  - Precision: {test_results['metrics']['precision']:.4f}")
    print(f"  - Recall:    {test_results['metrics']['recall']:.4f}")
    print(f"  - F1-Score:  {test_results['metrics']['f1_score']:.4f}")
    
    print(f"\nArtifacts saved to:")
    print(f"  - Model:             {model_path}")
    print(f"  - Config:            {config_path}")
    print(f"  - Visualizations:    {config['results_dir']}/")
    
    return model, trainer, evaluator, test_results


if __name__ == '__main__':
    model, trainer, evaluator, results = main()
