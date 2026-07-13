"""
Example script: Model inference and emotion prediction
This script demonstrates how to:
1. Load a trained model
2. Load an audio file
3. Extract features
4. Make emotion predictions
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath('.'))

from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.training.trainer import ModelTrainer
from src.utils.helpers import get_emotion_name, normalize_array


def predict_emotion(audio_path: str, model_path: str,
                   emotion_labels: list = None) -> dict:
    """
    Predict emotion from an audio file.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to trained model
        emotion_labels: List of emotion names
        
    Returns:
        Dictionary with prediction results
    """
    
    if emotion_labels is None:
        emotion_labels = [
            'neutral', 'calm', 'happy', 'sad',
            'angry', 'fearful', 'disgust', 'surprised'
        ]
    
    print(f"Loading model from: {model_path}")
    print(f"Processing audio: {audio_path}")
    print("=" * 70)
    
    # ========================================================================
    # 1. LOAD MODEL
    # ========================================================================
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return None
    
    model = ModelTrainer.load_model(model_path)
    print("✓ Model loaded successfully")
    
    # ========================================================================
    # 2. LOAD AND PROCESS AUDIO
    # ========================================================================
    processor = AudioProcessor(sample_rate=22050)
    extractor = FeatureExtractor(sample_rate=22050)
    
    audio, sr = processor.load_audio(audio_path)
    
    if audio is None:
        print(f"Failed to load audio: {audio_path}")
        return None
    
    print(f"✓ Audio loaded: {len(audio)} samples, {sr} Hz")
    
    # Preprocess
    audio = processor.normalize_audio(audio)
    audio = processor.trim_silence(audio)
    
    print(f"✓ Audio preprocessed: {len(audio)} samples (after trimming)")
    
    # ========================================================================
    # 3. EXTRACT FEATURES
    # ========================================================================
    # Extract MFCC
    mfcc = extractor.extract_mfcc(audio, n_mfcc=13)
    print(f"✓ MFCC extracted: {mfcc.shape}")
    
    # Get statistical features
    stats = extractor.get_statistical_features(mfcc)
    print(f"✓ Statistical features: {stats.shape}")
    
    # Prepare input for model
    # Reshape based on expected input
    features = stats.reshape(1, -1)  # (1, n_features)
    
    # Normalize (you would typically use training set statistics here)
    features = normalize_array(features, axis=0)
    
    # ========================================================================
    # 4. PREDICT EMOTION
    # ========================================================================
    print("\n[Predicting Emotion...]")
    
    probabilities = model.predict(features, verbose=0)
    predicted_label = np.argmax(probabilities[0])
    predicted_emotion = emotion_labels[predicted_label]
    confidence = probabilities[0][predicted_label]
    
    print("=" * 70)
    print(f"✓ Predicted Emotion: {predicted_emotion.upper()}")
    print(f"✓ Confidence: {confidence:.2%}")
    
    print("\nEmotion Probabilities:")
    sorted_indices = np.argsort(probabilities[0])[::-1]
    for idx in sorted_indices:
        emotion = emotion_labels[idx]
        prob = probabilities[0][idx]
        bar_length = int(prob * 40)
        bar = '█' * bar_length + '░' * (40 - bar_length)
        print(f"  {emotion:12s}: {prob:6.2%} {bar}")
    
    return {
        'audio_path': audio_path,
        'predicted_emotion': predicted_emotion,
        'predicted_label': predicted_label,
        'confidence': float(confidence),
        'probabilities': probabilities[0].tolist(),
        'emotion_labels': emotion_labels
    }


def batch_predict(audio_dir: str, model_path: str,
                  emotion_labels: list = None) -> list:
    """
    Predict emotions for all audio files in a directory.
    
    Args:
        audio_dir: Directory containing audio files
        model_path: Path to trained model
        emotion_labels: List of emotion names
        
    Returns:
        List of prediction results
    """
    
    if emotion_labels is None:
        emotion_labels = [
            'neutral', 'calm', 'happy', 'sad',
            'angry', 'fearful', 'disgust', 'surprised'
        ]
    
    audio_extensions = {'.wav', '.mp3', '.flac', '.ogg'}
    results = []
    
    print(f"Batch processing audio files from: {audio_dir}")
    print("=" * 70)
    
    audio_files = [
        f for f in os.listdir(audio_dir)
        if os.path.splitext(f)[1].lower() in audio_extensions
    ]
    
    print(f"Found {len(audio_files)} audio files\n")
    
    for idx, filename in enumerate(audio_files):
        print(f"\n[{idx + 1}/{len(audio_files)}] Processing: {filename}")
        
        audio_path = os.path.join(audio_dir, filename)
        result = predict_emotion(audio_path, model_path, emotion_labels)
        
        if result is not None:
            results.append(result)
            print(f"  → Predicted: {result['predicted_emotion']} ({result['confidence']:.2%})")
    
    return results


def emotion_confidence_summary(results: list) -> dict:
    """
    Generate summary statistics from batch predictions.
    
    Args:
        results: List of prediction results
        
    Returns:
        Dictionary with summary statistics
    """
    
    if not results:
        return {}
    
    emotions = [r['predicted_emotion'] for r in results]
    confidences = [r['confidence'] for r in results]
    
    # Count predictions per emotion
    emotion_counts = {}
    emotion_avg_conf = {}
    
    for emotion, conf in zip(emotions, confidences):
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        emotion_avg_conf[emotion] = emotion_avg_conf.get(emotion, []) + [conf]
    
    # Calculate averages
    for emotion in emotion_avg_conf:
        emotion_avg_conf[emotion] = np.mean(emotion_avg_conf[emotion])
    
    return {
        'total_samples': len(results),
        'emotion_distribution': emotion_counts,
        'average_confidence': np.mean(confidences),
        'emotion_average_confidence': emotion_avg_conf
    }


if __name__ == '__main__':
    # Example usage
    
    print("Emotion Prediction Example")
    print("=" * 70)
    print("\nThis script demonstrates how to:")
    print("1. Load a trained model")
    print("2. Load and preprocess audio")
    print("3. Extract features")
    print("4. Make emotion predictions")
    print("\nExample usage:")
    print()
    print("  # Single prediction")
    print("  result = predict_emotion(")
    print("      audio_path='sample_audio.wav',")
    print("      model_path='checkpoints/emotion_lstm_best.h5'")
    print("  )")
    print()
    print("  # Batch prediction")
    print("  results = batch_predict(")
    print("      audio_dir='audio_samples/',")
    print("      model_path='checkpoints/emotion_lstm_best.h5'")
    print("  )")
    print()
    print("  # Summary statistics")
    print("  summary = emotion_confidence_summary(results)")
