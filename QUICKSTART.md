# QUICKSTART Guide - Emotion Recognition from Speech

## Overview

This project provides a complete framework for recognizing emotions from speech audio using deep learning. It supports multiple model architectures (CNN, LSTM, GRU, CNN-LSTM) and includes preprocessing, feature extraction, training, and evaluation pipelines.

## Installation

### 1. Prerequisites
- Python 3.8+
- pip or conda

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Run Complete Pipeline (Recommended for First Time)

```bash
python run_pipeline.py
```

This will:
- Load configuration
- Create synthetic dataset (for demonstration)
- Build and train a model
- Evaluate on test set
- Generate visualizations
- Save model and results

### Option 2: Use Interactive Python

```python
from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.emotion_models import EmotionRecognitionModel
from src.training.trainer import ModelTrainer
from src.evaluation.evaluator import Evaluator

# 1. Initialize components
processor = AudioProcessor()
extractor = FeatureExtractor()

# 2. Load and preprocess audio
audio, sr = processor.load_audio('path/to/audio.wav')
audio = processor.normalize_audio(audio)
audio = processor.trim_silence(audio)

# 3. Extract features
features = extractor.extract_all_features(audio)

# 4. Create model
model = EmotionRecognitionModel.create(
    model_type='lstm',
    input_shape=(100, 13),
    num_classes=8
)

# 5. Train model
trainer = ModelTrainer(model)
history = trainer.train(X_train, y_train, X_val, y_val, epochs=50)

# 6. Evaluate
evaluator = Evaluator()
results = evaluator.evaluate_model(model, X_test, y_test)
```

## Working with Real Data

### Download Datasets

#### RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
```bash
# Visit: https://zenodo.org/record/1188976
# Download and extract to data/raw/
```

#### TESS (Toronto Emotional Speech Set)
```bash
# Visit: https://tspace.library.utoronto.ca/handle/1807/24612
# Download and extract to data/raw/
```

#### EMO-DB (German Emotional Speech Database)
```bash
# Visit: http://www.expressive-speech.net/emodb/
# Download and extract to data/raw/
```

### Load Dataset

```python
from src.utils.data_manager import DataManager
from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor

# Load dataset files
dataset = DataManager.load_dataset_files('data/raw', dataset_type='ravdess')

# Create splits
splits = DataManager.create_dataset_splits(dataset)

# Extract features from all files
processor = AudioProcessor()
extractor = FeatureExtractor()

features_list = []
labels_list = []

for item in dataset:
    audio, sr = processor.load_audio(item['filepath'])
    if audio is not None:
        audio = processor.normalize_audio(audio)
        audio = processor.trim_silence(audio)
        
        # Extract MFCC
        mfcc = extractor.extract_mfcc(audio)
        
        # Get statistical features
        stats = extractor.get_statistical_features(mfcc)
        
        features_list.append(stats)
        labels_list.append(item['emotion'])

# Save processed data
features = np.array(features_list)
labels = np.array(labels_list)

DataManager.save_feature_dataset(
    features, labels,
    'data/processed/features.npz'
)
```

## Model Configurations

### CNN (Convolutional Neural Network)
**Best for:** Capturing local patterns in spectrograms
**Input:** 2D features (e.g., Mel-Spectrogram)
**Speed:** Fast training and inference
**Accuracy:** High

```python
model = EmotionRecognitionModel.create(
    model_type='cnn',
    input_shape=(128, 44, 1),  # (n_mels, time_steps, channels)
    num_classes=8
)
```

### LSTM (Long Short-Term Memory)
**Best for:** Capturing temporal dependencies
**Input:** Sequence features (e.g., MFCC)
**Speed:** Moderate
**Accuracy:** Very High

```python
model = EmotionRecognitionModel.create(
    model_type='lstm',
    input_shape=(100, 13),  # (time_steps, n_mfcc)
    num_classes=8
)
```

### GRU (Gated Recurrent Unit)
**Best for:** Similar to LSTM with fewer parameters
**Input:** Sequence features
**Speed:** Fast
**Accuracy:** High

```python
model = EmotionRecognitionModel.create(
    model_type='gru',
    input_shape=(100, 13),
    num_classes=8
)
```

### CNN-LSTM (Hybrid)
**Best for:** Combining spatial and temporal feature learning
**Input:** Sequence of 2D features
**Speed:** Slower
**Accuracy:** Highest

```python
model = EmotionRecognitionModel.create(
    model_type='cnn_lstm',
    input_shape=(10, 128, 44, 1),  # (time_steps, height, width, channels)
    num_classes=8
)
```

## Advanced Usage

### Feature Extraction

```python
extractor = FeatureExtractor(sample_rate=22050)

# Extract individual features
mfcc = extractor.extract_mfcc(audio, n_mfcc=13)
mel_spec = extractor.extract_mel_spectrogram(audio, n_mels=128)
chroma = extractor.extract_chroma(audio)
zcr = extractor.extract_zero_crossing_rate(audio)
spec_centroid = extractor.extract_spectral_centroid(audio)
spec_rolloff = extractor.extract_spectral_rolloff(audio)

# Extract all features at once
all_features = extractor.extract_all_features(audio)

# Get statistical features
stats = extractor.get_statistical_features(mfcc)
```

### Audio Augmentation

```python
processor = AudioProcessor()

# Individual augmentations
stretched = processor.time_stretch(audio, rate=1.1)
pitched = processor.pitch_shift(audio, n_steps=2)
noisy = processor.add_noise(audio, noise_factor=0.005)

# Generate multiple augmented versions
augmented_audio_list = processor.augment_audio(audio, augmentation_type='all')
```

### Model Evaluation

```python
evaluator = Evaluator()

# Calculate metrics
metrics = evaluator.calculate_metrics(y_true, y_pred)

# Plot confusion matrix
evaluator.plot_confusion_matrix(y_true, y_pred, emotion_labels)

# Plot per-class metrics
evaluator.plot_per_class_metrics(y_true, y_pred, emotion_labels)

# Comprehensive evaluation
results = evaluator.evaluate_model(model, X_test, y_test, emotion_labels)
```

## Project Structure

```
.
├── data/
│   ├── raw/              # Raw audio files
│   ├── processed/        # Processed features
│   └── splits/           # Train/val/test splits
├── src/
│   ├── preprocessing/    # Audio preprocessing
│   ├── features/         # Feature extraction
│   ├── models/           # Model architectures
│   ├── training/         # Training pipeline
│   ├── evaluation/       # Evaluation utilities
│   └── utils/            # Helper functions
├── config/               # Configuration files
├── checkpoints/          # Saved models
├── results/              # Output visualizations
├── logs/                 # Training logs
└── notebooks/            # Jupyter notebooks
```

## Configuration

Edit configuration files in `config/` directory:

```json
{
  "model_type": "lstm",
  "input_shape": [100, 13],
  "num_classes": 8,
  "batch_size": 32,
  "epochs": 50,
  "learning_rate": 0.001,
  "dropout_rate": 0.3,
  "augmentation": true
}
```

## Troubleshooting

### Out of Memory
- Reduce `batch_size` in configuration
- Use model type with fewer parameters (GRU < LSTM < CNN)
- Reduce number of features

### Poor Accuracy
- Check data quality and labels
- Increase training `epochs`
- Enable audio `augmentation`
- Try different model architecture
- Increase model capacity (more layers/units)

### Audio Loading Issues
- Ensure audio files are in supported format (wav, mp3, flac, ogg)
- Check file paths and permissions
- Verify sample rate is correct

## Performance Benchmarks

Expected accuracy on RAVDESS dataset:
- CNN: 70-75%
- LSTM: 75-85%
- GRU: 72-82%
- CNN-LSTM: 80-87%

*Note: Performance varies based on preprocessing, augmentation, and hyperparameters*

## References

1. Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)
2. Pichora-Fuller, M. K., & Dupuis, K. (2020). Toronto Emotional Speech Set (TESS)
3. Burkhardt, F., et al. (2005). A Database of German Emotional Speech

## Support

For issues and questions, refer to:
- Individual module docstrings
- Example scripts in `src/`
- Configuration examples in `config/`

## License

MIT License - See LICENSE file for details
