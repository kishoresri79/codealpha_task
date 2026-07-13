# Project Structure & File Guide

## Directory Organization

```
emotion-recognition-speech/
│
├── 📋 Documentation
│   ├── README.md                      # Main project documentation
│   ├── QUICKSTART.md                  # Quick start guide
│   └── TECHNICAL_DOCUMENTATION.md     # In-depth technical details
│
├── 📦 Source Code (src/)
│   ├── __init__.py
│   │
│   ├── preprocessing/                 # Audio preprocessing
│   │   ├── __init__.py
│   │   └── audio_processor.py         # Load, normalize, augment audio
│   │
│   ├── features/                      # Feature extraction
│   │   ├── __init__.py
│   │   └── feature_extractor.py       # MFCC, Mel-spec, Chroma, etc.
│   │
│   ├── models/                        # Model architectures
│   │   ├── __init__.py
│   │   └── emotion_models.py          # CNN, LSTM, GRU, CNN-LSTM
│   │
│   ├── training/                      # Training utilities
│   │   ├── __init__.py
│   │   └── trainer.py                 # Model training pipeline
│   │
│   ├── evaluation/                    # Evaluation metrics
│   │   ├── __init__.py
│   │   └── evaluator.py               # Metrics, visualization, reports
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── helpers.py                 # General helpers
│       └── data_manager.py            # Dataset loading & management
│
├── 📚 Examples & Scripts
│   ├── __init__.py
│   ├── process_dataset.py             # Load and process datasets
│   ├── predict_emotion.py             # Inference & predictions
│   └── compare_models.py              # Model comparison & benchmarking
│
├── 📁 Data Directory (data/)
│   ├── raw/                           # Original audio files
│   ├── processed/                     # Extracted features
│   └── splits/                        # Train/val/test splits
│
├── ⚙️ Configuration (config/)
│   ├── cnn_config.json                # CNN model config
│   └── lstm_config.json               # LSTM model config
│
├── 🤖 Training Outputs
│   ├── checkpoints/                   # Saved model weights
│   ├── logs/                          # TensorBoard logs
│   └── results/                       # Visualizations & reports
│
├── 🚀 Main Scripts
│   └── run_pipeline.py                # Complete end-to-end pipeline
│
├── 📋 Requirements
│   └── requirements.txt               # Python dependencies
│
└── 📖 Additional Documentation
    └── FILE_GUIDE.md                  # This file
```

---

## File Descriptions

### 📋 Documentation Files

#### README.md
**Purpose:** Main project documentation and overview
**Contents:**
- Project objective and features
- Installation instructions
- Quick usage examples
- Model architectures overview
- Dataset references

#### QUICKSTART.md
**Purpose:** Step-by-step guide to get started quickly
**Contents:**
- Installation steps
- Quick start options
- How to use different components
- Configuration guide
- Troubleshooting common issues

#### TECHNICAL_DOCUMENTATION.md
**Purpose:** In-depth technical reference
**Contents:**
- Architecture overview
- Feature engineering details
- Model architecture explanations
- Training strategy and optimization
- Performance troubleshooting

---

### 📦 Source Code (src/)

#### src/preprocessing/audio_processor.py
**Class:** `AudioProcessor`
**Methods:**
- `load_audio()` - Load audio files
- `normalize_audio()` - Normalize amplitude
- `trim_silence()` - Remove silence
- `time_stretch()` - Change speed
- `pitch_shift()` - Change pitch
- `add_noise()` - Add augmentation
- `augment_audio()` - Generate augmented versions
- `preprocess_audio()` - Full preprocessing pipeline

**Usage:**
```python
processor = AudioProcessor(sample_rate=22050)
audio, sr = processor.load_audio('audio.wav')
audio = processor.normalize_audio(audio)
```

#### src/features/feature_extractor.py
**Class:** `FeatureExtractor`
**Methods:**
- `extract_mfcc()` - Extract MFCC features
- `extract_mel_spectrogram()` - Extract Mel-Spectrogram
- `extract_chroma()` - Extract Chroma features
- `extract_zero_crossing_rate()` - Extract ZCR
- `extract_spectral_centroid()` - Extract spectral centroid
- `extract_spectral_rolloff()` - Extract spectral rolloff
- `extract_all_features()` - Extract all features
- `get_statistical_features()` - Compute statistics

**Usage:**
```python
extractor = FeatureExtractor()
mfcc = extractor.extract_mfcc(audio)
features = extractor.extract_all_features(audio)
```

#### src/models/emotion_models.py
**Classes:**
- `EmotionCNN` - CNN architecture
- `EmotionLSTM` - LSTM architecture
- `EmotionGRU` - GRU architecture
- `EmotionCNNLSTM` - Hybrid CNN-LSTM
- `EmotionRecognitionModel` - Factory class

**Usage:**
```python
model = EmotionRecognitionModel.create(
    model_type='lstm',
    input_shape=(100, 13),
    num_classes=8
)
```

#### src/training/trainer.py
**Class:** `ModelTrainer`
**Methods:**
- `train()` - Train model
- `evaluate()` - Evaluate model
- `predict()` - Make predictions
- `save_model()` - Save trained model
- `save_training_config()` - Save configuration
- `get_callbacks()` - Get training callbacks
- `get_model_summary()` - Print model summary

**Usage:**
```python
trainer = ModelTrainer(model)
history = trainer.train(X_train, y_train, X_val, y_val)
trainer.save_model()
```

#### src/evaluation/evaluator.py
**Class:** `Evaluator`
**Methods:**
- `calculate_metrics()` - Calculate performance metrics
- `get_confusion_matrix()` - Get confusion matrix
- `get_classification_report()` - Get detailed report
- `plot_confusion_matrix()` - Plot CM heatmap
- `plot_metrics()` - Plot training history
- `plot_per_class_metrics()` - Plot per-class performance
- `evaluate_model()` - Comprehensive evaluation

**Usage:**
```python
evaluator = Evaluator()
metrics = evaluator.calculate_metrics(y_true, y_pred)
evaluator.plot_confusion_matrix(y_true, y_pred)
```

#### src/utils/helpers.py
**Functions:**
- `create_directories()` - Create multiple directories
- `save_config()` - Save JSON config
- `load_config()` - Load JSON config
- `get_emotion_label()` - Convert string to label
- `get_emotion_name()` - Convert label to string
- `normalize_array()` - Normalize numpy array
- `split_data()` - Split data into train/val/test

#### src/utils/data_manager.py
**Class:** `DataManager`
**Methods:**
- `get_ravdess_emotion()` - Parse RAVDESS labels
- `get_tess_emotion()` - Parse TESS labels
- `get_emodb_emotion()` - Parse EMO-DB labels
- `load_dataset_files()` - Load dataset
- `save_feature_dataset()` - Save features to NPZ
- `load_feature_dataset()` - Load features from NPZ
- `create_dataset_splits()` - Create train/val/test splits

---

### 🚀 Scripts

#### run_pipeline.py
**Purpose:** Complete end-to-end demonstration
**Workflow:**
1. Load configuration
2. Initialize components
3. Create/load features
4. Normalize and split data
5. Build model
6. Train model
7. Evaluate model
8. Generate visualizations

**Running:**
```bash
python run_pipeline.py
```

#### examples/process_dataset.py
**Purpose:** Process real audio datasets
**Supports:** RAVDESS, TESS, EMO-DB
**Output:** Processed features saved as NPZ

**Usage:**
```python
process_dataset(
    data_dir='data/raw/RAVDESS',
    dataset_type='ravdess',
    output_dir='data/processed'
)
```

#### examples/predict_emotion.py
**Purpose:** Make emotion predictions on audio
**Functions:**
- `predict_emotion()` - Single prediction
- `batch_predict()` - Batch prediction
- `emotion_confidence_summary()` - Summary stats

**Usage:**
```python
result = predict_emotion(
    audio_path='audio.wav',
    model_path='checkpoints/model.h5'
)
```

#### examples/compare_models.py
**Purpose:** Compare different architectures
**Models:** CNN, LSTM, GRU, CNN-LSTM
**Metrics:** Accuracy, precision, recall, F1, training time, parameters

**Output:** Comparison plots and summary table

---

### ⚙️ Configuration Files

#### config/cnn_config.json
```json
{
  "model_type": "cnn",
  "input_shape": [128, 44, 1],
  "learning_rate": 0.001,
  "batch_size": 32,
  ...
}
```

#### config/lstm_config.json
```json
{
  "model_type": "lstm",
  "input_shape": [100, 13],
  "learning_rate": 0.001,
  "batch_size": 32,
  ...
}
```

---

## Workflow Examples

### 1. Training a Model from Scratch

```python
from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.emotion_models import EmotionRecognitionModel
from src.training.trainer import ModelTrainer

# 1. Load and preprocess audio
processor = AudioProcessor()
audio, sr = processor.load_audio('audio.wav')
audio = processor.normalize_audio(audio)

# 2. Extract features
extractor = FeatureExtractor()
mfcc = extractor.extract_mfcc(audio)

# 3. Create model
model = EmotionRecognitionModel.create(
    model_type='lstm',
    input_shape=(100, 13)
)

# 4. Train
trainer = ModelTrainer(model)
history = trainer.train(X_train, y_train, X_val, y_val, epochs=50)

# 5. Save
trainer.save_model()
```

### 2. Loading and Using a Trained Model

```python
from src.training.trainer import ModelTrainer
from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor

# Load model
model = ModelTrainer.load_model('checkpoints/model.h5')

# Preprocess audio
processor = AudioProcessor()
audio, sr = processor.load_audio('new_audio.wav')
audio = processor.normalize_audio(audio)

# Extract features
extractor = FeatureExtractor()
features = extractor.extract_all_features(audio)

# Predict
predictions = model.predict(features)
emotion = emotion_labels[np.argmax(predictions)]
```

### 3. Evaluating Model Performance

```python
from src.evaluation.evaluator import Evaluator

evaluator = Evaluator()

# Calculate metrics
metrics = evaluator.calculate_metrics(y_true, y_pred)

# Generate plots
evaluator.plot_confusion_matrix(y_true, y_pred)
evaluator.plot_per_class_metrics(y_true, y_pred)

# Full evaluation
results = evaluator.evaluate_model(model, X_test, y_test)
```

---

## Dependency Overview

### Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| numpy | 1.24.3 | Numerical computations |
| librosa | 0.10.0 | Audio processing |
| tensorflow | 2.13.0 | Deep learning framework |
| scikit-learn | 1.3.0 | ML utilities |
| matplotlib | 3.7.2 | Visualization |
| soundfile | 0.12.1 | Audio file I/O |

### Installation

```bash
pip install -r requirements.txt
```

---

## Quick Reference

### Model Selection

- **CNN**: Fast, good for spectrograms (70-75% accuracy)
- **LSTM**: Temporal dependencies (75-85% accuracy)
- **GRU**: Faster than LSTM (72-82% accuracy)
- **CNN-LSTM**: Best accuracy (80-87% accuracy)

### Feature Selection

- **MFCC**: Primary choice for emotion
- **Mel-Spectrogram**: For CNN models
- **Chroma**: Harmonic content
- **Spectral Features**: Temporal dynamics

### Dataset Split

- Train: 70%
- Validation: 15%
- Test: 15%

### Training Parameters

- Batch size: 32
- Learning rate: 0.001
- Epochs: 50
- Dropout: 0.3
- Early stopping patience: 10

---

## Troubleshooting Guide

**Problem: Import errors**
```bash
pip install -r requirements.txt
python -m src.module_name
```

**Problem: Audio not loading**
- Check file format (wav, mp3, flac, ogg)
- Verify file path
- Check file permissions

**Problem: Low accuracy**
- Increase model capacity
- Add data augmentation
- Collect more data
- Use ensemble methods

**Problem: Out of memory**
- Reduce batch size
- Use simpler model
- Process data in chunks

---

## Additional Resources

- Configuration examples in `config/`
- Working examples in `examples/`
- Training logs in `logs/`
- Saved models in `checkpoints/`
- Results and plots in `results/`

---

**Last Updated:** 2024
**Project Status:** Production Ready
