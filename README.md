# Emotion Recognition from Speech

An advanced deep learning project for recognizing human emotions from speech audio using signal processing and neural network architectures.

## Project Objective

Recognize human emotions (happy, angry, sad, neutral, fear, surprise, disgust) from speech audio by leveraging deep learning and speech signal processing techniques.

## Key Features

- **Feature Extraction**: MFCC (Mel-Frequency Cepstral Coefficients), Mel-Spectrograms, Chroma, Zero-Crossing Rate
- **Deep Learning Models**: CNN, RNN (LSTM), GRU, and hybrid architectures
- **Public Datasets**: RAVDESS, TESS, EMO-DB
- **Preprocessing Pipeline**: Audio normalization, augmentation, feature standardization
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

## Project Structure

```
.
├── data/                          # Data directory
│   ├── raw/                       # Raw audio files
│   ├── processed/                 # Processed features
│   └── splits/                    # Train/val/test splits
├── src/
│   ├── preprocessing/             # Audio preprocessing
│   ├── features/                  # Feature extraction
│   ├── models/                    # Model architectures
│   ├── training/                  # Training pipeline
│   ├── evaluation/                # Evaluation metrics
│   └── utils/                     # Utility functions
├── notebooks/                     # Jupyter notebooks
├── config/                        # Configuration files
├── logs/                          # Training logs
├── checkpoints/                   # Model checkpoints
└── results/                       # Results and plots
```

## Supported Emotions

- Happy
- Angry
- Sad
- Neutral
- Fear
- Surprise
- Disgust

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Download

Download datasets from:
- [RAVDESS](https://zenodo.org/record/1188976)
- [TESS](https://tspace.library.utoronto.ca/handle/1807/24612)
- [EMO-DB](http://www.expressive-speech.net/emodb/)

Place audio files in `data/raw/`

### 2. Preprocessing & Feature Extraction

```python
from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor

processor = AudioProcessor()
extractor = FeatureExtractor()

# Process and extract features
features = extractor.extract_all_features('data/raw/')
```

### 3. Train Models

```bash
python -m src.training.train_cnn --config config/cnn_config.yaml
python -m src.training.train_lstm --config config/lstm_config.yaml
```

### 4. Evaluate & Predict

```python
from src.evaluation.evaluator import Evaluator

evaluator = Evaluator('checkpoints/best_model.h5')
results = evaluator.evaluate('data/processed/test/')
```

## Model Architectures

### 1. CNN (Convolutional Neural Network)
- Suitable for capturing local patterns in spectrograms
- Fast training and inference

### 2. LSTM (Long Short-Term Memory)
- Captures temporal dependencies in audio sequences
- Better for sequential patterns

### 3. GRU (Gated Recurrent Unit)
- Similar to LSTM with fewer parameters
- Faster training

### 4. Hybrid (CNN-LSTM)
- Combines spatial and temporal feature learning
- High accuracy potential

## Performance Metrics

Expected accuracy: 70-85% depending on dataset and model architecture

## Configuration

Edit `config/` files to customize:
- Sample rate
- MFCC coefficients
- Model hyperparameters
- Training parameters
- Data split ratios

## References

- RAVDESS: Livingstone & Russo, "The Ryerson Audio-Visual Database of Emotional Speech and Song"
- TESS: Pichora-Fuller & Dupuis, "Toronto Emotional Speech Set"
- EMO-DB: Burkhardt et al., "A Database of German Emotional Speech"

## Author

CodeAlpha Internship Project

## License

MIT License
