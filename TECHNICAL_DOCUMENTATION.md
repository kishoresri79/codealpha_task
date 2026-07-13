# Technical Documentation - Emotion Recognition from Speech

## Overview

This document provides in-depth technical details about the emotion recognition from speech project.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Feature Engineering](#feature-engineering)
3. [Model Architectures](#model-architectures)
4. [Training Strategy](#training-strategy)
5. [Preprocessing Techniques](#preprocessing-techniques)
6. [Performance Optimization](#performance-optimization)
7. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

### System Components

```
Audio Input
    ↓
┌─────────────────────────┐
│ Preprocessing Layer     │
│ - Normalization         │
│ - Silence Trimming      │
│ - Augmentation          │
└─────────────────────────┘
    ↓
┌─────────────────────────┐
│ Feature Extraction      │
│ - MFCC                  │
│ - Mel-Spectrogram       │
│ - Chroma                │
│ - Spectral Features     │
└─────────────────────────┘
    ↓
┌─────────────────────────┐
│ Feature Engineering     │
│ - Normalization         │
│ - Dimensionality Red.   │
│ - Feature Selection     │
└─────────────────────────┘
    ↓
┌─────────────────────────┐
│ Deep Learning Models    │
│ - CNN                   │
│ - LSTM                  │
│ - GRU                   │
│ - CNN-LSTM              │
└─────────────────────────┘
    ↓
Emotion Classification (8 classes)
```

---

## Feature Engineering

### 1. MFCC (Mel-Frequency Cepstral Coefficients)

**Purpose:** Mimic human auditory perception

**Parameters:**
- n_mfcc: Number of coefficients (13-40 typical)
- n_fft: FFT window size (2048 or 1024)
- hop_length: Number of samples between successive frames
- sr: Sample rate (22050 Hz typical)

**Mathematical Foundation:**
```
1. Compute Fourier Transform
2. Apply Mel-scale filtering
3. Take logarithm
4. Apply DCT (Discrete Cosine Transform)
```

**Why MFCC?**
- Closely models human perception of frequency
- Captures essential speech characteristics
- Compact representation
- Works well with speech data

### 2. Mel-Spectrogram

**Purpose:** Time-frequency representation with Mel-scale

**Advantages:**
- Preserves temporal information
- Better for CNN architectures
- Visual interpretability
- Captures speech dynamics

**Formula:**
```
Mel-Spectrogram = power_to_db(melscale(STFT(audio)))
```

### 3. Chroma Features

**Purpose:** Capture tonal/harmonic content

**Characteristics:**
- 12-dimensional vector (one per semitone)
- Useful for pitch-related emotions
- Complements MFCC

### 4. Spectral Features

**Types:**
- **Spectral Centroid:** Average frequency weighted by magnitude
- **Spectral Rolloff:** Frequency below which 95% of energy lies
- **Zero-Crossing Rate:** Rate of signal sign changes

**Emotional Significance:**
- Higher spectral centroid → brighter, more energetic emotion
- Lower spectral centroid → duller, softer emotion

---

## Model Architectures

### 1. CNN (Convolutional Neural Network)

**Architecture:**
```
Input (128, 44, 1)
    ↓
Conv2D(32, 3x3) → BatchNorm → ReLU
Conv2D(64, 3x3) → BatchNorm → ReLU → MaxPool
    ↓
Conv2D(64, 3x3) → BatchNorm → ReLU
Conv2D(128, 3x3) → BatchNorm → ReLU → MaxPool
    ↓
Conv2D(128, 3x3) → BatchNorm → ReLU
Conv2D(256, 3x3) → BatchNorm → ReLU → MaxPool
    ↓
GlobalAveragePooling2D
    ↓
Dense(256) → ReLU → Dropout(0.3)
Dense(128) → ReLU → Dropout(0.3)
Dense(8) → Softmax
```

**Advantages:**
- Fast training and inference
- Good spatial feature capture
- Interpretable filters

**Use Cases:**
- Real-time emotion recognition
- Resource-constrained devices

**Expected Accuracy:** 70-75%

### 2. LSTM (Long Short-Term Memory)

**Architecture:**
```
Input (time_steps, features)
    ↓
LSTM(64) → Dropout(0.3)
LSTM(128) → Dropout(0.3)
LSTM(64)
    ↓
Dense(64) → ReLU → Dropout(0.3)
Dense(32) → ReLU → Dropout(0.3)
Dense(8) → Softmax
```

**Key Mechanisms:**
- Forget gate: Decide what to discard
- Input gate: Decide what new info to add
- Output gate: Decide what to output

**Advantages:**
- Captures long-term dependencies
- Handles variable-length sequences
- Good for temporal patterns

**Use Cases:**
- Sequential speech analysis
- Capturing emotion transitions

**Expected Accuracy:** 75-85%

### 3. GRU (Gated Recurrent Unit)

**Architecture:**
```
Similar to LSTM but with:
- Fewer parameters (~66% of LSTM)
- 2 gates instead of 3 (reset, update)
- Faster computation
```

**When to Use:**
- Limited computational resources
- Smaller datasets
- Real-time applications

**Expected Accuracy:** 72-82%

### 4. CNN-LSTM (Hybrid)

**Architecture:**
```
Input (time_steps, height, width, channels)
    ↓
TimeDistributed(
    Conv2D → MaxPool → Conv2D
)
    ↓
LSTM(64) → Dropout
LSTM(32)
    ↓
Dense(64) → ReLU → Dropout
Dense(8) → Softmax
```

**Advantages:**
- Combines spatial and temporal learning
- Highest accuracy potential
- Handles complex patterns

**Trade-offs:**
- Longest training time
- Highest memory requirements
- Most parameters

**Expected Accuracy:** 80-87%

---

## Training Strategy

### 1. Data Augmentation

**Techniques:**
```python
# Time Stretching
- Rate: 0.9 - 1.1 (slows down or speeds up speech)

# Pitch Shifting
- Steps: ±2-4 semitones (preserves content, changes pitch)

# Noise Addition
- Factor: 0.005 (small random noise)

# Combined
- Apply all techniques to create diverse training data
```

**Benefits:**
- Prevents overfitting
- Simulates various speech conditions
- Improves generalization

### 2. Optimization

**Optimizer:** Adam
- Learning rate: 0.001 (adaptive per parameter)
- Beta1: 0.9, Beta2: 0.999

**Loss Function:** Categorical Crossentropy
```
loss = -Σ(y_true * log(y_pred))
```

**Regularization:**
- Dropout: 0.3 (randomly deactivate 30% of neurons)
- Batch Normalization (standardize layer inputs)
- Early Stopping (monitor val_loss)

### 3. Learning Rate Scheduling

**ReduceLROnPlateau:**
- Monitor: validation loss
- Factor: 0.5 (reduce by 50%)
- Patience: 5 epochs
- Minimum LR: 1e-7

---

## Preprocessing Techniques

### 1. Normalization

**Audio Normalization:**
```
audio_normalized = audio / max(|audio|)
```
**Purpose:** Prevent numerical issues, standardize amplitude

**Feature Normalization:**
```
X_normalized = (X - mean) / (std + epsilon)
```
**Purpose:** Zero mean, unit variance for neural networks

### 2. Silence Trimming

**Method:** librosa.effects.trim
```
- top_db: Energy threshold (default 20dB)
- Removes beginning/ending silence
- Keeps utterance core
```

**Why Important:**
- Reduces noise
- Focuses on actual speech
- Improves feature quality

### 3. Resampling

**Standard:** 22050 Hz
- Balances information and computation
- Captures up to 11025 Hz (Nyquist)
- Industry standard for speech

---

## Performance Optimization

### 1. Memory Optimization

**Techniques:**
```python
# Use float32 instead of float64
X = X.astype('float32')

# Delete unused variables
del large_array

# Use generators for large datasets
def data_generator():
    while True:
        yield batch
```

### 2. Training Speed

**Optimizations:**
- Use GPU (CUDA/cuDNN)
- Batch size: 32 (balance between speed and gradient quality)
- Mixed precision training
- Gradient accumulation

### 3. Model Compression

**Techniques:**
```python
# Quantization
import tensorflow_lite as lite
converter = lite.TFLiteConverter.from_saved_model(model)
quantized_model = converter.convert()

# Pruning
tf.keras.regularizers.l1(0.01)

# Knowledge Distillation
student_model = smaller_model
```

---

## Troubleshooting

### Problem: Low Accuracy

**Possible Causes & Solutions:**

1. **Poor Data Quality**
   - Check audio files are readable
   - Verify emotion labels are correct
   - Remove corrupted files
   - Increase sample size

2. **Insufficient Feature Representation**
   - Increase MFCC coefficients (13 → 26)
   - Add more feature types
   - Adjust n_fft and hop_length

3. **Model Underfitting**
   - Increase model capacity
   - Add more layers
   - Increase training epochs
   - Reduce dropout rate

4. **Class Imbalance**
   - Use class weights in training
   - Oversample minority classes
   - Undersample majority classes
   - Use focal loss

### Problem: Overfitting

**Indicators:**
- Training accuracy → 100%, validation → stagnates

**Solutions:**
1. Increase dropout rate (0.3 → 0.5)
2. Add data augmentation
3. Reduce model size
4. Add L1/L2 regularization
5. Use early stopping
6. Increase training data

### Problem: Training Too Slow

**Solutions:**
1. Use GPU acceleration
2. Reduce batch features
3. Use simpler model (GRU < LSTM)
4. Reduce training data
5. Use mixed precision
6. Lower resolution features

### Problem: Out of Memory

**Solutions:**
1. Reduce batch size (32 → 16 → 8)
2. Reduce feature dimensions
3. Use model checkpointing
4. Process data in chunks
5. Use gradient accumulation

### Problem: Audio Loading Errors

**Common Issues:**
```
FileNotFoundError
  → Check file path exists
  → Verify permissions
  → Use absolute paths

UnsupportedAudioFormatError
  → Check audio format (wav, mp3, flac, ogg)
  → Verify librosa can read format
  → Convert to standard format

ValueError: sample rate mismatch
  → Ensure consistent sample rates
  → Resample if needed
```

---

## Best Practices

1. **Data Management**
   - Keep train/val/test completely separate
   - Use stratified splits for class balance
   - Version your datasets

2. **Model Development**
   - Start simple, add complexity gradually
   - Log all hyperparameters
   - Save best models
   - Use callbacks for monitoring

3. **Feature Engineering**
   - Visualize features
   - Remove correlated features
   - Domain-specific feature selection
   - Normalize consistently

4. **Evaluation**
   - Use multiple metrics (not just accuracy)
   - Create confusion matrix
   - Analyze per-class performance
   - Use cross-validation for small datasets

5. **Production**
   - Quantize models for deployment
   - Test on edge devices
   - Monitor inference latency
   - Collect user feedback

---

## References

1. **Speech Processing**
   - librosa: https://librosa.org/
   - Essentia: https://essentia.upf.edu/

2. **Deep Learning**
   - TensorFlow: https://www.tensorflow.org/
   - PyTorch: https://pytorch.org/

3. **Academic Papers**
   - MFCC: Davis et al., 1980
   - RAVDESS: Livingstone & Russo, 2018
   - Speech Emotion: Schuller et al., 2009

4. **Datasets**
   - RAVDESS: https://zenodo.org/record/1188976
   - TESS: https://tspace.library.utoronto.ca/handle/1807/24612
   - EMO-DB: http://www.expressive-speech.net/emodb/

---

## Contact & Support

For technical support or questions, refer to:
- Module docstrings and examples
- Generated notebooks and scripts
- Configuration files in `config/`
