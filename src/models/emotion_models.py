"""
Deep learning model architectures for emotion recognition
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import Tuple


class EmotionCNN:
    """Convolutional Neural Network for emotion recognition."""
    
    @staticmethod
    def build(input_shape: Tuple, num_classes: int = 8, dropout_rate: float = 0.3) -> keras.Model:
        """
        Build CNN model.
        
        Args:
            input_shape: Input shape (height, width, channels)
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate),
            
            # Global Average Pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model


class EmotionLSTM:
    """LSTM-based model for emotion recognition."""
    
    @staticmethod
    def build(input_shape: Tuple, num_classes: int = 8, dropout_rate: float = 0.3) -> keras.Model:
        """
        Build LSTM model.
        
        Args:
            input_shape: Input shape (time_steps, features)
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            layers.LSTM(64, activation='relu', return_sequences=True, input_shape=input_shape),
            layers.Dropout(dropout_rate),
            layers.LSTM(128, activation='relu', return_sequences=True),
            layers.Dropout(dropout_rate),
            layers.LSTM(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model


class EmotionGRU:
    """GRU-based model for emotion recognition."""
    
    @staticmethod
    def build(input_shape: Tuple, num_classes: int = 8, dropout_rate: float = 0.3) -> keras.Model:
        """
        Build GRU model.
        
        Args:
            input_shape: Input shape (time_steps, features)
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            layers.GRU(64, activation='relu', return_sequences=True, input_shape=input_shape),
            layers.Dropout(dropout_rate),
            layers.GRU(128, activation='relu', return_sequences=True),
            layers.Dropout(dropout_rate),
            layers.GRU(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model


class EmotionCNNLSTM:
    """Hybrid CNN-LSTM model for emotion recognition."""
    
    @staticmethod
    def build(input_shape: Tuple, num_classes: int = 8, dropout_rate: float = 0.3) -> keras.Model:
        """
        Build CNN-LSTM model.
        
        Args:
            input_shape: Input shape (time_steps, height, width, channels)
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # CNN layers to extract spatial features
            layers.TimeDistributed(
                layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
                input_shape=input_shape
            ),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),
            layers.TimeDistributed(layers.Conv2D(64, (3, 3), activation='relu', padding='same')),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),
            layers.TimeDistributed(layers.Conv2D(128, (3, 3), activation='relu', padding='same')),
            layers.TimeDistributed(layers.GlobalAveragePooling2D()),
            
            # LSTM layers to capture temporal dependencies
            layers.LSTM(64, activation='relu', return_sequences=True),
            layers.Dropout(dropout_rate),
            layers.LSTM(32, activation='relu'),
            layers.Dropout(dropout_rate),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model


class EmotionRecognitionModel:
    """Factory for creating emotion recognition models."""
    
    @staticmethod
    def create(model_type: str, input_shape: Tuple, num_classes: int = 8, 
               dropout_rate: float = 0.3, learning_rate: float = 0.001) -> keras.Model:
        """
        Create and compile emotion recognition model.
        
        Args:
            model_type: 'cnn', 'lstm', 'gru', or 'cnn_lstm'
            input_shape: Input shape
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled Keras model
        """
        if model_type == 'cnn':
            model = EmotionCNN.build(input_shape, num_classes, dropout_rate)
        elif model_type == 'lstm':
            model = EmotionLSTM.build(input_shape, num_classes, dropout_rate)
        elif model_type == 'gru':
            model = EmotionGRU.build(input_shape, num_classes, dropout_rate)
        elif model_type == 'cnn_lstm':
            model = EmotionCNNLSTM.build(input_shape, num_classes, dropout_rate)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
