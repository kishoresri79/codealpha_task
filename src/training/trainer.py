"""
Training pipeline for emotion recognition models
"""
import os
import numpy as np
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from typing import Dict, Tuple, Optional
import json


class ModelTrainer:
    """Train emotion recognition models."""
    
    def __init__(self, model: keras.Model, model_name: str = 'emotion_model', 
                 checkpoint_dir: str = 'checkpoints', log_dir: str = 'logs'):
        """
        Initialize trainer.
        
        Args:
            model: Keras model to train
            model_name: Name of the model
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory to save logs
        """
        self.model = model
        self.model_name = model_name
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.history = None
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
    
    def get_callbacks(self, patience: int = 10, monitor: str = 'val_loss') -> list:
        """
        Get training callbacks.
        
        Args:
            patience: Patience for early stopping
            monitor: Metric to monitor
            
        Returns:
            List of callbacks
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        callbacks = [
            # Early stopping
            keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.checkpoint_dir, f'{self.model_name}_best_{timestamp}.h5'),
                monitor=monitor,
                save_best_only=True,
                verbose=1
            ),
            
            # Learning rate reduction
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # TensorBoard logging
            keras.callbacks.TensorBoard(
                log_dir=os.path.join(self.log_dir, f'{self.model_name}_{timestamp}'),
                histogram_freq=1,
                write_graph=True
            )
        ]
        
        return callbacks
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray, y_val: np.ndarray,
             epochs: int = 50, batch_size: int = 32,
             validation_split: float = 0.2, verbose: int = 1) -> Dict:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            validation_split: Validation split ratio
            verbose: Verbosity level
            
        Returns:
            Training history dictionary
        """
        callbacks = self.get_callbacks()
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history.history
    
    def save_model(self, filepath: str = None) -> str:
        """
        Save trained model.
        
        Args:
            filepath: Path to save model (if None, auto-generated)
            
        Returns:
            Path to saved model
        """
        if filepath is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filepath = os.path.join(self.checkpoint_dir, f'{self.model_name}_{timestamp}.h5')
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
        
        return filepath
    
    def save_training_config(self, config: Dict, filepath: str = None) -> str:
        """
        Save training configuration.
        
        Args:
            config: Configuration dictionary
            filepath: Path to save config
            
        Returns:
            Path to saved config
        """
        if filepath is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filepath = os.path.join(self.log_dir, f'{self.model_name}_config_{timestamp}.json')
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"Config saved to {filepath}")
        
        return filepath
    
    @staticmethod
    def load_model(filepath: str) -> keras.Model:
        """Load pre-trained model."""
        return keras.models.load_model(filepath)
    
    def get_model_summary(self) -> str:
        """Get model architecture summary."""
        import io
        from contextlib import redirect_stdout
        
        f = io.StringIO()
        with redirect_stdout(f):
            self.model.summary()
        
        return f.getvalue()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with loss and metrics
        """
        loss, accuracy = self.model.evaluate(X_test, y_test)
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
