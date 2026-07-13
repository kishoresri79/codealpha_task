"""
Audio preprocessing module for emotion recognition
"""
import librosa
import numpy as np
import soundfile as sf
from typing import Tuple, Optional


class AudioProcessor:
    """Process audio files for emotion recognition."""
    
    def __init__(self, sample_rate: int = 22050, mono: bool = True):
        """
        Initialize audio processor.
        
        Args:
            sample_rate: Target sample rate (Hz)
            mono: Convert to mono if True
        """
        self.sample_rate = sample_rate
        self.mono = mono
    
    def load_audio(self, filepath: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            filepath: Path to audio file
            
        Returns:
            Tuple of (audio_signal, sample_rate)
        """
        try:
            audio, sr = librosa.load(filepath, sr=self.sample_rate, mono=self.mono)
            return audio, sr
        except Exception as e:
            print(f"Error loading {filepath}: {str(e)}")
            return None, None
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio
    
    def trim_silence(self, audio: np.ndarray, top_db: float = 20) -> np.ndarray:
        """Remove silence from audio."""
        trimmed_audio, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed_audio
    
    def time_stretch(self, audio: np.ndarray, rate: float = 1.2) -> np.ndarray:
        """Time-stretch audio (speed up or slow down)."""
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def pitch_shift(self, audio: np.ndarray, n_steps: int = 2) -> np.ndarray:
        """Shift pitch of audio."""
        return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=n_steps)
    
    def add_noise(self, audio: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        """Add Gaussian noise to audio."""
        noise = np.random.normal(0, noise_factor, len(audio))
        return audio + noise
    
    def augment_audio(self, audio: np.ndarray, augmentation_type: str = 'all') -> list:
        """
        Generate augmented versions of audio.
        
        Args:
            audio: Input audio signal
            augmentation_type: 'time_stretch', 'pitch_shift', 'noise', or 'all'
            
        Returns:
            List of augmented audio signals
        """
        augmented = [audio]
        
        if augmentation_type in ['time_stretch', 'all']:
            augmented.append(self.time_stretch(audio, rate=1.1))
            augmented.append(self.time_stretch(audio, rate=0.9))
        
        if augmentation_type in ['pitch_shift', 'all']:
            augmented.append(self.pitch_shift(audio, n_steps=2))
            augmented.append(self.pitch_shift(audio, n_steps=-2))
        
        if augmentation_type in ['noise', 'all']:
            augmented.append(self.add_noise(audio, noise_factor=0.005))
        
        return augmented
    
    def preprocess_audio(self, filepath: str, augment: bool = False) -> Tuple[list, int]:
        """
        Complete preprocessing pipeline.
        
        Args:
            filepath: Path to audio file
            augment: Whether to augment audio
            
        Returns:
            Tuple of (list of audio signals, sample_rate)
        """
        audio, sr = self.load_audio(filepath)
        if audio is None:
            return None, None
        
        audio = self.normalize_audio(audio)
        audio = self.trim_silence(audio)
        
        if augment:
            return self.augment_audio(audio), sr
        else:
            return [audio], sr
