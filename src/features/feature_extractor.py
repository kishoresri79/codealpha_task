"""
Feature extraction module for emotion recognition
"""
import librosa
import numpy as np
from typing import Dict, Tuple


class FeatureExtractor:
    """Extract audio features for emotion recognition."""
    
    def __init__(self, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512):
        """
        Initialize feature extractor.
        
        Args:
            sample_rate: Sample rate (Hz)
            n_fft: FFT window size
            hop_length: Hop length for STFT
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """
        Extract MFCC (Mel-Frequency Cepstral Coefficients).
        
        Args:
            audio: Audio signal
            n_mfcc: Number of MFCC coefficients
            
        Returns:
            MFCC features (n_mfcc, time_steps)
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return mfcc
    
    def extract_mel_spectrogram(self, audio: np.ndarray, n_mels: int = 128) -> np.ndarray:
        """
        Extract Mel-Spectrogram.
        
        Args:
            audio: Audio signal
            n_mels: Number of Mel bands
            
        Returns:
            Mel-Spectrogram (n_mels, time_steps)
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=n_mels
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Chroma STFT features.
        
        Args:
            audio: Audio signal
            
        Returns:
            Chroma features (12, time_steps)
        """
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return chroma
    
    def extract_zero_crossing_rate(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Zero-Crossing Rate.
        
        Args:
            audio: Audio signal
            
        Returns:
            Zero-crossing rate (1, time_steps)
        """
        zcr = librosa.feature.zero_crossing_rate(
            y=audio,
            hop_length=self.hop_length
        )
        return zcr
    
    def extract_spectral_centroid(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Spectral Centroid.
        
        Args:
            audio: Audio signal
            
        Returns:
            Spectral centroid (1, time_steps)
        """
        spec_centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return spec_centroid
    
    def extract_spectral_rolloff(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Spectral Rolloff.
        
        Args:
            audio: Audio signal
            
        Returns:
            Spectral rolloff (1, time_steps)
        """
        spec_rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return spec_rolloff
    
    def extract_all_features(self, audio: np.ndarray, features_list: list = None) -> Dict[str, np.ndarray]:
        """
        Extract multiple features from audio.
        
        Args:
            audio: Audio signal
            features_list: List of features to extract (None = all)
            
        Returns:
            Dictionary of features
        """
        if features_list is None:
            features_list = ['mfcc', 'mel_spec', 'chroma', 'zcr', 'spectral_centroid', 'spectral_rolloff']
        
        features = {}
        
        if 'mfcc' in features_list:
            features['mfcc'] = self.extract_mfcc(audio)
        
        if 'mel_spec' in features_list:
            features['mel_spec'] = self.extract_mel_spectrogram(audio)
        
        if 'chroma' in features_list:
            features['chroma'] = self.extract_chroma(audio)
        
        if 'zcr' in features_list:
            features['zcr'] = self.extract_zero_crossing_rate(audio)
        
        if 'spectral_centroid' in features_list:
            features['spectral_centroid'] = self.extract_spectral_centroid(audio)
        
        if 'spectral_rolloff' in features_list:
            features['spectral_rolloff'] = self.extract_spectral_rolloff(audio)
        
        return features
    
    def get_statistical_features(self, feature_array: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from feature array.
        
        Args:
            feature_array: Feature array (n_features, time_steps)
            
        Returns:
            Statistical features (mean, std, min, max for each feature)
        """
        mean = np.mean(feature_array, axis=1)
        std = np.std(feature_array, axis=1)
        min_val = np.min(feature_array, axis=1)
        max_val = np.max(feature_array, axis=1)
        
        return np.concatenate([mean, std, min_val, max_val])
