"""
Data loading and management utilities
"""
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import json


class DataManager:
    """Manage data loading and preprocessing for different datasets."""
    
    EMOTION_MAP = {
        'ravdess': {
            1: 'neutral',
            2: 'calm',
            3: 'happy',
            4: 'sad',
            5: 'angry',
            6: 'fearful',
            7: 'disgust',
            8: 'surprised'
        },
        'tess': {
            'angry': 4,
            'disgust': 6,
            'fearful': 5,
            'happy': 2,
            'neutral': 0,
            'ps': 7,  # pleasant surprise
            'sad': 3
        },
        'emodb': {
            'a': 4,  # angry
            'b': 1,  # boredom (calm)
            'd': 6,  # disgust
            'f': 5,  # fear (fearful)
            'h': 2,  # happy
            'l': 1,  # low (calm/neutral)
            'n': 0,  # neutral
            'w': 3   # sad (weeping)
        }
    }
    
    @staticmethod
    def get_ravdess_emotion(filename: str) -> int:
        """
        Extract emotion label from RAVDESS filename.
        RAVDESS filename format: Actor_##_Modality_EmotionIntensity_Statement_Repetition_Actor.wav
        """
        parts = filename.replace('.wav', '').split('_')
        if len(parts) >= 3:
            emotion_code = int(parts[2])
            return DataManager.EMOTION_MAP['ravdess'].get(emotion_code, -1)
        return -1
    
    @staticmethod
    def get_tess_emotion(filename: str) -> int:
        """
        Extract emotion label from TESS filename.
        TESS filename format: [YAF|JE]_Sentence_EmotionLabel.wav
        """
        # Extract emotion label from filename
        for emotion, code in DataManager.EMOTION_MAP['tess'].items():
            if emotion in filename.lower():
                return code
        return -1
    
    @staticmethod
    def get_emodb_emotion(filename: str) -> int:
        """
        Extract emotion label from EMO-DB filename.
        EMO-DB filename format: Emo##_EmotionCode.wav
        """
        if len(filename) >= 4:
            emotion_code = filename[3]
            return DataManager.EMOTION_MAP['emodb'].get(emotion_code, -1)
        return -1
    
    @staticmethod
    def load_dataset_files(data_dir: str, dataset_type: str = 'ravdess') -> List[Dict]:
        """
        Load audio files and labels from dataset directory.
        
        Args:
            data_dir: Directory containing audio files
            dataset_type: 'ravdess', 'tess', or 'emodb'
            
        Returns:
            List of dictionaries with 'filepath' and 'emotion' keys
        """
        dataset = []
        
        if not os.path.exists(data_dir):
            print(f"Directory not found: {data_dir}")
            return dataset
        
        audio_extensions = {'.wav', '.mp3', '.flac', '.ogg'}
        
        for filename in os.listdir(data_dir):
            if os.path.splitext(filename)[1].lower() not in audio_extensions:
                continue
            
            filepath = os.path.join(data_dir, filename)
            
            if dataset_type == 'ravdess':
                emotion = DataManager.get_ravdess_emotion(filename)
            elif dataset_type == 'tess':
                emotion = DataManager.get_tess_emotion(filename)
            elif dataset_type == 'emodb':
                emotion = DataManager.get_emodb_emotion(filename)
            else:
                print(f"Unknown dataset type: {dataset_type}")
                continue
            
            if emotion != -1:
                dataset.append({
                    'filepath': filepath,
                    'emotion': emotion,
                    'filename': filename
                })
        
        return dataset
    
    @staticmethod
    def save_feature_dataset(features: np.ndarray, labels: np.ndarray,
                            filepath: str, metadata: Dict = None) -> None:
        """Save features and labels to NPZ file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if metadata is None:
            metadata = {}
        
        np.savez(
            filepath,
            features=features,
            labels=labels,
            metadata=metadata
        )
        print(f"Dataset saved to {filepath}")
    
    @staticmethod
    def load_feature_dataset(filepath: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Load features and labels from NPZ file."""
        data = np.load(filepath, allow_pickle=True)
        
        features = data['features']
        labels = data['labels']
        metadata = data['metadata'].item() if 'metadata' in data else {}
        
        return features, labels, metadata
    
    @staticmethod
    def create_dataset_splits(dataset: List[Dict], split_ratio: Tuple = (0.7, 0.15, 0.15),
                             random_state: int = 42) -> Dict:
        """
        Create train/val/test splits from dataset.
        
        Args:
            dataset: List of dataset dictionaries
            split_ratio: Tuple of (train, val, test) ratios
            random_state: Random seed
            
        Returns:
            Dictionary with train, val, test splits
        """
        np.random.seed(random_state)
        indices = np.random.permutation(len(dataset))
        
        train_size = int(len(dataset) * split_ratio[0])
        val_size = int(len(dataset) * split_ratio[1])
        
        train_idx = indices[:train_size]
        val_idx = indices[train_size:train_size + val_size]
        test_idx = indices[train_size + val_size:]
        
        return {
            'train': [dataset[i] for i in train_idx],
            'val': [dataset[i] for i in val_idx],
            'test': [dataset[i] for i in test_idx]
        }
