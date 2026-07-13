"""
Utility functions for emotion recognition project
"""
import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple


def create_directories(base_path: str, dirs: List[str]) -> None:
    """Create multiple directories if they don't exist."""
    for dir_name in dirs:
        dir_path = os.path.join(base_path, dir_name)
        os.makedirs(dir_path, exist_ok=True)


def save_config(config: Dict, filepath: str) -> None:
    """Save configuration dictionary to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=4)


def load_config(filepath: str) -> Dict:
    """Load configuration from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def get_emotion_label(emotion_str: str) -> int:
    """Convert emotion string to numeric label."""
    emotion_map = {
        'neutral': 0,
        'calm': 1,
        'happy': 2,
        'sad': 3,
        'angry': 4,
        'fearful': 5,
        'disgust': 6,
        'surprised': 7
    }
    return emotion_map.get(emotion_str.lower(), -1)


def get_emotion_name(label: int) -> str:
    """Convert numeric label to emotion name."""
    label_map = {
        0: 'neutral',
        1: 'calm',
        2: 'happy',
        3: 'sad',
        4: 'angry',
        5: 'fearful',
        6: 'disgust',
        7: 'surprised'
    }
    return label_map.get(label, 'unknown')


def normalize_array(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """Normalize array to zero mean and unit variance."""
    mean = np.mean(arr, axis=axis, keepdims=True)
    std = np.std(arr, axis=axis, keepdims=True)
    return (arr - mean) / (std + 1e-8)


def split_data(data: List, labels: List, split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15), 
               random_state: int = 42) -> Tuple[List, List, List, List, List, List]:
    """Split data into train, validation, and test sets."""
    np.random.seed(random_state)
    indices = np.random.permutation(len(data))
    
    train_size = int(len(data) * split_ratio[0])
    val_size = int(len(data) * split_ratio[1])
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    train_data = [data[i] for i in train_idx]
    val_data = [data[i] for i in val_idx]
    test_data = [data[i] for i in test_idx]
    
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]
    test_labels = [labels[i] for i in test_idx]
    
    return train_data, val_data, test_data, train_labels, val_labels, test_labels


def create_splits_file(splits: Dict, filepath: str) -> None:
    """Save data splits to file."""
    with open(filepath, 'w') as f:
        json.dump(splits, f, indent=4)
