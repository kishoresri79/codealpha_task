"""
Example script: Load and preprocess audio from real dataset
This script demonstrates how to:
1. Load audio files from a dataset
2. Extract features
3. Create train/val/test splits
4. Save processed data
"""

import os
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.abspath('.'))

from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.utils.data_manager import DataManager
from src.utils.helpers import normalize_array


def process_dataset(data_dir: str, dataset_type: str = 'ravdess',
                   output_dir: str = 'data/processed'):
    """
    Process audio dataset and extract features.
    
    Args:
        data_dir: Directory containing audio files
        dataset_type: 'ravdess', 'tess', or 'emodb'
        output_dir: Directory to save processed features
    """
    
    print(f"Processing {dataset_type.upper()} dataset from {data_dir}")
    print("=" * 70)
    
    # ========================================================================
    # 1. LOAD DATASET
    # ========================================================================
    print("\n[1] Loading dataset files...")
    
    dataset = DataManager.load_dataset_files(data_dir, dataset_type=dataset_type)
    
    if not dataset:
        print(f"No audio files found in {data_dir}")
        return
    
    print(f"✓ Found {len(dataset)} audio files")
    
    # Count files per emotion
    emotion_counts = {}
    emotion_labels = [
        'neutral', 'calm', 'happy', 'sad',
        'angry', 'fearful', 'disgust', 'surprised'
    ]
    
    for item in dataset:
        emotion = emotion_labels[item['emotion']]
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    print("✓ Files per emotion:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"    {emotion:12s}: {count:3d} files")
    
    # ========================================================================
    # 2. CREATE SPLITS
    # ========================================================================
    print("\n[2] Creating train/val/test splits...")
    
    splits = DataManager.create_dataset_splits(
        dataset,
        split_ratio=(0.7, 0.15, 0.15),
        random_state=42
    )
    
    print(f"✓ Train: {len(splits['train'])} files")
    print(f"✓ Val:   {len(splits['val'])} files")
    print(f"✓ Test:  {len(splits['test'])} files")
    
    # ========================================================================
    # 3. EXTRACT FEATURES
    # ========================================================================
    print("\n[3] Extracting features from audio files...")
    
    processor = AudioProcessor(sample_rate=22050)
    extractor = FeatureExtractor(sample_rate=22050)
    
    all_features = []
    all_labels = []
    failed_files = 0
    
    for split_name, split_data in splits.items():
        print(f"\n  Processing {split_name} split...")
        features_list = []
        labels_list = []
        
        for idx, item in enumerate(split_data):
            if (idx + 1) % 10 == 0:
                print(f"    Processed {idx + 1}/{len(split_data)} files...", end='\r')
            
            try:
                # Load and preprocess audio
                audio, sr = processor.load_audio(item['filepath'])
                
                if audio is None:
                    failed_files += 1
                    continue
                
                audio = processor.normalize_audio(audio)
                audio = processor.trim_silence(audio)
                
                # Extract MFCC features
                mfcc = extractor.extract_mfcc(audio, n_mfcc=13)
                
                # Get statistical features (mean, std, min, max)
                stats = extractor.get_statistical_features(mfcc)
                
                features_list.append(stats)
                labels_list.append(item['emotion'])
                
            except Exception as e:
                print(f"\n    ⚠ Error processing {item['filename']}: {str(e)}")
                failed_files += 1
        
        print(f"    ✓ Processed {len(features_list)} files from {split_name} split")
        
        all_features.append(np.array(features_list))
        all_labels.append(np.array(labels_list))
    
    print(f"\n✓ Feature extraction complete ({failed_files} files failed)")
    
    # ========================================================================
    # 4. NORMALIZE AND SAVE
    # ========================================================================
    print("\n[4] Normalizing and saving features...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Normalize all features together (using training set statistics)
    train_mean = np.mean(all_features[0], axis=0)
    train_std = np.std(all_features[0], axis=0)
    
    for split_name, split_features in zip(['train', 'val', 'test'], all_features):
        normalized = (split_features - train_mean) / (train_std + 1e-8)
        
        DataManager.save_feature_dataset(
            normalized,
            np.array(all_labels[['train', 'val', 'test'].index(split_name)]),
            os.path.join(output_dir, f'{dataset_type}_{split_name}_features.npz'),
            metadata={
                'dataset_type': dataset_type,
                'split': split_name,
                'n_features': normalized.shape[1],
                'emotion_labels': [
                    'neutral', 'calm', 'happy', 'sad',
                    'angry', 'fearful', 'disgust', 'surprised'
                ]
            }
        )
        
        print(f"✓ Saved {split_name} features: {normalized.shape}")
    
    print("\n" + "=" * 70)
    print("Dataset processing complete!")
    print(f"Processed data saved to: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    # Example usage
    # Modify these paths to match your dataset location
    
    # RAVDESS example
    # process_dataset(
    #     data_dir='data/raw/RAVDESS',
    #     dataset_type='ravdess',
    #     output_dir='data/processed'
    # )
    
    # TESS example
    # process_dataset(
    #     data_dir='data/raw/TESS',
    #     dataset_type='tess',
    #     output_dir='data/processed'
    # )
    
    # EMO-DB example
    # process_dataset(
    #     data_dir='data/raw/EMODB',
    #     dataset_type='emodb',
    #     output_dir='data/processed'
    # )
    
    print("Dataset processing script loaded.")
    print("\nTo process a dataset, uncomment the example usage in the __main__ section")
    print("and specify the correct paths to your audio data.")
