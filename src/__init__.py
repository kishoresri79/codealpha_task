"""
Emotion Recognition from Speech - Main Package
"""

__version__ = "1.0.0"
__author__ = "CodeAlpha"

from src.preprocessing.audio_processor import AudioProcessor
from src.features.feature_extractor import FeatureExtractor
from src.models.emotion_models import EmotionRecognitionModel
from src.training.trainer import ModelTrainer
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import *

__all__ = [
    'AudioProcessor',
    'FeatureExtractor',
    'EmotionRecognitionModel',
    'ModelTrainer',
    'Evaluator'
]
