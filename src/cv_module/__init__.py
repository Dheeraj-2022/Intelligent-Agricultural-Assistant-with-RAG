"""Computer vision module for crop disease classification."""

from .model import DiseaseClassifier, Prediction, load_image

__all__ = ["DiseaseClassifier", "Prediction", "load_image"]
