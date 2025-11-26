"""Inference utilities for plant disease classification.

This module exposes a ``DiseaseClassifier`` wrapper around a ResNet18
backbone. It handles model construction, weight loading, preprocessing,
and prediction, and provides helpers for loading images from bytes or
paths. The class is designed for fast CPU inference but will use CUDA
when available.

Expected weight location
------------------------
By default the classifier looks for fine-tuned weights at
``models/disease_model/resnet18.pth`` relative to the project root. If
missing, the network falls back to ImageNet weights so the pipeline
remains functional.
"""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

# Predefined list of disease classes. Extend as needed when retraining.
CLASSES: List[str] = [
    # Tomato diseases
    "tomato_septoria_leaf_spot",
    "tomato_early_blight",
    "tomato_late_blight",
    # Potato diseases
    "potato_early_blight",
    "potato_late_blight",
    "potato_common_scab",
    # Maize diseases
    "maize_northern_leaf_blight",
    "maize_gray_leaf_spot",
    "maize_common_rust",
    # Wheat diseases
    "wheat_leaf_rust",
    "wheat_stem_rust",
    "wheat_powdery_mildew",
    # Rice diseases
    "rice_blast",
    "rice_sheath_blight",
    "rice_bacterial_leaf_blight",
]


@dataclass
class Prediction:
    """Single model prediction with label and probability."""

    label: str
    score: float


def load_image(image_bytes: bytes) -> Image.Image:
    """Load raw image bytes into a validated RGB PIL image."""

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return img.convert("RGB")
    except Exception as exc:  # pragma: no cover - depends on PIL internals
        raise ValueError("Uploaded file is not a valid image.") from exc


class DiseaseClassifier:
    """Wrapper around a CNN for plant disease classification."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        """Initialise the classifier and load weights.

        Parameters
        ----------
        weights_path: optional
            Path to a fine-tuned state dict. Defaults to
            ``models/disease_model/resnet18.pth``.
        device: optional
            Torch device string. Defaults to CUDA when available.
        class_names: optional
            Custom class list; otherwise ``CLASSES`` is used.
        """

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve weights path early to attempt loading class metadata.
        self.weights_path = weights_path or self._default_weights_path()
        inferred_classes = self._load_class_names(self.weights_path)
        self.class_names: List[str] = list(class_names) if class_names else inferred_classes
        self.num_classes = len(self.class_names)

        self.model = self._build_model()
        self._load_weights(self.weights_path)
        self.model.eval()

        self.preprocess = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _default_weights_path(self) -> str:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        return os.path.join(project_root, "models", "disease_model", "resnet18.pth")

    def _load_class_names(self, weights_path: str) -> List[str]:
        """Try to load class names saved alongside model weights."""

        metadata_path = os.path.join(os.path.dirname(weights_path), "classes.json")
        if os.path.exists(metadata_path):
            try:
                import json

                with open(metadata_path, "r", encoding="utf-8") as f:
                    names = json.load(f)
                if isinstance(names, list) and all(isinstance(n, str) for n in names):
                    return list(names)
            except Exception as exc:  # pragma: no cover - best-effort metadata
                logger.warning("Failed to load class names from %s: %s", metadata_path, exc)
        return list(CLASSES)

    def _build_model(self) -> nn.Module:
        """Construct the backbone and classification head."""

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, self.num_classes)
        model.to(self.device)
        return model

    def _load_weights(self, weights_path: Optional[str]) -> None:
        """Load fine-tuned weights if available; fall back gracefully."""

        candidate = weights_path or self._default_weights_path()
        if not os.path.exists(candidate):
            logger.info("No custom weights found at %s; using ImageNet weights.", candidate)
            return

        try:
            state_dict = torch.load(candidate, map_location=self.device)
            if any(key.startswith("module.") for key in state_dict.keys()):
                state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
            self.model.load_state_dict(state_dict, strict=False)
            logger.info("Loaded disease model weights from %s", candidate)
        except Exception as exc:  # pragma: no cover - log and continue with defaults
            logger.warning("Failed to load custom weights from %s: %s", candidate, exc)

    def _prepare_tensor(self, image: Image.Image) -> torch.Tensor:
        """Validate and preprocess a PIL image for inference."""

        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.preprocess(image).unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image, topk: int = 3) -> Tuple[List[str], List[float]]:
        """Predict disease labels for a PIL image."""

        if topk < 1:
            raise ValueError("topk must be >= 1")

        tensor = self._prepare_tensor(image)
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)
            top_probs, top_indices = probabilities.topk(min(topk, self.num_classes))

        classes = [self.class_names[idx] for idx in top_indices.cpu().tolist()]
        probs = top_probs.cpu().tolist()
        return classes, probs

    def predict_from_bytes(self, image_bytes: bytes, topk: int = 3) -> Tuple[List[str], List[float]]:
        """Predict directly from raw image bytes."""

        image = load_image(image_bytes)
        return self.predict(image, topk=topk)

    def predict_with_scores(self, image: Image.Image, topk: int = 3) -> List[Prediction]:
        """Return predictions as a list of ``Prediction`` objects."""

        labels, scores = self.predict(image, topk=topk)
        return [Prediction(label=label, score=score) for label, score in zip(labels, scores)]


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="Predict disease from an image")
    parser.add_argument("image_path", help="Path to an image file")
    parser.add_argument("--weights", default=None, help="Path to custom weights (optional)")
    parser.add_argument("--topk", type=int, default=3, help="Number of top predictions to show")
    args = parser.parse_args()

    classifier = DiseaseClassifier(weights_path=args.weights)
    img = Image.open(args.image_path).convert("RGB")
    preds, scores = classifier.predict(img, topk=args.topk)
    for label, score in zip(preds, scores):
        print(f"{label}: {score:.4f}")
