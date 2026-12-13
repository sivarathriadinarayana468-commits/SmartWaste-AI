import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import tensorflow as tf

from src.config import (
    CLASS_LABELS_PATH,
    CONFIDENCE_THRESHOLD,
    IMG_HEIGHT,
    IMG_WIDTH,
    MOBILENET_MODEL_PATH,
)
from src.plastic_classifier import predict_plastic_condition
from src.recycling_advisor import get_recycling_advice


def load_class_labels(labels_path: Path = CLASS_LABELS_PATH) -> List[str]:
    """Load ordered class labels from JSON."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Class labels file not found at {labels_path}")

    with labels_path.open("r", encoding="utf-8") as f:
        label_map = json.load(f)

    return [label_map[str(i)] for i in range(len(label_map))]


def predict_waste_image(
    image: Image.Image,
    model_path: Path = MOBILENET_MODEL_PATH,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Dict[str, object]:
    """Run MobileNetV2 waste classification and recycling advice."""

    if not model_path.exists():
        return {
            "model_available": False,
            "error": f"MobileNetV2 model not found at '{model_path}'.",
        }

    class_names = load_class_labels()

    try:
        model = tf.keras.models.load_model(model_path)

        rgb_image = image.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = np.asarray(rgb_image, dtype=np.float32) / 255.0
        input_batch = np.expand_dims(img_array, axis=0)

        probs = model.predict(input_batch, verbose=0)[0]

        if len(probs) != len(class_names):
            raise ValueError("Model output classes do not match class labels.")

        best_idx = int(np.argmax(probs))
        predicted_category = class_names[best_idx]

        confidence_pct = round(float(probs[best_idx]) * 100.0, 2)
        is_low_confidence = float(probs[best_idx]) < confidence_threshold

        prob_distribution = {
            class_names[i]: round(float(probs[i]) * 100.0, 2)
            for i in range(len(class_names))
        }

        plastic_info = None
        plastic_condition_label = None

        if predicted_category.lower() == "plastic":
            plastic_info = predict_plastic_condition(image)
            plastic_condition_label = plastic_info.get("condition")

        advice = get_recycling_advice(
            category=predicted_category,
            plastic_condition=plastic_condition_label,
        )

        return {
            "model_available": True,
            "predicted_category": predicted_category,
            "confidence": confidence_pct,
            "is_low_confidence": is_low_confidence,
            "probabilities": prob_distribution,
            "plastic_condition": plastic_info,
            "recycling_advice": advice,
        }

    except Exception as exc:
        return {
            "model_available": False,
            "error": f"Prediction failed: {exc}",
        }
