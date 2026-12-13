from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image
import tensorflow as tf

from src.config import (
    IMG_HEIGHT,
    IMG_WIDTH,
    PLASTIC_CONDITION_CLASSES,
    PLASTIC_CONDITION_THRESHOLD,
    PLASTIC_MODEL_PATH,
)


def prepare_single_image_array(image: Image.Image) -> np.ndarray:
    """Resize PIL image to 224x224 RGB and normalize to [0, 1]."""
    rgb_img = image.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_plastic_condition(
    image: Image.Image,
    model_path: Path = PLASTIC_MODEL_PATH,
    threshold: float = PLASTIC_CONDITION_THRESHOLD,
) -> Dict[str, object]:
    """
    Predict whether a plastic image is Clean Plastic or Dirty Plastic.
    Returns an uncertain status when model is unavailable or confidence is low.
    """
    if not model_path.exists():
        return {
            "status": "unavailable",
            "condition": "Uncertain",
            "confidence": None,
            "message": (
                "Plastic condition model is not trained/available yet. "
                "Please prepare a labelled Clean vs. Dirty Plastic dataset and train "
                "plastic_condition_classifier.keras first."
            ),
        }

    try:
        model = tf.keras.models.load_model(model_path)
        batch = prepare_single_image_array(image)
        raw_pred = model.predict(batch, verbose=0)

        if raw_pred.shape[-1] == 1:
            prob_dirty = float(raw_pred[0][0])
            prob_clean = 1.0 - prob_dirty
        else:
            prob_clean = float(raw_pred[0][0])
            prob_dirty = float(raw_pred[0][1]) if raw_pred.shape[-1] > 1 else 1.0 - prob_clean

        if prob_clean >= prob_dirty:
            chosen_label = PLASTIC_CONDITION_CLASSES[0]
            confidence = prob_clean
        else:
            chosen_label = PLASTIC_CONDITION_CLASSES[1]
            confidence = prob_dirty

        if confidence < threshold:
            return {
                "status": "uncertain",
                "condition": "Uncertain",
                "confidence": round(confidence * 100, 2),
                "probabilities": {
                    "Clean Plastic": round(prob_clean * 100, 2),
                    "Dirty Plastic": round(prob_dirty * 100, 2),
                },
                "message": (
                    "Insufficient evidence to confidently classify clean vs. dirty plastic. "
                    "Inspect the item manually before recycling."
                ),
            }

        return {
            "status": "confident",
            "condition": chosen_label,
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "Clean Plastic": round(prob_clean * 100, 2),
                "Dirty Plastic": round(prob_dirty * 100, 2),
            },
            "message": "",
        }
    except Exception as exc:
        return {
            "status": "error",
            "condition": "Uncertain",
            "confidence": None,
            "message": f"Plastic condition inference error: {exc}",
        }
