import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    CLASS_LABELS_PATH,
    DATASET_PROCESSED_DIR,
    FIGURES_DIR,
    WASTE_MODEL_PATH,
)
from src.preprocessing import build_tf_dataset


def plot_training_curves(history: Dict[str, List[float]], output_dir: Path = FIGURES_DIR) -> Path:
    """Plot training and validation accuracy and loss curves."""
    output_dir.mkdir(parents=True, exist_ok=True)

    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs_range, acc, label="Training Accuracy")
    ax1.plot(epochs_range, val_acc, label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_range, loss, label="Training Loss")
    ax2.plot(epochs_range, val_loss, label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path = output_dir / "training_metrics.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], output_dir: Path = FIGURES_DIR
) -> Path:
    """Plot and save the confusion matrix heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix - Waste Classification")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()

    save_path = output_dir / "confusion_matrix.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def evaluate_waste_model(
    model_path: Path = WASTE_MODEL_PATH,
    test_dir: Path = DATASET_PROCESSED_DIR / "test",
) -> Dict[str, object]:
    """Evaluate trained waste classification model on the test set."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")
    if not CLASS_LABELS_PATH.exists():
        raise FileNotFoundError(f"Class labels file not found at {CLASS_LABELS_PATH}")

    with CLASS_LABELS_PATH.open("r", encoding="utf-8") as f:
        label_map = json.load(f)
    class_names = [label_map[str(i)] for i in range(len(label_map))]

    model = tf.keras.models.load_model(model_path)
    test_ds = build_tf_dataset(test_dir, class_names, batch_size=BATCH_SIZE, augment=False, shuffle=False)

    y_true_list = []
    y_pred_list = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true_list.extend(np.argmax(labels.numpy(), axis=1))
        y_pred_list.extend(np.argmax(probs, axis=1))

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    acc = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    cm_path = plot_confusion_matrix(cm, class_names)

    history_path = model_path.parent / "waste_training_history.json"
    curves_path = None
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as f:
            history_data = json.load(f)
        curves_path = plot_training_curves(history_data)

    metrics_summary = {
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "confusion_matrix_path": str(cm_path),
        "training_curves_path": str(curves_path) if curves_path else None,
        "classification_report": report_dict,
    }

    report_path = model_path.parent / "evaluation_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary


if __name__ == "__main__":
    results = evaluate_waste_model()
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision_weighted']:.4f}")
    print(f"Recall   : {results['recall_weighted']:.4f}")
    print(f"F1-score : {results['f1_weighted']:.4f}")
