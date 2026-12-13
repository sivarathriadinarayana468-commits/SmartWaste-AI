import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import (
    BATCH_SIZE,
    CLASS_LABELS_PATH,
    DATASET_PROCESSED_DIR,
    EPOCHS,
    IMG_CHANNELS,
    IMG_HEIGHT,
    IMG_WIDTH,
    LEARNING_RATE,
    PLASTIC_CONDITION_CLASSES,
    PLASTIC_MODEL_PATH,
    WASTE_MODEL_PATH,
)
from src.preprocessing import build_tf_dataset


def build_cnn_model(num_classes: int, binary_mode: bool = False) -> tf.keras.Model:
    """Build a Convolutional Neural Network for image classification."""
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    if binary_mode:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss_fn = "binary_crossentropy"
        metrics = ["accuracy"]
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss_fn = "categorical_crossentropy"
        metrics = ["accuracy"]

    model = models.Model(inputs=inputs, outputs=outputs, name="SmartWasteCNN")
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
    return model


def train_waste_classifier(
    processed_dir: Path = DATASET_PROCESSED_DIR,
    model_save_path: Path = WASTE_MODEL_PATH,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Train the main waste category classifier and save the best model."""
    if not CLASS_LABELS_PATH.exists():
        raise FileNotFoundError(
            f"{CLASS_LABELS_PATH} not found. Run src/preprocessing.py first."
        )

    with CLASS_LABELS_PATH.open("r", encoding="utf-8") as f:
        label_map = json.load(f)

    class_names = [label_map[str(i)] for i in range(len(label_map))]

    train_ds = build_tf_dataset(
        processed_dir / "train", class_names, batch_size=batch_size, augment=True, shuffle=True
    )
    val_ds = build_tf_dataset(
        processed_dir / "val", class_names, batch_size=batch_size, augment=False, shuffle=False
    )

    model = build_cnn_model(num_classes=len(class_names), binary_mode=False)
    model.summary()

    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    history_path = model_save_path.parent / "waste_training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)

    return history.history


def train_plastic_condition_classifier(
    plastic_processed_dir: Path,
    model_save_path: Path = PLASTIC_MODEL_PATH,
    epochs: int = 15,
    batch_size: int = 16,
) -> dict:
    """
    Train a separate binary CNN classifier for Clean Plastic vs. Dirty Plastic.
    Expects plastic_processed_dir/{train,val}/{Clean Plastic,Dirty Plastic}.
    """
    train_ds = build_tf_dataset(
        plastic_processed_dir / "train",
        PLASTIC_CONDITION_CLASSES,
        batch_size=batch_size,
        augment=True,
        shuffle=True,
    )
    val_ds = build_tf_dataset(
        plastic_processed_dir / "val",
        PLASTIC_CONDITION_CLASSES,
        batch_size=batch_size,
        augment=False,
        shuffle=False,
    )

    train_bin = train_ds.map(lambda x, y: (x, tf.cast(tf.argmax(y, axis=-1), tf.float32)))
    val_bin = val_ds.map(lambda x, y: (x, tf.cast(tf.argmax(y, axis=-1), tf.float32)))

    model = build_cnn_model(num_classes=2, binary_mode=True)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_bin,
        validation_data=val_bin,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history.history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SmartWaste AI CNN models")
    parser.add_argument("--mode", choices=["waste", "plastic"], default="waste")
    parser.add_argument("--plastic-dir", type=str, default="dataset/plastic_processed")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    if args.mode == "waste":
        train_waste_classifier(epochs=args.epochs)
    else:
        train_plastic_condition_classifier(
            plastic_processed_dir=Path(args.plastic_dir),
            epochs=args.epochs,
        )
