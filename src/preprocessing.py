import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
import tensorflow as tf

from src.config import (
    ALLOWED_EXTENSIONS,
    BATCH_SIZE,
    CLASS_LABELS_PATH,
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    IMG_HEIGHT,
    IMG_WIDTH,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

ImageFile.LOAD_TRUNCATED_IMAGES = False


def compute_file_md5(file_path: Path) -> str:
    """Compute MD5 hash of a file to detect exact duplicates."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_and_collect_images(source_dir: Path) -> Tuple[Dict[str, List[Path]], List[str], int]:
    """
    Scan category subfolders in source_dir, verify image integrity,
    skip exact duplicates within the scan, and report corrupted files.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    category_images: Dict[str, List[Path]] = {}
    corrupted_files: List[str] = []
    seen_hashes = set()
    duplicates_skipped = 0

    subdirs = sorted([p for p in source_dir.iterdir() if p.is_dir()])
    for subdir in subdirs:
        cat_name = subdir.name
        valid_paths: List[Path] = []

        for file_path in sorted(subdir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    img.convert("RGB")
            except Exception as exc:
                corrupted_files.append(f"{file_path}: {exc}")
                continue

            file_hash = compute_file_md5(file_path)
            if file_hash in seen_hashes:
                duplicates_skipped += 1
                continue

            seen_hashes.add(file_hash)
            valid_paths.append(file_path)

        if valid_paths:
            category_images[cat_name] = valid_paths

    return category_images, corrupted_files, duplicates_skipped


def prepare_split_dataset(
    source_dir: Path = DATASET_RAW_DIR,
    output_dir: Path = DATASET_PROCESSED_DIR,
) -> Dict[str, object]:
    """
    Split verified images into train (70%), val (15%), and test (15%) folders
    and save class label mapping to class_labels.json.
    """
    category_images, corrupted, duplicates_skipped = verify_and_collect_images(source_dir)
    if not category_images:
        raise ValueError(f"No valid images found under {source_dir}")

    class_names = sorted(category_images.keys())
    label_map = {idx: name for idx, name in enumerate(class_names)}
    CLASS_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CLASS_LABELS_PATH.open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    all_paths: List[Path] = []
    all_labels: List[str] = []
    for cat in class_names:
        for p in category_images[cat]:
            all_paths.append(p)
            all_labels.append(cat)

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=TEST_RATIO,
        stratify=all_labels,
        random_state=RANDOM_SEED,
    )

    val_relative_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=val_relative_size,
        stratify=train_val_labels,
        random_state=RANDOM_SEED,
    )

    splits = {
        "train": list(zip(train_paths, train_labels)),
        "val": list(zip(val_paths, val_labels)),
        "test": list(zip(test_paths, test_labels)),
    }

    if output_dir.exists():
        shutil.rmtree(output_dir)

    counts = {split: {cat: 0 for cat in class_names} for split in splits}

    for split_name, items in splits.items():
        for src_path, cat_name in items:
            dest_folder = output_dir / split_name / cat_name
            dest_folder.mkdir(parents=True, exist_ok=True)
            unique_name = f"{compute_file_md5(src_path)[:10]}_{src_path.name}"
            shutil.copy2(src_path, dest_folder / unique_name)
            counts[split_name][cat_name] += 1

    return {
        "classes": class_names,
        "counts": counts,
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted,
        "duplicates_skipped": duplicates_skipped,
    }


def preprocess_image_tensor(image_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image, convert to RGB, resize to 224x224, and normalize pixel values to [0, 1]."""
    image_bytes = tf.io.read_file(image_path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def get_augmentation_layer() -> tf.keras.Sequential:
    """Data augmentation applied ONLY to the training dataset."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )


def build_tf_dataset(
    split_dir: Path,
    class_names: List[str],
    batch_size: int = BATCH_SIZE,
    augment: bool = False,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Create a TensorFlow Dataset from processed split directory."""
    file_paths: List[str] = []
    labels: List[int] = []

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for cat in class_names:
        cat_dir = split_dir / cat
        if not cat_dir.exists():
            continue
        for file_path in sorted(cat_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in ALLOWED_EXTENSIONS:
                file_paths.append(str(file_path))
                labels.append(class_to_idx[cat])

    if not file_paths:
        raise ValueError(f"No images found in {split_dir}")

    one_hot_labels = tf.one_hot(labels, depth=len(class_names))
    ds = tf.data.Dataset.from_tensor_slices((file_paths, one_hot_labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    ds = ds.map(preprocess_image_tensor, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augment:
        aug_layer = get_augmentation_layer()
        ds = ds.map(lambda x, y: (aug_layer(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    summary = prepare_split_dataset()
    print("Dataset preparation summary:")
    print(json.dumps(summary, indent=2))
