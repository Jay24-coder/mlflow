import argparse
import os
import random
from typing import List, Tuple

import mlflow.tensorflow  # type: ignore
import numpy as np
from PIL import Image
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, Dropout
from keras.models import Sequential
from keras.optimizers import Adam
from keras.utils import load_img
from sklearn.model_selection import train_test_split


def load_images_from_dirs(
    directories: List[str],
    target_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load images from provided directories expecting binary classes under
    subfolders named `cats` and `dogs`.

    The function mirrors the logic used in the original notebook: it scans
    both the training and test folders, validates images, converts them to the
    requested size, assigns labels (cat=0, dog=1), shuffles, and returns numpy
    arrays for data and labels.
    """
    images_and_labels: List[Tuple[np.ndarray, int]] = []
    class_to_label = {"cats": 0, "dogs": 1}

    for base_dir in directories:
        if not os.path.isdir(base_dir):
            continue
        for category in os.listdir(base_dir):
            if category not in class_to_label:
                continue
            category_dir = os.path.join(base_dir, category)
            if not os.path.isdir(category_dir):
                continue
            for image_name in os.listdir(category_dir):
                img_path = os.path.join(category_dir, image_name)
                try:
                    # Validate readable image first
                    with Image.open(img_path) as img:
                        img.verify()
                    # Load and resize
                    img = load_img(img_path, target_size=target_size)
                    img_arr = np.array(img)
                    images_and_labels.append((img_arr, class_to_label[category]))
                except Exception:
                    # Skip unreadable/invalid images silently
                    continue

    random.shuffle(images_and_labels)
    if not images_and_labels:
        raise RuntimeError("No valid images found in provided directories.")

    images = [arr for arr, _ in images_and_labels]
    labels = [label for _, label in images_and_labels]
    data = np.array(images)
    labels_arr = np.array(labels)
    return data, labels_arr


def build_model(image_height: int, image_width: int) -> Sequential:
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(image_height, image_width, 3)),
            MaxPool2D(2, 2),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPool2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPool2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPool2D(2, 2),
            Flatten(),
            Dense(512, activation="relu"),
            Dropout(0.5),
            Dense(1, activation="sigmoid"),
        ]
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cats vs dogs CNN model")
    parser.add_argument("--train_dir", type=str, default="training_set")
    parser.add_argument("--test_dir", type=str, default="test_set")
    parser.add_argument("--image_height", type=int, default=150)
    parser.add_argument("--image_width", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--output_model", type=str, default="model.keras")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Enable MLflow autologging for TensorFlow/Keras
    mlflow.tensorflow.autolog()

    data, labels = load_images_from_dirs(
        [args.train_dir, args.test_dir],
        target_size=(args.image_height, args.image_width),
    )

    # Normalize pixels and split
    data = data.astype("float32") / 255.0
    X_train, X_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels if len(np.unique(labels)) == 2 else None,
    )

    model = build_model(args.image_height, args.image_width)
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train,
        y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(X_test, y_test),
        verbose=1,
    )

    # Ensure output directory exists and save model in native Keras format
    output_dir = os.path.dirname(args.output_model) or "."
    os.makedirs(output_dir, exist_ok=True)
    model.save(args.output_model)

    # Log the saved model file as an MLflow artifact for reproducibility
    try:
        import mlflow

        mlflow.log_artifact(args.output_model)
    except Exception:
        # Best-effort artifact logging; training has already completed
        pass


if __name__ == "__main__":
    main()


