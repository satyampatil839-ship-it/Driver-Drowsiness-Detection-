
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    
)

# Dataset location
DATASET_DIR = Path.home() / "Downloads" / "archive (2)"

# Small image size keeps the first experiment manageable
IMAGE_SIZE = (32, 32)


def load_dataset(manifest_path):
    images = []
    labels = []

    with manifest_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if len(parts) != 2:
                continue

            relative_path, label_text = parts
            image_path = DATASET_DIR / relative_path

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Missing image on line {line_number}: {image_path}"
                )

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            image = cv2.resize(image, IMAGE_SIZE)
            images.append(image)
            labels.append(int(label_text))

    if not images:
        raise ValueError(f"No images loaded from {manifest_path}")

    # Flatten each image into 1024 pixel features
    X = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    X /= 255.0

    y = np.asarray(labels, dtype=np.int64)

    return X, y


def main():
    print("Loading training data...")
    X_train, y_train = load_dataset(DATASET_DIR / "train.txt")

    print("Loading validation data...")
    X_val, y_val = load_dataset(DATASET_DIR / "val.txt")

    print("\nDataset summary")
    print("Training images:", len(y_train))
    print("Validation images:", len(y_val))
    print("Training class counts:", np.bincount(y_train))
    print("Validation class counts:", np.bincount(y_val))

    print("\nTraining baseline Logistic Regression model...")

    model = LogisticRegression(
    solver="lbfgs",
    max_iter=1000,
    random_state=42,
    )
    model.fit(X_train, y_train)
    print("Iterations used:", model.n_iter_[0])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("\nValidation accuracy:",
          f"{accuracy_score(y_val, predictions):.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Active (0)", "Fatigue (1)"],
        zero_division=0,
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_val, predictions, labels=[0, 1]))

    output_path = Path(__file__).resolve().parent / "baseline_model.joblib"

    import joblib
    joblib.dump(model, output_path)

    print("\nModel saved to:", output_path)


if __name__ == "__main__":
    main()
