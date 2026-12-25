
from pathlib import Path
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt

# Location of the extracted UTA-RLDD dataset
DATASET_DIR = Path.home() / "Downloads" / "archive (2)"
TRAIN_FILE = DATASET_DIR / "train.txt"

# Store two sample images for each label
samples = defaultdict(list)

with TRAIN_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        parts = line.strip().split()

        if len(parts) != 2:
            continue

        image_path, label = parts
        full_path = DATASET_DIR / image_path

        if len(samples[label]) < 2 and full_path.is_file():
            samples[label].append((full_path, label))

        if len(samples) == 2 and all(
            len(images) >= 2 for images in samples.values()
        ):
            break

# Display the selected images
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

for row, (label, images) in enumerate(sorted(samples.items())):
    for col, (image_path, _) in enumerate(images):
        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read:", image_path)
            continue

        height, width = image.shape[:2]
        print(
            f"Label={label}, file={image_path.name}, "
            f"dimensions={width}x{height}"
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axes[row, col].imshow(image)
        axes[row, col].set_title(
            f"Label {label} | {image_path.parent.name}"
        )
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()
