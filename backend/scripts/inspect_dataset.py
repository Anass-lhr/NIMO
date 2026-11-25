import os
from pathlib import Path

dataset_dir = Path("dataset")
images = sorted(list(dataset_dir.glob("*.jpeg")) + list(dataset_dir.glob("*.jpg")))
print(f"Total dataset images: {len(images)}")
for i, img in enumerate(images[:10]):
    print(f"[{i}] {img.name}")
