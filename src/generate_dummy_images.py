import os
import cv2
import numpy as np

DATA_DIR = "../data/raw"
CLASSES = ["defect", "no_defect"]
IMG_SIZE = 128
NUM_IMAGES = 10  # Har class ke liye images

# Create folders if not exist
for class_name in CLASSES:
    path = os.path.join(DATA_DIR, class_name)
    os.makedirs(path, exist_ok=True)

# Generate dummy images
for class_name in CLASSES:
    path = os.path.join(DATA_DIR, class_name)
    for i in range(NUM_IMAGES):
        img = np.random.randint(0, 256, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        img_path = os.path.join(path, f"{class_name}_{i}.png")
        cv2.imwrite(img_path, img)

print("Dummy images generated successfully!")
