# src/dataset_prep.py

import os
import numpy as np
import cv2
from tqdm import tqdm

# -------------------------
# Config
# -------------------------
DATA_DIR = "../data/raw"     # Folder me 'defect' aur 'no_defect' subfolders honi chahiye
CLASSES = ["defect", "no_defect"]
IMG_SIZE = 128               # Resize images to 128x128

# -------------------------
# Function to load & preprocess data
# -------------------------
def load_data():
    X = []
    y = []

    for label, class_name in enumerate(CLASSES):
        class_path = os.path.join(DATA_DIR, class_name)
        if not os.path.exists(class_path):
            print(f"Warning: {class_path} does not exist, skipping.")
            continue
        for img_name in tqdm(os.listdir(class_path), desc=f"Loading {class_name}"):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(label)

    X = np.array(X, dtype=np.float32) / 255.0   # Normalize
    y = np.array(y, dtype=np.int64)
    return X, y

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    X, y = load_data()
    os.makedirs("../data", exist_ok=True)   # Ensure data folder exists
    np.save("../data/X.npy", X)
    np.save("../data/y.npy", y)
    print(f"Data processed: {X.shape[0]} images saved as X.npy and y.npy")
