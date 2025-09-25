# src/train.py

import numpy as np
from src.model import build_model
import os

# -------------------------
# Load dataset
# -------------------------
X = np.load("../data/X.npy")
y = np.load("../data/y.npy")

print(f"Dataset loaded: {X.shape[0]} samples")

# -------------------------
# Build model
# -------------------------
model = build_model()

# -------------------------
# Train model
# -------------------------
history = model.fit(X, y, epochs=5, batch_size=4, validation_split=0.2)

# -------------------------
# Save model
# -------------------------
os.makedirs("../models", exist_ok=True)
model.save("../models/defect_detector.h5")
print("Model saved to ../models/defect_detector.h5")
