import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Helper ----------
def show_images(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(15, 8))
    for i in range(len(images)):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# ---------- Read image ----------
image_path = Path(__file__).resolve().parent / "image1.png"
img = cv2.imread(str(image_path))
if img is None:
    raise FileNotFoundError(f"Could not read image file: {image_path}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---------- Add noise ----------
noise = np.random.normal(0, 25, gray.shape).astype(np.float32)
noisy = gray.astype(np.float32) + noise
noisy = np.clip(noisy, 0, 255).astype(np.uint8)

# ---------- Padding types ----------
padding_types = {
    "Zero": cv2.BORDER_CONSTANT,
    "Mirror": cv2.BORDER_REFLECT,
    "Replicate": cv2.BORDER_REPLICATE
}

# ---------- Box Filter ----------
box_results = []
titles = []

for name, pad in padding_types.items():
    filtered = cv2.boxFilter(noisy, -1, (5, 5), borderType=pad)
    box_results.append(filtered)
    titles.append(f"Box - {name}")

show_images(box_results, titles)

# ---------- Gaussian Filter ----------
results = []
titles = []

for sigma in [1, 2, 3]:
    for name, pad in padding_types.items():
        filtered = cv2.GaussianBlur(noisy, (5, 5), sigma, borderType=pad)
        results.append(filtered)
        titles.append(f"σ={sigma}, {name}")

show_images(results, titles)
