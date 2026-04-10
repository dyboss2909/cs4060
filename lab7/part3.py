import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Helper ----------
def show_images(images, titles, cols=3):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(15, 5))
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
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# ---------- Estimate shading ----------
shading = cv2.GaussianBlur(gray, (51, 51), 25)

# Avoid division by zero
shading[shading == 0] = 1

# ---------- Shading correction ----------
corrected = gray / shading

# Normalize for display
shading_disp = cv2.normalize(shading, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
corrected_disp = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
gray_disp = gray.astype(np.uint8)

show_images([gray_disp, shading_disp, corrected_disp],
            ["Original", "Shading Pattern", "Corrected"])
