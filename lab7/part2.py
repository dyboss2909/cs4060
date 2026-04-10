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
        if len(images[i].shape) == 2:
            plt.imshow(images[i], cmap='gray')
        else:
            plt.imshow(images[i])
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

# ---------- Filters ----------
box = cv2.boxFilter(gray, -1, (5, 5), borderType=cv2.BORDER_REFLECT)
gauss = cv2.GaussianBlur(gray, (5, 5), 2, borderType=cv2.BORDER_REFLECT)

show_images([gray, box, gauss],
            ["Original", "Box Filter", "Gaussian"])

# ---------- 16 Segments ----------
segments = gray // 16

# ---------- Color Mapping ----------
colors = np.random.randint(0, 255, (16, 3), dtype=np.uint8)
colored = colors[segments]

show_images([gray, segments, colored],
            ["Gray", "Segments", "Colored"])

# ---------- ROI ----------
counts = np.bincount(segments.flatten(), minlength=16)
roi_segment = np.argmax(counts)

mask = np.zeros_like(gray, dtype=np.uint8)
mask[segments == roi_segment] = 255

show_images([gray, mask], ["Original", "ROI Mask"], cols=2)

