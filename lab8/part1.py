import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Read image in grayscale
image_path = Path(__file__).resolve().parent / 'image1.png'
img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)



# Convert to float for calculations
img = img.astype(np.float32) / 255.0

# -----------------------------
# Lowpass filters
# -----------------------------
kernel1 = np.ones((3, 3), dtype=np.float32) / 9
kernel2 = np.ones((7, 7), dtype=np.float32) / 49

lowpass1 = cv2.filter2D(img, -1, kernel1)
lowpass2 = cv2.filter2D(img, -1, kernel2)

# -----------------------------
# Highpass: hp = original - lowpass
# -----------------------------
highpass = img - lowpass1

# -----------------------------
# Bandreject: br = lp1 + (original - lp2)
# -----------------------------
bandreject = lowpass1 + (img - lowpass2)

# -----------------------------
# Bandpass: bp = original - bandreject
# -----------------------------
bandpass = img - bandreject

# Clip values for display
highpass_disp = np.clip(highpass, 0, 1)
bandreject_disp = np.clip(bandreject, 0, 1)
bandpass_disp = np.clip(bandpass, 0, 1)

# -----------------------------
# Display results
# -----------------------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(lowpass1, cmap='gray')
plt.title('Lowpass')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(highpass_disp, cmap='gray')
plt.title('Highpass')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(bandreject_disp, cmap='gray')
plt.title('Bandreject')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(bandpass_disp, cmap='gray')
plt.title('Bandpass')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------
# High-boost filtering
# formula: original + K*(original - lowpass)
# -----------------------------
K_values = [1, 2, 4]

plt.figure(figsize=(12, 4))

for i, K in enumerate(K_values):
    high_boost = img + K * (img - lowpass1)
    high_boost = np.clip(high_boost, 0, 1)

    plt.subplot(1, 3, i + 1)
    plt.imshow(high_boost, cmap='gray')
    plt.title(f'High-Boost K={K}')
    plt.axis('off')

plt.tight_layout()
plt.show()
