import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Step 1: find the image beside this script and load it in grayscale
image_path = Path(__file__).resolve().parent / 'image1.png'
img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"Could not read image file: {image_path}")

# Step 2: convert pixel values from 0-255 to 0-1
img = img.astype(np.float32) / 255.0

# ---------------------------------------------
# 1) Remove Gaussian noise
# ---------------------------------------------
# A Gaussian blur smooths the image and reduces Gaussian noise.
gaussian_kernel_size = (5, 5)
gaussian_sigma = 1
gaussian_filtered = cv2.GaussianBlur(img, gaussian_kernel_size, gaussian_sigma)

# ---------------------------------------------
# 2) Sharpen image using the Laplacian
# ---------------------------------------------
# First find edges with the Laplacian operator.
laplacian_edges = cv2.Laplacian(gaussian_filtered, cv2.CV_32F)

# Then subtract the edges from the blurred image to sharpen it.
sharpened = gaussian_filtered - laplacian_edges
sharpened = np.clip(sharpened, 0, 1)

# ---------------------------------------------
# 3) Median, Geometric, and Harmonic filters
# ---------------------------------------------
#
# Median filter:
# OpenCV's medianBlur works best on uint8 images, so convert to 0-255,
# apply the filter, then convert back to 0-1 floats.
img_uint8 = (img * 255).astype(np.uint8)
median_filtered_uint8 = cv2.medianBlur(img_uint8, 3)
median_filtered = median_filtered_uint8.astype(np.float32) / 255.0

# Geometric mean filter:
# This version is intentionally written step by step for clarity.
def geometric_mean_filter(image, ksize=3):
    padding_size = ksize // 2
    padded_image = np.pad(image, padding_size, mode='edge')
    output = np.zeros_like(image)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            row_start = i
            row_end = i + ksize
            col_start = j
            col_end = j + ksize

            region = padded_image[row_start:row_end, col_start:col_end]
            region_log_values = np.log(region + 1e-8)
            average_log_value = np.mean(region_log_values)
            geometric_mean_value = np.exp(average_log_value)

            output[i, j] = geometric_mean_value

    return output

# Harmonic mean filter:
# Also written in a more direct style for readability.
def harmonic_mean_filter(image, ksize=3):
    padding_size = ksize // 2
    padded_image = np.pad(image, padding_size, mode='edge')
    output = np.zeros_like(image)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            row_start = i
            row_end = i + ksize
            col_start = j
            col_end = j + ksize

            region = padded_image[row_start:row_end, col_start:col_end]
            reciprocal_values = 1.0 / (region + 1e-8)
            reciprocal_sum = np.sum(reciprocal_values)
            number_of_values = ksize * ksize
            harmonic_mean_value = number_of_values / reciprocal_sum

            output[i, j] = harmonic_mean_value

    return output

geometric_filtered = geometric_mean_filter(img, 3)
harmonic_filtered = harmonic_mean_filter(img, 3)

# ---------------------------------------------
# 4) Show filtered images
# ---------------------------------------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(gaussian_filtered, cmap='gray')
plt.title('Gaussian Filtered')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(sharpened, cmap='gray')
plt.title('Sharpened')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(median_filtered, cmap='gray')
plt.title('Median Filter')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(geometric_filtered, cmap='gray')
plt.title('Geometric Filter')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(harmonic_filtered, cmap='gray')
plt.title('Harmonic Filter')
plt.axis('off')

plt.tight_layout()
plt.show()

# ---------------------------------------------
# 5) Show histograms
# ---------------------------------------------
images = [
    img,
    gaussian_filtered,
    sharpened,
    median_filtered,
    geometric_filtered,
    harmonic_filtered
]

titles = [
    'Original',
    'Gaussian',
    'Sharpened',
    'Median',
    'Geometric',
    'Harmonic'
]

plt.figure(figsize=(12, 8))

for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.hist(images[i].ravel(), bins=256, range=[0, 1])
    plt.title(f'Histogram - {titles[i]}')

plt.tight_layout()
plt.show()
