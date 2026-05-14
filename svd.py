# =========================================================
# EXPERIMENT 12
# SVD FOR IMAGE COMPRESSION
# =========================================================

# ---------------------------------------------------------
# PROBLEM STATEMENT
# ---------------------------------------------------------

# Develop a Singular Value Decomposition (SVD) model
# to compress a grayscale image while preserving
# important visual information using dimensionality
# reduction.

# =========================================================
# Step 1 : Import Required Libraries
# =========================================================

# numpy -> numerical operations
import numpy as np

# matplotlib -> plotting images
import matplotlib.pyplot as plt

# skimage -> provides sample image
from skimage import data

# =========================================================
# Step 2 : Load Single Image
# =========================================================

# camera() loads a built-in grayscale image

image = data.camera()

# =========================================================
# Step 3 : Display Original Image
# =========================================================

plt.figure(figsize=(6,6))

plt.imshow(
    image,
    cmap='gray'
)

plt.title("Original Image")

plt.axis('off')

plt.show()

# =========================================================
# Step 4 : Apply Singular Value Decomposition
# =========================================================

# SVD decomposes image matrix into:

# A = UΣVᵀ

U, S, VT = np.linalg.svd(
    image,
    full_matrices=False
)

# =========================================================
# Step 5 : Reduce Singular Values
# =========================================================

# Keep only top important singular values

k = 50

# Reduced matrices

U_reduced = U[:, :k]

S_reduced = np.diag(S[:k])

VT_reduced = VT[:k, :]

# =========================================================
# Step 6 : Reconstruct Compressed Image
# =========================================================

compressed_image = (
    U_reduced @ S_reduced @ VT_reduced
)

# =========================================================
# Step 7 : Display Compressed Image
# =========================================================

# Meaning of Graph:
# -------------------------------------
# Compressed image preserves important
# visual structure using fewer dimensions.

plt.figure(figsize=(6,6))

plt.imshow(
    compressed_image,
    cmap='gray'
)

plt.title("Compressed Image using SVD")

plt.axis('off')

plt.show()

# =========================================================
# Step 8 : Print Compression Information
# =========================================================

# Original image size

original_size = (
    image.shape[0]
    * image.shape[1]
)

# Compressed representation size

compressed_size = (
    U_reduced.size
    + S_reduced.size
    + VT_reduced.size
)

print("\nOriginal Image Size =",
      original_size)

print("Compressed Representation Size =",
      compressed_size)

# =========================================================
# END OF EXPERIMENT
# =========================================================