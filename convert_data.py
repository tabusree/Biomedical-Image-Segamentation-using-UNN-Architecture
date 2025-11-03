import numpy as np
import os
from skimage import io, util
import skimage.transform as trans

print("Converting TIFF files to PNG format...")

# Read the TIFF files
train_volume = io.imread('data/membrane/train-volume.tif')
train_labels = io.imread('data/membrane/train-labels.tif')
test_volume = io.imread('data/membrane/test-volume.tif')

print(f"Train volume shape: {train_volume.shape}")
print(f"Train labels shape: {train_labels.shape}")
print(f"Test volume shape: {test_volume.shape}")

# Create directories if they don't exist
os.makedirs('data/membrane/train/image', exist_ok=True)
os.makedirs('data/membrane/train/label', exist_ok=True)
os.makedirs('data/membrane/test', exist_ok=True)

# Save training images
for i in range(train_volume.shape[0]):
    img = train_volume[i]
    # Resize to 256x256 if needed
    if img.shape != (256, 256):
        img = trans.resize(img, (256, 256), preserve_range=True)
    io.imsave(f'data/membrane/train/image/{i}.png', img.astype(np.uint8))

# Save training labels
for i in range(train_labels.shape[0]):
    mask = train_labels[i]
    # Resize to 256x256 if needed
    if mask.shape != (256, 256):
        mask = trans.resize(mask, (256, 256), preserve_range=True)
    io.imsave(f'data/membrane/train/label/{i}.png', mask.astype(np.uint8))

# Save test images
for i in range(test_volume.shape[0]):
    img = test_volume[i]
    # Resize to 256x256 if needed
    if img.shape != (256, 256):
        img = trans.resize(img, (256, 256), preserve_range=True)
    io.imsave(f'data/membrane/test/{i}.png', img.astype(np.uint8))

print("Data conversion completed successfully!")
print(f"Created {train_volume.shape[0]} training images")
print(f"Created {train_labels.shape[0]} training labels") 
print(f"Created {test_volume.shape[0]} test images")