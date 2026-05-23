"""Download and save the MNIST dataset locally."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
from tensorflow.keras.datasets import mnist
from PIL import Image

# Load MNIST
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Save as compressed numpy archive
os.makedirs('dataset', exist_ok=True)
np.savez_compressed(
    'dataset/mnist_dataset.npz',
    x_train=x_train, y_train=y_train,
    x_test=x_test, y_test=y_test
)

# Save some sample images for each digit
samples_dir = os.path.join('dataset', 'sample_images')
os.makedirs(samples_dir, exist_ok=True)

for digit in range(10):
    digit_dir = os.path.join(samples_dir, str(digit))
    os.makedirs(digit_dir, exist_ok=True)
    indices = np.where(y_train == digit)[0][:5]  # 5 samples per digit
    for j, idx in enumerate(indices):
        img = Image.fromarray(x_train[idx])
        img.save(os.path.join(digit_dir, f'{digit}_sample_{j+1}.png'))

# Print summary
file_size = os.path.getsize('dataset/mnist_dataset.npz') / 1024 / 1024
print(f"Training set: {x_train.shape} ({y_train.shape})")
print(f"Test set:     {x_test.shape} ({y_test.shape})")
print(f"Labels:       {np.unique(y_train)}")
print(f"Saved to:     dataset/mnist_dataset.npz ({file_size:.1f} MB)")
print(f"Samples:      dataset/sample_images/ (5 images per digit)")
print("Done!")
