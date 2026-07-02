import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import wfdb
import matplotlib.pyplot as plt

# Load trained GAN generator model
generator = load_model(r"C:\Users\nrban\OneDrive\Desktop\ECG-GAN\save_model\final_generator.h5")

# Define parameters
num_samples = 10  # Number of ECG samples to compare
latent_size = 100  # Same as used in training

# Load real ECG dataset (adjust path accordingly)
record = wfdb.rdrecord(r"C:\Users\nrban\OneDrive\Desktop\ECG-GAN\training2017\A00514")
real_ecg = record.p_signal[:num_samples, 0]  # Extract first lead

# Debugging: Ensure real ECG is loaded correctly
print("Real ECG shape:", real_ecg.shape)
print("First few real ECG values:", real_ecg[:5])

# Generate synthetic ECG signals
random_latent_vectors = np.random.normal(0, 1, (num_samples, latent_size))
generated_ecg = generator.predict(random_latent_vectors)

# Reshape if necessary
generated_ecg = generated_ecg.reshape(num_samples, -1)

# Plot real vs generated ECG signals
plt.figure(figsize=(12, 8))

for i in range(num_samples):
    plt.subplot(2, 5, i + 1)
    plt.plot(real_ecg[i], label="Real ECG", color='blue', linestyle='-')
    plt.plot(generated_ecg[i], label="Generated ECG", color='red', linestyle='dashed')
    plt.title(f"Sample {i+1}")
    plt.legend()

plt.tight_layout()
plt.show()
