import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

# Load the dataset (simulated pixel data)
data = pd.read_csv('../data/pixel_data.csv')

# Assume the dataset has RGB values
X = data[['r', 'g', 'b']]

# Apply K-Means for color quantization
kmeans = KMeans(n_clusters=16, random_state=42)  # Reduce to 16 colors
kmeans.fit(X)

# Get the cluster centers (new colors)
new_colors = kmeans.cluster_centers_

# Assign each pixel to the nearest cluster
labels = kmeans.predict(X)

# Reconstruct the image with new colors
compressed_pixels = new_colors[labels]

print("Original colors shape:", X.shape)
print("Compressed colors shape:", compressed_pixels.shape)

# Save the model
joblib.dump(kmeans, 'kmeans_compression_model.pkl')
