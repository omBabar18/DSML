import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

# Load the dataset
data = pd.read_csv('../data/gps_data.csv')

# Assume the dataset has features: latitude, longitude, time
X = data[['latitude', 'longitude', 'time']]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to the data
data['cluster'] = clusters

print(data.head())

# Visualize the clusters (2D projection)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis')
plt.title('Traffic Pattern Clustering')
plt.xlabel('Latitude (scaled)')
plt.ylabel('Longitude (scaled)')
plt.show()

# Save the model
joblib.dump(kmeans, 'kmeans_traffic_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
