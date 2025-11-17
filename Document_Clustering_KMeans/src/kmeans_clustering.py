import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import joblib

# Load the dataset
data = pd.read_csv('../data/articles.csv')

# Assume the dataset has 'text' column
documents = data['text']

# Vectorize the text using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(documents)

# Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

# Add cluster labels to the data
data['cluster'] = clusters

print(data.head())

# Save the model
joblib.dump(kmeans, 'kmeans_clustering_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
