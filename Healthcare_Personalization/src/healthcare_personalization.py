import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import joblib

# Load the dataset
data = pd.read_csv('../data/patient_data.csv')

# Clustering: Cluster patients by symptoms
X = data[['symptom1', 'symptom2', 'symptom3']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

data['cluster'] = clusters

print("Patient Clusters:")
print(data[['patient_id', 'cluster']].head())

# Association Rules: Mine treatment patterns
treatments = data['treatments'].apply(lambda x: x.split(','))

te = TransactionEncoder()
te_ary = te.fit(treatments).transform(treatments)
df = pd.DataFrame(te_ary, columns=te.columns_)

frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("\nAssociation Rules for Treatments:")
print(rules)

# Save models
joblib.dump(kmeans, 'kmeans_patients.pkl')
joblib.dump(scaler, 'scaler_patients.pkl')
rules.to_csv('treatment_rules.csv', index=False)
