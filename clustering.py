import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler   # scales features so price doesn't dominate over age/km
from sklearn.cluster import KMeans                  # the clustering algorithm itself
from sklearn.metrics import silhouette_score         # measures how well-separated the clusters are
import joblib                                         # used to save trained models to disk

df = pd.read_csv("cars_step1.csv")  # load the cleaned dataset from preprocessing.py

# Select only the columns relevant to market segmentation
cluster_feats = df[['selling_price', 'car_age', 'km_driven']]

scaler = StandardScaler()  # create a scaler to normalize features to the same scale
X_scaled = scaler.fit_transform(cluster_feats)  # fit and transform price/age/km into comparable ranges

# Try different numbers of clusters (k) and score each using silhouette score
scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)  # train KMeans with k clusters
    labels = km.fit_predict(X_scaled)                       # assign each car to a cluster
    scores[k] = silhouette_score(X_scaled, labels)           # score how well-separated the clusters are

print("Silhouette scores by k:", {k: round(v,4) for k,v in scores.items()})  # print scores for reference

# Using k=3 for cleaner, more distinct market tiers (Budget / Economy / Premium)
best_k = 3  # manually chosen for interpretability over the mathematically "best" k
print("Chosen k:", best_k, f"(silhouette={scores[best_k]:.4f})")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)  # final KMeans model with k=3
df['segment'] = kmeans.fit_predict(X_scaled)                     # assign every car a segment number (0,1,2)

# Compute average price/age/km for each segment, to understand what each cluster represents
profile = df.groupby('segment')[['selling_price','car_age','km_driven']].mean().round(0)
print("\nCluster profiles:\n", profile)

# Rank segments by average price so we can assign meaningful names (cheapest -> most expensive)
price_rank = profile['selling_price'].rank()
segment_names = {}
labels_sorted = ['Budget', 'Economy', 'Premium']  # names ordered from cheapest to most expensive
for seg, rank in price_rank.items():
    segment_names[seg] = labels_sorted[int(rank)-1]  # map each cluster number to its readable name

df['segment_name'] = df['segment'].map(segment_names)  # add the readable segment name as a new column
print("\nSegment name mapping:", segment_names)
print(df['segment_name'].value_counts())  # show how many cars fall into each segment

# Save everything needed later by the Streamlit app, so it doesn't need to retrain
joblib.dump(scaler, "cluster_scaler.pkl")          # save the scaler (needed to transform new user inputs)
joblib.dump(kmeans, "kmeans_model.pkl")             # save the trained clustering model
joblib.dump(segment_names, "segment_names.pkl")     # save the segment number -> name mapping
df.to_csv("cars_final.csv", index=False)            # save the final dataset with segments included
print("\nSaved cars_final.csv, kmeans_model.pkl, cluster_scaler.pkl")