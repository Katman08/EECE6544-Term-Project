import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score
)

# Loading data
X_train = np.load('train_clean.npy')
X_valid = np.load('valid_clean.npy')
X_test = np.load('test_clean.npy')

# Save original arrays
train_data = X_train
valid_data = X_valid
test_data = X_test

# Separate features and labels
X_train = train_data[:, :-1]
y_train = train_data[:, -1]

X_valid = valid_data[:, :-1]
y_valid = valid_data[:, -1]

X_test = test_data[:, :-1]
y_test = test_data[:, -1]

print("Feature shape:", X_train.shape)
print("Label shape:", y_train.shape)

print("Training data shape:", X_train.shape)
print("Validation data shape:", X_valid.shape)
print("Testing data shape:", X_test.shape)
print("Training data type:", X_train.dtype)

print("First 5 rows:")
print(X_train[:5])

print("Number of columns:", X_train.shape[1])

# Check actual crop labels
labels, counts = np.unique(y_train, return_counts=True)

print("Crop categories:", labels)
print("Number of observations per category:", counts)

# Standardize the training features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

print("Scaled training shape:", X_train_scaled.shape)
print("Scaled data type:", X_train_scaled.dtype)



# Check the values in the last column
labels, counts = np.unique(X_train[:, -1], return_counts=True)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Use a sample of the training data for faster clustering
np.random.seed(42)

sample_indices = np.random.choice(
    len(X_train_scaled),
    size=100000,
    replace=False
)

X_sample = X_train_scaled[sample_indices]
y_sample = y_train[sample_indices]

# K-Means clustering
results = []

for k in [5, 8, 10, 12]:
    print(f"Running K-Means with {k} clusters...", flush=True)

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(X_sample)

      # Calculate evaluation metrics
    silhouette = silhouette_score(X_sample, clusters)

    db_index = davies_bouldin_score(X_sample, clusters)

    ari = adjusted_rand_score(y_sample, clusters)

    print(f"Finished K-Means with {k} clusters.", flush=True)


    results.append({
        'K': k,
        'Silhouette': silhouette,
        'Davies-Bouldin': db_index,
        'ARI': ari
    })

    ari = adjusted_rand_score(y_sample, clusters)

results_df = pd.DataFrame(results)
print(results_df)

results_df.to_csv("kmeans_results.csv", index=False)

print("K-Means results saved successfully!")

# PCA Visualization for K-Means (K=5)

print("Running PCA...")

# Fit K-Means with 5 clusters
kmeans_final = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

final_clusters = kmeans_final.fit_predict(X_sample)

# Compare K-Means clusters with actual crop labels

cluster_comparison = pd.crosstab(
    y_sample,
    final_clusters,
    rownames=["Actual Crop Category"],
    colnames=["K-Means Cluster"]
)

# Calculate percentages for each crop category
cluster_percentages = cluster_comparison.div(
    cluster_comparison.sum(axis=1),
    axis=0
) * 100

print("\nCrop Category Distribution Across Clusters (%):")
print(cluster_percentages.round(2))

cluster_percentages.to_csv("crop_cluster_percentages.csv")

print("\nCrop Category vs. K-Means Cluster:")
print(cluster_comparison)

# Save comparison table
cluster_comparison.to_csv("crop_cluster_comparison.csv")

# Reduce 37 features to 2 principal components
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_sample)

print("PCA completed!")
print("PCA shape:", X_pca.shape)
print("Explained variance:", pca.explained_variance_ratio_)

# Visualize the K-Means clusters

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=final_clusters,
    cmap="viridis",
    s=5,
    alpha=0.5
)

plt.title("K-Means Clustering Visualization (K=5)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")

plt.savefig("kmeans_pca_clusters.png", dpi=300)
plt.show()