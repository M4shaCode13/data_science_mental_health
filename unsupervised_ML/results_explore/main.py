import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

df = pd.read_csv('../data_with_clusters.csv')
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

cluster_summary = df.groupby('Cluster').mean(numeric_only=True)
cluster_summary.to_csv('cluster_summary.csv')

variation = cluster_summary.max() - cluster_summary.min()

# Sort by the most varying features
top_diff_features = variation.sort_values(ascending=False).head(15)
top_diff_features.to_csv('top_differentiating_features.csv')
cluster_summary = cluster_summary[top_diff_features.index]
cluster_summary.to_csv('../cluster_summary_final.csv')

#visualizing clusters using PCA
pca = PCA(n_components=2)
coords = pca.fit_transform(df.drop(columns=['Cluster']))

plt.figure(figsize=(6, 5))
plt.scatter(coords[:, 0], coords[:, 1], c=df['Cluster'], cmap='viridis', s=50)
plt.title("Clusters visualized (2D PCA projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label='Cluster')
plt.savefig("../clusters_pca.png", dpi=300, bbox_inches='tight')