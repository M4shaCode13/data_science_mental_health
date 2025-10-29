import pandas as pd
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt

df = pd.read_csv('../data_cleaned_encoded.csv')
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# ensure only numeric columns are included
df_numeric = df.select_dtypes(include=['int64', 'float64'])

####### Apply PCA - reduce dimensionality 
pca = PCA(n_components=5, random_state=42)
df_pca = pca.fit_transform(df_numeric)

print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Reduced shape:", df_pca.shape)

#######Perform hierarchical clustering (Ward’s method)
Z = linkage(df_pca, method='ward')

# Plot dendrogram
plt.figure(figsize=(8, 5))
dendrogram(Z, labels=df.index, leaf_rotation=90)
plt.title("Hierarchical Clustering Dendrogram (on PCA components)")
plt.xlabel("Samples")
plt.ylabel("Distance")
plt.savefig("../dendrogram.png", dpi=300, bbox_inches='tight')
plt.show()

# Assign cluster labels (example: 3 clusters)
labels = fcluster(Z, t=3, criterion='maxclust')

# Add cluster labels to original DataFrame
df['Cluster'] = labels

# Review results
print(df.head())
df.to_csv('../data_with_clusters.csv', index=False)
