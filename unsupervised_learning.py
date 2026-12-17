
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Create results folder
os.makedirs("results", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("dataset/raw_data/bank-full.csv", sep=";")

print("Dataset loaded successfully!")

# 2. Select customer features
# Exclude duration and target column
X = df.drop(columns=["y", "duration"])

# 3. Encode categorical columns
categorical_columns = X.select_dtypes(include="str").columns
numerical_columns = X.select_dtypes(include="number").columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_columns),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
])

X_encoded = preprocessor.fit_transform(X)

# 4. Elbow Method
inertia = []

for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_encoded)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), inertia, marker="o")
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid()
plt.tight_layout()
plt.savefig("results/elbow_method.png")
plt.show()
plt.close()

# 5. Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_encoded)

print("\nCustomer count in each cluster:")
print(df["Cluster"].value_counts().sort_index())

# 6. Reduce dimensions for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_encoded)

# 7. Customer Segmentation Graph
plt.figure(figsize=(9, 6))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=df["Cluster"],
    palette="Set2",
    s=20
)
plt.title("Bank Customer Segmentation Using K-Means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.tight_layout()
plt.savefig("results/customer_segmentation.png")
plt.show()
plt.close()

# 8. Cluster Distribution Graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Cluster", hue="Cluster", palette="Set2", legend=False)
plt.title("Number of Customers in Each Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("results/cluster_distribution.png")
plt.show()
plt.close()

# 9. Save clustering results
df.to_csv("results/customer_segments.csv", index=False)

print("\nUnsupervised Learning Completed Successfully!")
print("Graphs and customer segments saved in results folder.")
