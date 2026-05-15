import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# --------------------------------------------------
# Setup
# --------------------------------------------------

DATA_PATH = "data/cleaned_tiktok_data.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# --------------------------------------------------
# Clustering Preparation
# --------------------------------------------------

cluster_features = [
    "views",
    "engagement_total",
    "engagement_rate",
    "upload_hour"
]

cluster_df = df[cluster_features].copy()

scaler = StandardScaler()
scaled_features = scaler.fit_transform(cluster_df)

# --------------------------------------------------
# Choosing Number of Clusters
# --------------------------------------------------

inertia_values = []
silhouette_values = []

k_values = range(2, 8)

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled_features)

    inertia_values.append(model.inertia_)
    silhouette_values.append(
        silhouette_score(scaled_features, labels)
    )

elbow_results = pd.DataFrame({
    "k": list(k_values),
    "inertia": inertia_values,
    "silhouette_score": silhouette_values
})

print("\nElbow and silhouette results:")
print(elbow_results)

# Elbow Plot
plt.figure(figsize=(8, 5))
plt.plot(
    elbow_results["k"],
    elbow_results["inertia"],
    marker="o"
)

plt.title("Elbow Method for K-Means")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/elbow_method.png",
    dpi=300
)

plt.show()


# Silhouette Score Plot
plt.figure(figsize=(8, 5))
plt.plot(
    elbow_results["k"],
    elbow_results["silhouette_score"],
    marker="o"
)

plt.title("Silhouette Scores by Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/silhouette_scores.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# Final K-Means Model
# --------------------------------------------------

# K = 2 selected because it produced
# the highest silhouette score

final_k = 2

kmeans = KMeans(
    n_clusters=final_k,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(scaled_features)

cluster_df["cluster"] = cluster_labels

df_clustered = df.loc[cluster_df.index].copy()
df_clustered["cluster"] = cluster_labels


# --------------------------------------------------
# Cluster Summary
# --------------------------------------------------

cluster_summary = df_clustered.groupby("cluster").agg(
    post_count=("cluster", "count"),
    avg_views=("views", "mean"),
    avg_engagement_total=("engagement_total", "mean"),
    avg_engagement_rate=("engagement_rate", "mean"),
    avg_upload_hour=("upload_hour", "mean")
).reset_index()

cluster_summary["avg_engagement_rate_percent"] = (
    cluster_summary["avg_engagement_rate"] * 100
)

print("\nCluster Summary:")
print(cluster_summary)


# --------------------------------------------------
# Label Clusters
# --------------------------------------------------

cluster_order = cluster_summary.sort_values(
    by="avg_engagement_rate"
)["cluster"].tolist()

cluster_name_map = {
    cluster_order[0]: "Lower Engagement",
    cluster_order[1]: "Higher Engagement"
}

df_clustered["cluster_label"] = (
    df_clustered["cluster"].map(cluster_name_map)
)

print("\nCluster Label Mapping:")
print(cluster_name_map)


# --------------------------------------------------
# Visualization 1:
# Engagement Rate by Cluster
# --------------------------------------------------

cluster_plot = (
    df_clustered.groupby("cluster_label")[
        "engagement_rate"
    ].mean() * 100
)

cluster_plot = cluster_plot.reindex([
    "Lower Engagement",
    "Higher Engagement"
])

plt.figure(figsize=(7, 5))

cluster_plot.plot(kind="bar")

plt.title("Average Engagement Rate by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Engagement Rate (%)")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/engagement_by_cluster.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# Visualization 2:
# Engagement Rate by Hour and Cluster
# --------------------------------------------------

cluster_hour_avg = df_clustered.groupby(
    ["cluster_label", "upload_hour"]
)["engagement_rate"].mean().reset_index()

cluster_hour_avg["engagement_rate_percent"] = (
    cluster_hour_avg["engagement_rate"] * 100
)

plt.figure(figsize=(10, 6))

for label in [
    "Lower Engagement",
    "Higher Engagement"
]:
    subset = cluster_hour_avg[
        cluster_hour_avg["cluster_label"] == label
    ]

    plt.plot(
        subset["upload_hour"],
        subset["engagement_rate_percent"],
        marker="o",
        label=label
    )

plt.title("Engagement Rate by Hour and Cluster")
plt.xlabel("Hour of Day (0–23)")
plt.ylabel("Average Engagement Rate (%)")
plt.xticks(range(0, 24))
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/engagement_by_hour_and_cluster.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# Top Posting Hours by Cluster
# --------------------------------------------------

best_hours = df_clustered.groupby(
    ["cluster_label", "upload_hour"]
)["engagement_rate"].mean().reset_index()

best_hours["engagement_rate_percent"] = (
    best_hours["engagement_rate"] * 100
)

best_hours = best_hours.sort_values(
    ["cluster_label", "engagement_rate"],
    ascending=[True, False]
)

top_hours_by_cluster = (
    best_hours.groupby("cluster_label")
    .head(3)
)

print("\nTop 3 Posting Hours by Cluster:")
print(top_hours_by_cluster)