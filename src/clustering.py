from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "avg_price",
    "avg_rating",
    "positive_sentiment_pct",
    "avg_battery",
    "avg_camera",
    "avg_performance",
    "avg_design",
    "avg_display",
    "avg_helpful_votes",
    "review_count",
]


def segment_products(product_df: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, KMeans, StandardScaler]:
    """Cluster mobile products with K-Means and attach a business-friendly cluster label."""
    features = product_df[FEATURE_COLUMNS].copy().fillna(product_df[FEATURE_COLUMNS].median())
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = model.fit_predict(scaled)

    segmented = product_df.copy()
    segmented["cluster"] = labels

    cluster_summary = (
        segmented.groupby("cluster")
        .agg(
            cluster_name=("cluster", "first"),
            model_count=("model", "count"),
            avg_price=("avg_price", "mean"),
            avg_rating=("avg_rating", "mean"),
            avg_camera=("avg_camera", "mean"),
            avg_battery=("avg_battery", "mean"),
            avg_performance=("avg_performance", "mean"),
            avg_design=("avg_design", "mean"),
            avg_display=("avg_display", "mean"),
            positive_sentiment_pct=("positive_sentiment_pct", "mean"),
            review_count=("review_count", "mean"),
        )
        .reset_index(drop=True)
    )

    cluster_order = cluster_summary.sort_values("avg_price").index.tolist()
    cluster_labels = ["Budget", "Value", "Mid-range", "Premium"]
    name_map = {cluster_order[i]: cluster_labels[i] for i in range(len(cluster_order))}
    segmented["cluster_name"] = segmented["cluster"].map(name_map)
    cluster_summary["cluster_name"] = cluster_summary.index.map(name_map)
    cluster_summary = cluster_summary.sort_values("avg_price").reset_index(drop=True)

    return segmented, cluster_summary, model, scaler


def summarize_cluster_insights(cluster_summary: pd.DataFrame) -> list[str]:
    """Return short business insights derived from the clustered data."""
    headlines = []
    for _, row in cluster_summary.iterrows():
        headlines.append(
            f"{row['cluster_name']} segment: average price ${row['avg_price']:.2f}, "
            f"average rating {row['avg_rating']:.2f}, and {row['positive_sentiment_pct']:.1f}% positive sentiment."
        )
    return headlines
