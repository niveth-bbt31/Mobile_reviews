from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def build_recommender(product_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    """Create a cosine-similarity-based recommendation engine on product features."""
    product_features = product_df.reset_index(drop=True).copy()

    brand_dummies = pd.get_dummies(product_features["brand"], prefix="brand")
    numeric_columns = [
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
        "verified_purchase_rate",
    ]

    all_features = pd.concat([product_features[numeric_columns].fillna(0), brand_dummies], axis=1)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(all_features)
    similarity = cosine_similarity(scaled)
    return similarity, product_features, scaler


def recommend_products(product_df: pd.DataFrame, selected_model: str, top_n: int = 5) -> pd.DataFrame:
    """Recommend products similar to a selected model using cosine similarity."""
    if selected_model not in product_df["model"].values:
        raise ValueError(f"Model '{selected_model}' not found in the dataset.")

    similarity, features, _ = build_recommender(product_df)
    model_index = features.index[features["model"] == selected_model][0]

    scores = similarity[model_index]
    ranked_indices = np.argsort(scores)[::-1][1 : top_n + 1]

    recommendations = features.iloc[ranked_indices].copy()
    recommendations["similarity_score"] = scores[ranked_indices]
    recommendations = recommendations.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    return recommendations[["model", "brand", "avg_price", "avg_rating", "positive_sentiment_pct", "similarity_score"]]
