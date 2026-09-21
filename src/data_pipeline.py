from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_amount(value: object) -> float:
    """Convert strings like '$1,010.68' and '₹27996.73' into a float."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return np.nan
    cleaned = text.replace(",", "").replace(" ", "")
    match = re.findall(r"[-+]?\d*\.?\d+", cleaned)
    if not match:
        return np.nan
    return float(match[0])


def clean_reviews(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean the mobile reviews dataset."""
    cleaned = raw_df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    cleaned["review_id"] = pd.to_numeric(cleaned["review_id"], errors="coerce").astype("Int64")
    cleaned["age"] = pd.to_numeric(cleaned["age"], errors="coerce")
    cleaned["price_usd"] = pd.to_numeric(cleaned["price_usd"], errors="coerce")
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce")
    cleaned["exchange_rate_to_usd"] = pd.to_numeric(cleaned["exchange_rate_to_usd"], errors="coerce")
    cleaned["verified_purchase"] = cleaned["verified_purchase"].fillna(False).astype(str).str.lower().isin({"true", "yes", "1", "y"})
    cleaned["source"] = cleaned["source"].fillna("Unknown")
    cleaned["customer_name"] = cleaned["customer_name"].fillna("Unknown")
    cleaned["brand"] = cleaned["brand"].fillna("Unknown")
    cleaned["model"] = cleaned["model"].fillna("Unknown")
    cleaned["country"] = cleaned["country"].fillna("Unknown")
    cleaned["currency"] = cleaned["currency"].fillna("USD")
    cleaned["language"] = cleaned["language"].fillna("Unknown")
    cleaned["sentiment"] = cleaned["sentiment"].fillna(cleaned["sentiment"].mode(dropna=True).iloc[0] if cleaned["sentiment"].mode().size else "Neutral")

    cleaned["price_local"] = cleaned["price_local"].apply(parse_amount)
    cleaned["price_local"] = cleaned["price_local"].fillna(cleaned["price_usd"] * cleaned["exchange_rate_to_usd"])
    cleaned["price_usd"] = cleaned["price_usd"].fillna(cleaned["price_local"] / cleaned["exchange_rate_to_usd"])

    numeric_cols = [
        "battery_life_rating",
        "camera_rating",
        "performance_rating",
        "design_rating",
        "display_rating",
        "helpful_votes",
    ]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cleaned["review_date"] = pd.to_datetime(cleaned["review_date"], errors="coerce")
    cleaned["rating"] = cleaned["rating"].fillna(cleaned["rating"].median())
    cleaned["price_usd"] = cleaned["price_usd"].fillna(cleaned["price_usd"].median())

    return cleaned


def build_product_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the cleaned review dataset to product/model level."""
    product_df = cleaned_df.groupby("model", as_index=False).agg(
        brand=("brand", "first"),
        avg_price=("price_usd", "mean"),
        avg_rating=("rating", "mean"),
        positive_sentiment_pct=("sentiment", lambda s: (s == "Positive").mean() * 100),
        neutral_sentiment_pct=("sentiment", lambda s: (s == "Neutral").mean() * 100),
        negative_sentiment_pct=("sentiment", lambda s: (s == "Negative").mean() * 100),
        review_count=("review_id", "count"),
        avg_battery=("battery_life_rating", "mean"),
        avg_camera=("camera_rating", "mean"),
        avg_performance=("performance_rating", "mean"),
        avg_design=("design_rating", "mean"),
        avg_display=("display_rating", "mean"),
        avg_helpful_votes=("helpful_votes", "mean"),
        verified_purchase_rate=("verified_purchase", "mean"),
        avg_age=("age", "mean"),
    )
    product_df = product_df.sort_values("avg_price", ascending=False).reset_index(drop=True)
    return product_df


def save_processed_files(cleaned_df: pd.DataFrame, product_df: pd.DataFrame, output_dir: Path | str) -> tuple[Path, Path]:
    """Write cleaned reviews and model-level features to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = output_dir / "cleaned_mobile_reviews.csv"
    product_path = output_dir / "product_features.csv"

    cleaned_df.to_csv(cleaned_path, index=False)
    product_df.to_csv(product_path, index=False)
    return cleaned_path, product_path


def load_project_data(data_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full cleaning and feature aggregation workflow."""
    csv_path = Path(data_path)
    raw_df = pd.read_csv(csv_path)
    cleaned_df = clean_reviews(raw_df)
    product_df = build_product_features(cleaned_df)
    return cleaned_df, product_df
