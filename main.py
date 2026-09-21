from __future__ import annotations

from pathlib import Path

from src.clustering import segment_products, summarize_cluster_insights
from src.data_pipeline import load_project_data, save_processed_files
from src.recommender import recommend_products


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "resources" / "Mobile Reviews Sentiment null.csv"
OUTPUT_DIR = ROOT_DIR / "data"


def run_pipeline() -> dict:
    cleaned_df, product_df = load_project_data(DATA_PATH)
    save_processed_files(cleaned_df, product_df, OUTPUT_DIR)

    segmented_df, cluster_summary, _, _ = segment_products(product_df)
    segmented_df.to_csv(OUTPUT_DIR / "product_segments.csv", index=False)
    cluster_summary.to_csv(OUTPUT_DIR / "cluster_summary.csv", index=False)

    sample_recommendations = recommend_products(product_df, selected_model=product_df["model"].iloc[0], top_n=5)
    insights = summarize_cluster_insights(cluster_summary)

    return {
        "cleaned_rows": len(cleaned_df),
        "product_rows": len(product_df),
        "cluster_summary": cluster_summary,
        "sample_recommendations": sample_recommendations,
        "insights": insights,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print(f"Cleaned review rows: {result['cleaned_rows']}")
    print(f"Product-level rows: {result['product_rows']}")
    print("Cluster insights:")
    for insight in result["insights"]:
        print(f"- {insight}")
    print("\nTop recommendations for the first product:")
    print(result["sample_recommendations"].to_string(index=False))
