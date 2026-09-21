from __future__ import annotations

from pathlib import Path

import plotly.express as px
import streamlit as st

from src.clustering import segment_products, summarize_cluster_insights
from src.data_pipeline import load_project_data
from src.recommender import recommend_products

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "resources" / "Mobile Reviews Sentiment null.csv"


@st.cache_data
def get_project_data():
    cleaned_df, product_df = load_project_data(DATA_PATH)
    segmented_df, cluster_summary, _, _ = segment_products(product_df)
    return cleaned_df, product_df, segmented_df, cluster_summary


st.set_page_config(page_title="Mobile Product Segmentation", layout="wide")
st.title("Global Mobile Reviews – Product Segmentation and Recommendation")

cleaned_df, product_df, segmented_df, cluster_summary = get_project_data()

left_col, center_col, right_col = st.columns(3)
left_col.metric("Products analyzed", len(product_df))
center_col.metric("Reviews cleaned", len(cleaned_df))
right_col.metric("Clusters", cluster_summary["cluster_name"].nunique())

insights = summarize_cluster_insights(cluster_summary)
with st.expander("Business insights"):
    for insight in insights:
        st.write(f"- {insight}")

brand_filter = st.sidebar.selectbox("Filter by brand", ["All brands"] + sorted(product_df["brand"].unique().tolist()))

if brand_filter == "All brands":
    filtered_product_df = product_df.copy()
    filtered_segmented_df = segmented_df.copy()
    model_options = sorted(product_df["model"].unique().tolist())
else:
    filtered_product_df = product_df[product_df["brand"] == brand_filter].copy()
    filtered_segmented_df = segmented_df[segmented_df["brand"] == brand_filter].copy()
    model_options = sorted(filtered_product_df["model"].unique().tolist())

if not model_options:
    model_options = ["No models available"]

selected_model = st.sidebar.selectbox("Choose model for recommendations", model_options)

if selected_model == "No models available":
    st.warning("No models available for the selected brand.")
    st.stop()

st.subheader("Price and rating distribution")
scatter_fig = px.scatter(
    filtered_segmented_df,
    x="avg_price",
    y="avg_rating",
    size="review_count",
    color="cluster_name",
    hover_name="model",
    title="Price vs rating",
    labels={"avg_price": "Average price (USD)", "avg_rating": "Average rating"},
)
st.plotly_chart(scatter_fig, use_container_width=True)

st.subheader("Cluster overview")
cluster_fig = px.bar(
    cluster_summary,
    x="cluster_name",
    y="avg_price",
    color="cluster_name",
    title="Average price by cluster",
    labels={"cluster_name": "Cluster", "avg_price": "Average price (USD)"},
)
st.plotly_chart(cluster_fig, use_container_width=True)

st.subheader("Brand mix")
brand_count_df = cleaned_df["brand"].value_counts().reset_index()
brand_count_df.columns = ["brand", "count"]
brand_fig = px.pie(brand_count_df, values="count", names="brand", title="Review share by brand")
st.plotly_chart(brand_fig, use_container_width=True)

st.subheader("Recommendations for selected model")
recommendations = recommend_products(filtered_product_df, selected_model, top_n=5)
st.dataframe(recommendations, use_container_width=True)

st.subheader("Processed product dataset")
st.dataframe(filtered_product_df.head(12), use_container_width=True)
