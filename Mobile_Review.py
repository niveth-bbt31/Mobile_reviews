from __future__ import annotations
import streamlit as st
import seaborn as sns
import pandas as pd
from pathlib import Path
import plotly.express as px
import joblib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

#=================================DATA HANDLING FROM DATASET WHICH IS IN CSV FORMAT================================
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "resources" / "Mobile Reviews Sentiment null.csv"
OUTPUT_DIR = ROOT_DIR / "data"

#=====================Read CSv file to DataFrame and clean the data=========================
raw_df = pd.read_csv(DATA_PATH)
cleaned_df = raw_df.dropna(how="all").copy()  #null values removed

# Remove duplicate rows
duplicate_count = cleaned_df.duplicated().sum()
cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)

# Convert numeric columns
numeric_columns = [
    "review_id", "age", "price_usd", "exchange_rate_to_usd", "rating",
    "battery_life_rating", "camera_rating", "performance_rating",
    "design_rating", "display_rating", "helpful_votes"
]

for column in numeric_columns:
    cleaned_df[column] = pd.to_numeric(cleaned_df[column], errors="coerce")

# Fill missing numeric values using median
for column in numeric_columns:
    cleaned_df[column] = cleaned_df[column].fillna(cleaned_df[column].median())

# Fill missing text values
text_columns = cleaned_df.select_dtypes(include=["object", "string"]).columns
for column in text_columns:
    cleaned_df[column] = cleaned_df[column].fillna("Unknown")

# Standardize verified_purchase
cleaned_df["verified_purchase"] = (
    cleaned_df["verified_purchase"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin({"true", "yes", "1", "y"})
)

# Convert review_date
cleaned_df["review_date"] = pd.to_datetime(cleaned_df["review_date"], errors="coerce")

# ================= IMPROVED MISSING-VALUE HANDLING =================

# Fill missing sentiment values with the most common sentiment
sentiment_mode = cleaned_df["sentiment"].mode(dropna=True)

if not sentiment_mode.empty:
    cleaned_df["sentiment"] = cleaned_df["sentiment"].replace(
        "Unknown", pd.NA
    ).fillna(sentiment_mode.iloc[0])
else:
    cleaned_df["sentiment"] = cleaned_df["sentiment"].fillna("Neutral")

# Fill missing review dates with the median valid review date
valid_dates = cleaned_df["review_date"].dropna()

if not valid_dates.empty:
    median_review_date = valid_dates.median()
    cleaned_df["review_date"] = cleaned_df["review_date"].fillna(
        median_review_date
    )
else:
    cleaned_df["review_date"] = pd.to_datetime(
        cleaned_df["review_date"], errors="coerce"
    )

# Avoid treating review_id as a measurement value
cleaned_df["review_id"] = pd.to_numeric(
    cleaned_df["review_id"], errors="coerce"
).astype("Int64")

# Remove rows where review_id is missing
cleaned_df = cleaned_df.dropna(subset=["review_id"])
cleaned_df = cleaned_df.reset_index(drop=True)

print("Missing values after preprocessing:")
print(cleaned_df.isna().sum())

print("Duplicate rows removed:", duplicate_count)
print("Remaining missing values:", cleaned_df.isna().sum().sum())

cleaned_df.to_csv(
    OUTPUT_DIR / "cleaned_mobile_reviews.csv",
    index=False
)

# ===================== DATA PREPROCESSING =====================
# Create a copy for machine-learning features
featured_df = cleaned_df.copy()

# Convert date-related fields
featured_df["review_date"] = pd.to_datetime(featured_df["review_date"], errors="coerce")
featured_df["review_year"] = featured_df["review_date"].dt.year
featured_df["review_month"] = featured_df["review_date"].dt.month
featured_df["review_day"] = featured_df["review_date"].dt.day
featured_df["review_dayofweek"] = featured_df["review_date"].dt.dayofweek

# Age groups create bins and labels for age groups
featured_df["age_group"] = pd.cut(featured_df["age"],
    bins=[0, 18, 25, 35, 50, 100],
    labels=["<18", "18-25", "26-35", "36-50", "50+"],
    include_lowest=True
)

# Price categories for the range and create quartiles for price categories
featured_df["price_category"] = pd.qcut(featured_df["price_usd"],q=4,labels=["Budget", "Mid-range", "Premium", "Flagship"])

# Sentiment score
sentiment_mapping = {"Negative": -1, "Neutral": 0, "Positive": 1}
featured_df["sentiment_score"] = (featured_df["sentiment"].map(sentiment_mapping).fillna(0))

# Average product specification rating
rating_columns = [
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

featured_df["average_spec_rating"] = (featured_df[rating_columns].mean(axis=1))

# Helpful-vote ratio
featured_df["helpful_vote_ratio"] = (
    featured_df["helpful_votes"] /
    (featured_df["helpful_votes"].max() + 1)
)

# ===================== EXPLORATORY DATA ANALYSIS =====================

print("\nDataset Shape:", cleaned_df.shape)
print("\nDataset Information:")
print(cleaned_df.info())

print("\nMissing Values:")
print(cleaned_df.isna().sum())

print("\nNumerical Summary:")
print(cleaned_df.describe())

print("\nSentiment Distribution:")
print(cleaned_df["sentiment"].value_counts())

print("\nBrand Distribution:")
print(cleaned_df["brand"].value_counts().head(10))

print("\nTop Reviewed Models:")
print(cleaned_df["model"].value_counts().head(10))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Rating distribution
plt.figure(figsize=(8, 5))
cleaned_df["rating"].hist(bins=5, edgecolor="black")
plt.title("Overall Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_rating_distribution.png")
plt.show()

# Sentiment distribution
plt.figure(figsize=(8, 5))
cleaned_df["sentiment"].value_counts().plot(kind="bar")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Review Count")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_sentiment_distribution.png")
plt.show()

# Price by sentiment
plt.figure(figsize=(9, 5))
for sentiment in cleaned_df["sentiment"].dropna().unique():
    subset = cleaned_df[
        cleaned_df["sentiment"] == sentiment
    ]["price_usd"]
    plt.hist(subset, bins=30, alpha=0.5, label=sentiment)

plt.title("Price Distribution by Sentiment")
plt.xlabel("Price (USD)")
plt.ylabel("Review Count")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_price_by_sentiment.png")
plt.show()

# Correlation heatmap
numeric_df = cleaned_df.select_dtypes(include="number")

plt.figure(figsize=(10, 8))
plt.imshow(numeric_df.corr(), cmap="coolwarm", aspect="auto")
plt.colorbar()
plt.xticks(
    range(len(numeric_df.columns)),
    numeric_df.columns,
    rotation=90
)
plt.yticks(range(len(numeric_df.columns)), numeric_df.columns)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_correlation_heatmap.png")
plt.show()

# Encode categorical variables for machine-learning use
encoded_df = pd.get_dummies(
    featured_df,
    columns=["brand", "model", "country", "currency",
             "language", "sentiment", "age_group",
             "price_category"],
    drop_first=True
)

encoded_df.to_csv(
    OUTPUT_DIR / "mobile_reviews_features.csv",
    index=False
)

featured_df.to_csv(
    OUTPUT_DIR / "mobile_reviews_featured.csv",
    index=False
)

print("\nFeature-engineered shape:", featured_df.shape)
print("ML-ready shape:", encoded_df.shape)

# ================= STREAMLIT DEPLOYMENT =================

page = st.sidebar.radio("Navigation",["Product Analysis Dashboard", "Product Recommendations"])

if page == "Product Analysis Dashboard":
    # Existing title, metrics, insights, and charts
    st.set_page_config(
        page_title="Mobile Review Analytics",
        layout="wide"
    )

    st.title("Mobile Reviews Analysis and Recommendation")

    # KPIs
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Reviews", len(cleaned_df))
    col2.metric("Models", cleaned_df["model"].nunique())
    col3.metric("Brands", cleaned_df["brand"].nunique())

    # EDA: Sentiment
    st.subheader("Sentiment Distribution")
    sentiment_fig = px.bar(
        cleaned_df["sentiment"].value_counts().reset_index(),
        x="sentiment",
        y="count",
        title="Sentiment Distribution"
    )
    st.plotly_chart(sentiment_fig, use_container_width=True)

    # EDA: Rating
    st.subheader("Rating Distribution")
    rating_fig, rating_axis = plt.subplots(figsize=(8, 5))
    sns.histplot(cleaned_df["rating"], bins=5, kde=True, ax=rating_axis)
    st.pyplot(rating_fig)

    # EDA: Price vs Rating
    st.subheader("Price vs Rating")
    scatter_fig = px.scatter(
        cleaned_df,
        x="price_usd",
        y="rating",
        color="sentiment",
        hover_data=["brand", "model"],
        title="Price vs Rating"
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

# ================= PRODUCT SEGMENTATION =================
elif page == "Product Recommendations":
    st.set_page_config(
        page_title="Mobile Product Segmentation",
        layout="wide"
    )
    st.title("Mobile Product Segmentation and Recommendation")
    product_df = cleaned_df.groupby("model", as_index=False).agg(
        brand=("brand", "first"),
        average_price=("price_usd", "mean"),
        average_rating=("rating", "mean"),
        battery_rating=("battery_life_rating", "mean"),
        camera_rating=("camera_rating", "mean"),
        performance_rating=("performance_rating", "mean"),
        design_rating=("design_rating", "mean"),
        display_rating=("display_rating", "mean"),
        helpful_votes=("helpful_votes", "mean"),
        review_count=("review_id", "count")
    )

    price_rating_corr = product_df["average_price"].corr(product_df["average_rating"])

    print(f"Product-level price/rating correlation: {price_rating_corr:.3f}")
    st.metric("Product-level price/rating correlation",f"{price_rating_corr:.3f}")

    cluster_columns = [
        "average_price",
        "average_rating",
        "battery_rating",
        "camera_rating",
        "performance_rating",
        "design_rating",
        "display_rating",
        "helpful_votes",
        "review_count"
    ]

    cluster_data = product_df[cluster_columns].fillna(
        product_df[cluster_columns].median()
    )

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_data)

    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=20
    )

    product_df["cluster"] = kmeans.fit_predict(scaled_data)

# ========================= CLUSTER ANALYSIS ========================

    # Name clusters based on average price
    price_order = (
        product_df.groupby("cluster")["average_price"]
        .mean()
        .sort_values()
    )

    cluster_names = ["Budget", "Mid-range", "Premium", "Luxury"]
    cluster_name_map = dict(zip(price_order.index, cluster_names))

    product_df["cluster_name"] = (
        product_df["cluster"].map(cluster_name_map)
    )

    # Cluster summary
    cluster_summary = product_df.groupby(
        "cluster_name", as_index=False
    ).agg(
        model_count=("model", "count"),
        average_price=("average_price", "mean"),
        average_rating=("average_rating", "mean"),
        average_review_count=("review_count", "mean"),
        average_battery=("battery_rating", "mean"),
        average_camera=("camera_rating", "mean"),
        average_performance=("performance_rating", "mean")
    ).sort_values("average_price")

    print("\nCluster Summary:")
    print(cluster_summary)

    cluster_summary.to_csv(
        OUTPUT_DIR / "product_cluster_summary.csv",
        index=False
    )

    # Generate business insights
    cluster_insights = []

    for _, row in cluster_summary.iterrows():
        cluster_insights.append(
            f"{row['cluster_name']} segment contains "
            f"{int(row['model_count'])} models. "
            f"Average price: ${row['average_price']:.2f}; "
            f"average rating: {row['average_rating']:.2f}; "
            f"average reviews: {row['average_review_count']:.1f}."
        )

    print("\nCluster Insights:")
    for insight in cluster_insights:
        print("-", insight)

    pd.DataFrame(
        {"cluster_insight": cluster_insights}
    ).to_csv(
        OUTPUT_DIR / "cluster_insights.csv",
        index=False
    )

    # Save clustered products
    product_df.to_csv(
        OUTPUT_DIR / "segmented_products.csv",
        index=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(kmeans, OUTPUT_DIR / "kmeans_model.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "cluster_scaler.joblib")

    loaded_scaler = joblib.load(OUTPUT_DIR / "cluster_scaler.joblib")
    loaded_model = joblib.load(OUTPUT_DIR / "kmeans_model.joblib")

    test_scaled = loaded_scaler.transform(cluster_data)
    test_clusters = loaded_model.predict(test_scaled)

    product_df["test_cluster"] = test_clusters

    # ================= PRODUCT RECOMMENDATIONS =================

    recommendation_scaler = StandardScaler()
    recommendation_data = recommendation_scaler.fit_transform(
        cluster_data
    )

    similarity_matrix = cosine_similarity(recommendation_data)

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=product_df["model"],
        columns=product_df["model"]
    )

    st.subheader("Product Recommendation")

    selected_model = st.selectbox(
        "Choose a mobile model",
        product_df["model"].unique()
    )

    recommendation_scores = (
        similarity_df[selected_model]
        .drop(selected_model)
        .sort_values(ascending=False)
        .head(5)
    )

    recommendations = product_df[
        product_df["model"].isin(recommendation_scores.index)
    ][
        ["model", "brand", "average_price",
         "average_rating", "cluster"]
    ].copy()

    recommendations["similarity_score"] = (
        recommendations["model"].map(recommendation_scores)
    )

    recommendations = recommendations.sort_values("similarity_score",ascending=False).reset_index(drop=True)
    recommendations.insert(0,"No.",range(1, len(recommendations) + 1))

    st.dataframe(recommendations,hide_index=True,use_container_width=True)


    # ================= CLUSTER VISUALIZATION =================

    cluster_fig = px.scatter(
        product_df,
        x="average_price",
        y="average_rating",
        color="cluster_name",
        size="review_count",
        hover_name="model",
        title="Product Clusters"
    )

    st.plotly_chart(cluster_fig, use_container_width=True)

    st.subheader("Insights & Reporting")

    top_products = product_df.sort_values(
        "average_rating", ascending=False
    ).head(10)

    low_products = product_df.sort_values("average_rating", ascending=True).head(10)

    print("\nTop Performing Products:")
    print(top_products[["model", "average_rating", "average_price"]])

    print("\nLow Performing Products:")
    print(low_products[["model", "average_rating", "average_price"]])

    st.write("### Top Performing Products")
    top_products = (top_products.reset_index(drop=True).copy()
    )
    top_products.insert(0, "No.", range(1, len(top_products) + 1))
    st.dataframe(top_products[["model", "brand", "average_rating", "average_price"]],hide_index=True,use_container_width=True)

    st.write("### Low Performing Products")
    low_products = (low_products.reset_index(drop=True).copy())
    low_products.insert(0, "No.", range(1, len(low_products) + 1))
    st.dataframe(low_products[["model", "brand", "average_rating", "average_price"]], hide_index=True,use_container_width=True)

    price_rating_correlation = cleaned_df["price_usd"].corr(
        cleaned_df["rating"]
    )

    print("\nPrice-Rating Correlation:",
          round(price_rating_correlation, 3))

    st.metric(
        "Price-Rating Correlation",
        round(price_rating_correlation, 3)
    )

    customer_preferences = (
        cleaned_df.groupby("model", as_index=False)
        .agg(
            review_count=("review_id", "count"),
            average_rating=("rating", "mean")
        )
        .sort_values(["review_count", "average_rating"],
                     ascending=[False, False])
    )

    print("\nCustomer Preferences:")
    print(customer_preferences.head(10))

    st.write("### Customer Preference Patterns")
    customer_preferences = (customer_preferences.head(10).reset_index(drop=True).copy())
    customer_preferences.insert(0, "No.",range(1, len(customer_preferences) + 1))

    st.dataframe(customer_preferences.head(10),hide_index=True,use_container_width=True)

# ========================== END-TO-END OUTPUT ============================

cleaned_df.to_csv(
    OUTPUT_DIR / "final_cleaned_reviews.csv",
    index=False
)

# Save final featured and clustered datasets
featured_df.to_csv(
    OUTPUT_DIR / "final_featured_reviews.csv",
    index=False
)





