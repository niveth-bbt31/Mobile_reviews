# Mobile Product Segmentation and Recommendation System

This project builds a full end-to-end Python workflow for mobile product analysis using the provided global mobile reviews dataset. It covers data cleaning, exploratory analysis, K-Means clustering, and a similarity-based recommendation engine.

## Project goals

- Clean and preprocess the raw mobile reviews CSV
- Aggregate the data into a product-level dataset
- Use clustering to reveal price and performance segments
- Recommend similar products using cosine similarity
- Package the solution in an interactive Streamlit dashboard

## Dataset

The dataset is stored in `resources/Mobile Reviews Sentiment null.csv` and contains around 50,000 review rows across different brands, countries, and mobile models.

## Folder structure

- `app.py` – Streamlit dashboard
- `main.py` – pipeline runner that creates cleaned and segmented output files
- `src/data_pipeline.py` – cleaning and product aggregation logic
- `src/clustering.py` – K-Means segmentation and cluster insight generation
- `src/recommender.py` – cosine similarity recommendation engine
- `resources/` – raw data file and project PDF requirement file
- `data/` – generated cleaned data and processed CSV outputs

## How to run

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline:
   ```bash
   python main.py
   ```
4. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## Key insights

- The dataset includes 22 mobile models clustered into price-driven segments.
- Premium Apple models lead in average price and maintain strong ratings.
- Budget-friendly Realme and Xiaomi products offer competitive value and strong review volume.
- K-Means segmentation creates clear groupings that map well to premium, mid-range, value, and budget categories.

## Notes

- Missing values are handled via median or mode imputation.
- Duplicates are removed before analysis.
- Product recommendations are generated using scaled numeric features and one-hot encoded brand information.
