# AI-Powered Used Car Valuation & Market Intelligence System

A machine learning project that predicts a fair market price for a used car, classifies it into a market segment, and flags whether an asking price is a good deal — deployed as an interactive, multi-page Streamlit web app.

## What makes this project unique

Most "used car price prediction" projects stop at a single regression model. This one combines three components:

1. **Valuation Engine** (supervised learning) — Random Forest Regressor predicts a fair price
2. **Market Segmentation** (unsupervised learning) — KMeans clustering groups cars into **Budget / Economy / Premium** tiers
3. **Deal Intelligence** — compares a user's asking price against the prediction to flag Underpriced / Fair / Overpriced

## Project Structure

```
├── CAR DETAILS FROM CAR DEKHO.csv   # Original raw dataset (CarDekho)
├── cars_step1.csv                    # Cleaned dataset (after dedup, outlier removal, feature engineering)
├── cars_final.csv                    # Cleaned dataset + cluster segment labels
├── eda.py                            # Initial data exploration (shape, nulls, duplicates, unique values)
├── visualize.py                      # EDA plots (price distribution, price vs fuel/transmission)
├── preprocessing.py                  # Data cleaning & feature engineering script
├── train_model.py                    # Trains & compares Linear Regression vs Random Forest, saves best model
├── clustering.py                     # KMeans market segmentation, saves cluster model
├── app.py                            # Streamlit multi-page deployment app
├── car_banner.jpg                    # Hero image used on the Home page
├── page_background.jpg               # Background image used on Form/Result/Insights pages
├── valuation_model.pkl                # Trained regression pipeline (preprocessing + model)
├── cluster_scaler.pkl                 # StandardScaler used before clustering
├── kmeans_model.pkl                    # Trained KMeans model
├── segment_names.pkl                   # Mapping of cluster numbers to readable segment names
├── requirements.txt                    # Python dependencies
├── Project_Report.docx                 # Detailed written report (EDA, model comparison, rationale)
└── README.md                           # This file
```

## Setup & Installation

1. Install Python 3.12+ and create a virtual environment (recommended):
   ```
   python -m venv venv
   venv\Scripts\activate      # Windows
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## How to Run

Run these in order (only needed once, or after changing the dataset):

```
python preprocessing.py
python train_model.py
python clustering.py
```

Then launch the app:

```
python -m streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

## Pipeline Summary

| Stage | What Happens |
|---|---|
| **EDA** | Distribution analysis, price vs fuel/transmission comparisons, duplicate/null checks |
| **Cleaning** | Remove 763 duplicate rows, fix broken brand names, group rare brands into "Other", remove statistical outliers (IQR method) |
| **Feature Engineering** | Extract `brand` from car name, compute `car_age` from `year` |
| **Regression** | Compare Linear Regression vs Random Forest → Random Forest selected (R² = 0.648, MAE ≈ ₹1.10L) |
| **Clustering** | KMeans (k=3) on price/age/km_driven → Budget / Economy / Premium segments |
| **Deployment** | Multi-page Streamlit app: Home → Enter Details → Valuation Result → Market Insights |

## App Features

- **Home** — full-screen hero banner with project branding and a one-line pitch covering all three ML components
- **Enter Car Details** — input form (brand, year, km driven, fuel, seller type, transmission, owner, optional asking price)
- **Valuation Result** — predicted fair price, market segment, deal verdict, 5 similar real listings, downloadable valuation report (.txt)
- **Market Insights** — dataset-wide statistics, segment breakdown table, listings-per-segment chart, price-vs-age depreciation trend, model feature importance chart (top 10 factors driving price, in plain language)

## Dataset

CarDekho Used Car Dataset (Kaggle): `name, year, selling_price, km_driven, fuel, seller_type, transmission, owner` — 4,340 original rows, cleaned to 3,287 rows.

## Market Segments

| Segment | Avg. Price | Avg. Age | Avg. Km Driven |
|---|---|---|---|
| Premium | ₹5,68,650 | 4 yrs | 35,158 |
| Economy | ₹3,90,868 | 7 yrs | 97,961 |
| Budget | ₹1,56,677 | 12 yrs | 72,882 |

## Notes

- The regression model's R² (~0.65) is limited by the dataset only containing 6 usable predictive features (no engine size, horsepower, or condition data).
- Clustering uses k=3 for cleaner, more interpretable market tiers — the segment is driven by the car's **predicted price**, age, and mileage together, not brand alone (e.g. an older luxury brand can still land in Premium due to its higher predicted value).
- Feature importance analysis shows `car_age` is by far the strongest driver of price, followed by `km_driven` and fuel type — brand identity contributes comparatively little once age and usage are accounted for.

See **`Project_Report.docx`** for the complete write-up: detailed EDA findings, full model comparison, clustering rationale, and feature importance analysis.


STREAMLIT URL : https://ai-car-valuation-and-market-intelligence-system.streamlit.app/
