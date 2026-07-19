# AI-Powered Used Car Valuation & Market Intelligence System

A machine learning project that predicts a fair market price for a used car, classifies it into a market segment, and flags whether an asking price is a good deal — deployed as an interactive Streamlit web app.

## What makes this project unique

Most "used car price prediction" projects stop at a single regression model. This one combines three components:

1. **Valuation Engine** (supervised learning) — Random Forest Regressor predicts a fair price
2. **Market Segmentation** (unsupervised learning) — KMeans clustering groups cars into Budget / Economy / Mid-Range / Premium tiers
3. **Deal Intelligence** — compares a user's asking price against the prediction to flag Underpriced / Fair / Overpriced

## Project Structure

```
├── cars.csv                     # Original raw dataset (CarDekho)
├── cars_step1.csv               # Cleaned dataset (after dedup, outlier removal, feature engineering)
├── cars_final.csv               # Cleaned dataset + cluster segment labels
├── preprocessing.py              # Data cleaning & feature engineering script
├── train_model.py                # Trains & compares Linear Regression vs Random Forest, saves best model
├── clustering.py                 # KMeans market segmentation, saves cluster model
├── app.py                        # Streamlit multi-page deployment app
├── car_banner.jpg                # Hero image used on the app's home page
├── valuation_model.pkl            # Trained regression pipeline (preprocessing + model)
├── cluster_scaler.pkl             # StandardScaler used before clustering
├── kmeans_model.pkl                # Trained KMeans model
├── segment_names.pkl               # Mapping of cluster numbers to readable segment names
├── requirements.txt                # Python dependencies
├── Project_Report.docx             # Detailed written report (EDA, model comparison, rationale)
└── README.md                       # This file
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
| **EDA** | Distribution analysis, price vs fuel/transmission/brand comparisons, correlation checks |
| **Cleaning** | Remove 763 duplicate rows, fix broken brand names, group rare brands, remove statistical outliers (IQR method) |
| **Feature Engineering** | Extract `brand` from car name, compute `car_age` from `year` |
| **Regression** | Compare Linear Regression vs Random Forest → Random Forest selected (R² = 0.648, MAE ≈ ₹1.10L) |
| **Clustering** | KMeans (k=4) on price/age/km_driven → Budget / Economy / Mid-Range / Premium segments |
| **Deployment** | Multi-page Streamlit app: Home → Enter Details → Valuation Result → Market Insights |

## App Features

- **Home** — hero banner with project branding
- **Enter Car Details** — input form (brand, year, km driven, fuel, seller type, transmission, owner, optional asking price)
- **Valuation Result** — predicted fair price, market segment, deal verdict, 5 similar real listings, downloadable valuation report
- **Market Insights** — dataset-wide statistics, segment breakdown table, listings-per-segment chart, price-vs-age depreciation trend, model feature importance chart

## Dataset

CarDekho Used Car Dataset (Kaggle): `name, year, selling_price, km_driven, fuel, seller_type, transmission, owner` — 4,340 original rows, cleaned to 3,287 rows.

## Notes

- The regression model's R² (~0.65) is limited by the dataset only containing 6 usable predictive features (no engine size, horsepower, or condition data).
- k=4 was deliberately chosen for clustering over the silhouette-optimal k=2, to produce interpretable market tiers rather than a coarse binary split — see `Project_Report.docx` for the full rationale.

See **`Project_Report.docx`** for the complete write-up: detailed EDA findings, full model comparison, clustering rationale, and feature importance analysis.
