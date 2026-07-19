import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("C:/Users/jagad/Downloads/AI AND ML/ML Project/cars_step1.csv")

# Features (X) and target (y)
X = df.drop(columns=['selling_price', 'name', 'year'])
y = df['selling_price']

# Which columns are text (categorical) vs numbers
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']

# Convert categorical text columns into numeric (one-hot encoding)
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
], remainder='passthrough')

# Split data: 80% to train the model, 20% to test it
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression
lr_pipeline = Pipeline([('prep', preprocessor), ('model', LinearRegression())])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)

print("Linear Regression R2:", r2_score(y_test, lr_preds))
print("Linear Regression MAE:", mean_absolute_error(y_test, lr_preds))

# Train Random Forest
rf_pipeline = Pipeline([('prep', preprocessor), ('model', RandomForestRegressor(n_estimators=200, random_state=42))])
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)

print("Random Forest R2:", r2_score(y_test, rf_preds))
print("Random Forest MAE:", mean_absolute_error(y_test, rf_preds))

import joblib

joblib.dump(rf_pipeline, "valuation_model.pkl")
print("Model saved as valuation_model.pkl")