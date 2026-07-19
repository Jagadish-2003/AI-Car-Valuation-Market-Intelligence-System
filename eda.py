import pandas as pd

df = pd.read_csv("C:/Users/jagad/Downloads/AI AND ML/ML Project/CAR DETAILS FROM CAR DEKHO.csv")

print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df.duplicated().sum())

print(df['fuel'].unique())
print(df['seller_type'].unique())
print(df['transmission'].unique())
print(df['owner'].unique())

print(df['year'].min(), df['year'].max())
print(df['selling_price'].min(), df['selling_price'].max())
print(df['km_driven'].min(), df['km_driven'].max())