import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

# 1. How is price distributed?
plt.hist(df['selling_price'], bins=50)
plt.title("Selling Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()

# 2. Does fuel type affect price?
df.boxplot(column='selling_price', by='fuel')
plt.title("Price by Fuel Type")
plt.show()

# 3. Does transmission affect price?
df.boxplot(column='selling_price', by='transmission')
plt.title("Price by Transmission")
plt.show()