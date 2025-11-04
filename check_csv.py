import pandas as pd

df = pd.read_csv("career_data.csv")
print("Columns:", df.columns.tolist())
print(df.head())
