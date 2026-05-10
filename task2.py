# 📊 UNEMPLOYMENT ANALYSIS (FINAL CODE)

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load dataset
df = pd.read_csv(r"C:\Users\deepi\OneDrive\Desktop\iris_project\unemployment.csv")

# Step 3: Check columns (IMPORTANT)
print("Columns in dataset:")
print(df.columns)

# Step 4: Display first rows
print("\nFirst 5 rows:")
print(df.head())

# Step 5: Rename columns (based on common dataset)
df.columns = [col.strip() for col in df.columns]

# Step 6: Handle missing values
print("\nMissing values:")
print(df.isnull().sum())

df = df.dropna()

# Step 7: Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Step 8: Line Plot (Unemployment over time)
plt.figure(figsize=(10,5))
sns.lineplot(x='Date', y='Estimated Unemployment Rate (%)', data=df)
plt.title("Unemployment Rate Over Time")
plt.xticks(rotation=45)
plt.show()

# Step 9: Bar Plot (Region-wise)
plt.figure(figsize=(12,6))
sns.barplot(x='Region', y='Estimated Unemployment Rate (%)', data=df)
plt.title("Region-wise Unemployment Rate")
plt.xticks(rotation=90)
plt.show()

# Step 10: Heatmap
pivot = df.pivot_table(
    values='Estimated Unemployment Rate (%)',
    index='Region',
    columns='Date'
)

sns.heatmap(pivot, cmap='coolwarm')
plt.title("Heatmap of Unemployment Rate")
plt.show()