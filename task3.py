# 🚗 CAR PRICE PREDICTION (FINAL FIX)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
url = "https://raw.githubusercontent.com/selva86/datasets/master/Cars93_miss.csv"
df = pd.read_csv(url)

print("First 5 rows:")
print(df.head())

# Fill missing values instead of dropping
df = df.fillna(df.mean(numeric_only=True))

# Select important numeric columns
df = df[['Price', 'EngineSize', 'Horsepower', 'MPG.city', 'Weight']]

# Features & target
X = df.drop('Price', axis=1)
y = df['Price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Score
score = r2_score(y_test, y_pred)
print("\nModel Score (R2):", score)