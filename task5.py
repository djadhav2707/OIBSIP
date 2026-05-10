# 📊 SALES PREDICTION USING PYTHON

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset directly
url = "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
df = pd.read_csv(url)

print("First 5 rows:")
print(df.head())

# Features & target
X = df[['TV', 'radio', 'newspaper']]
y = df['sales']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Score
score = r2_score(y_test, y_pred)
print("\nModel Score (R2):", score)