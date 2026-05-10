# 📧 EMAIL SPAM DETECTION

# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
df = pd.read_csv("https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv", sep='\t', names=["label", "message"])

print("First 5 rows:")
print(df.head())

# Step 3: Convert labels to numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 4: Split data
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Convert text to numbers
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 6: Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 7: Predict
y_pred = model.predict(X_test_vec)

# Step 8: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Step 9: Test with custom message
msg = ["Congratulations! You won a free prize"]
msg_vec = vectorizer.transform(msg)
result = model.predict(msg_vec)

if result[0] == 1:
    print("\nThis message is SPAM")
else:
    print("\nThis message is NOT SPAM")