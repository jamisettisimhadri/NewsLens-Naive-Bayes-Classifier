import pandas as pd
import joblib

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load vectorized data
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

train_df = pd.read_csv(
    "dataset/train.csv",
    header=None,
    names=["label", "title", "description"]
)

test_df = pd.read_csv(
    "dataset/test.csv",
    header=None,
    names=["label", "title", "description"]
)

X_train = train_df["title"] + " " + train_df["description"]
X_test = test_df["title"] + " " + test_df["description"]

y_train = train_df["label"]
y_test = test_df["label"]

# Convert text into TF-IDF vectors
X_train_tfidf = vectorizer.transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Create Naive Bayes model
model = MultinomialNB(alpha=0.1)

# Train model
model.fit(X_train_tfidf, y_train)

# Predict test data
y_pred = model.predict(X_test_tfidf)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model, "models/naive_bayes_model.pkl")

print("\nModel saved successfully!")