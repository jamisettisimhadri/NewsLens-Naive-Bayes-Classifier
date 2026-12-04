import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# Load model and vectorizer
model = joblib.load("models/naive_bayes_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Load test dataset
df = pd.read_csv(
    "dataset/test.csv",
    header=None,
    names=["label", "title", "description"]
)

# Prepare test data
X_test = df["title"] + " " + df["description"]
y_test = df["label"]

# Transform text
X_test_tfidf = vectorizer.transform(X_test)

# Predict
y_pred = model.predict(X_test_tfidf)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

categories = ["World", "Sports", "Business", "Sci/Tech"]

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=categories,
    yticklabels=categories
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.title("NewsLens - Confusion Matrix")

plt.savefig("models/confusion_matrix.png")
plt.show()

print(classification_report(y_test, y_pred))