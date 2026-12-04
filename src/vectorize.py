import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
# Load training dataset
train_df = pd.read_csv(
    "dataset/train.csv",
    header=None,
    names=["label", "title", "description"]
)
# Load testing dataset
test_df = pd.read_csv(
    "dataset/test.csv",
    header=None,
    names=["label", "title", "description"]
)
# Combine title and description
X_train = train_df["title"] + " " + train_df["description"]
X_test = test_df["title"] + " " + test_df["description"]
# Apply TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2)
)
# Fit only on training data
X_train_tfidf = vectorizer.fit_transform(X_train)
# Transform testing data
X_test_tfidf = vectorizer.transform(X_test)
# Save vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
print("Training shape:", X_train_tfidf.shape)
print("Testing shape:", X_test_tfidf.shape)

print("Total vocabulary:", len(vectorizer.vocabulary_))