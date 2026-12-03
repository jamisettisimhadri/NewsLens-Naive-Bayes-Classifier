import joblib

# Load saved model and vectorizer
model = joblib.load("models/naive_bayes_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# News category mapping
categories = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

# Get news input
news = input("Enter news article: ")

# Convert text into TF-IDF vector
news_vector = vectorizer.transform([news])

# Predict category
prediction = model.predict(news_vector)

# Get prediction confidence
probability = model.predict_proba(news_vector)

category = categories[prediction[0]]
confidence = max(probability[0]) * 100

print("\nPredicted Category:", category)
print("Confidence:", round(confidence, 2), "%")