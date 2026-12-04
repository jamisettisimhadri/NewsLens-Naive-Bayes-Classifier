from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
app = FastAPI(
    title="NewsLens API",
    description="News Classification using Naive Bayes",
    version="1.0"
)
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")
# Load trained model
model = joblib.load("models/naive_bayes_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Category mapping
categories = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

# Request format
class NewsRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Welcome to NewsLens API"}

@app.post("/predict")
def predict_news(request: NewsRequest):

    news_vector = vectorizer.transform([request.text])

    prediction = model.predict(news_vector)[0]

    probabilities = model.predict_proba(news_vector)[0]

    confidence = max(probabilities) * 100

    return {
        "news": request.text,
        "predicted_category": categories[prediction],
        "confidence": round(float(confidence), 2)
    }
@app.get("/ui", response_class=HTMLResponse)
async def frontend(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )