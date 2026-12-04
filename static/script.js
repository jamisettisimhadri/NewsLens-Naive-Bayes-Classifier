async function predictNews() {

    const news = document.getElementById("newsText").value.trim();
    const result = document.getElementById("result");

    if (!news) {
        result.innerHTML = "Please enter a news article.";
        return;
    }

    result.innerHTML = "Predicting...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: news })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        result.innerHTML = `
            <h3>Predicted Category: ${data.predicted_category}</h3>
            <p>Confidence: ${data.confidence}%</p>
        `;

    } catch (error) {
        result.innerHTML = "Error: " + error.message;
    }
}