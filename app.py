import os
import json

from flask import Flask, render_template, request
from dotenv import load_dotenv
from google import genai
from predict import predict_news


load_dotenv()

app = Flask(__name__)


# Gemini API
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form.get("news", "").strip()
    if not news or len(news) > 20000:
        return render_template("index.html", prediction="Enter news text between 1 and 20,000 characters.", confidence=0, ai_data={"reason": "Input validation failed.", "indicators": [], "summary": ""}, news=news), 400

    # ML Prediction
    try:
        result, confidence = predict_news(news)
    except Exception:
        app.logger.exception("Classifier processing failed")
        return render_template("index.html", prediction="Classifier unavailable", confidence=0, ai_data={"reason": "The model could not process this request.", "indicators": [], "summary": ""}, news=news), 503

    # Gemini Prompt
    prompt = f"""
Analyze the following news text along with the Machine Learning prediction.

News:
{news}

ML Prediction:
{result}

Confidence:
{confidence}%

Return ONLY valid JSON in exactly this format:

{{
    "reason": "Briefly explain why this news may be real or fake",
    "indicators": [
        "Indicator 1",
        "Indicator 2",
        "Indicator 3"
    ],
    "summary": "Give a short and simple summary of the news"
}}

Rules:
- Return only valid JSON.
- Do not use Markdown.
- Do not say the news is definitely true or definitely false.
- Keep the response concise.
"""

    try:
        if client is None:
            raise RuntimeError("Optional Gemini explanation is not configured")
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        ai_data = json.loads(response.text)
        if not isinstance(ai_data, dict):
            raise ValueError("Expected a JSON object")
        ai_data = {
            "reason": str(ai_data.get("reason", "")),
            "indicators": [str(x) for x in ai_data.get("indicators", [])] if isinstance(ai_data.get("indicators", []), list) else [],
            "summary": str(ai_data.get("summary", ""))
        }

    except Exception as e:
        app.logger.info("Optional explanation unavailable")

        ai_data = {
            "reason": "Gemini AI analysis could not be generated.",
            "indicators": [
                "AI service is currently unavailable."
            ],
            "summary": "No AI summary is available."
        }

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        ai_data=ai_data,
        news=news
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )