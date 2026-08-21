import os
import json

from flask import Flask, render_template, request
from dotenv import load_dotenv
from google import genai
from predict import predict_news


load_dotenv()

app = Flask(__name__)


# Gemini API
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    # ML Prediction
    result, confidence = predict_news(news)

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
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        ai_data = json.loads(response.text)

    except Exception as e:
        print("\n========== GEMINI ERROR ==========")
        print(repr(e))
        print("==================================\n")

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
        debug=True
    )