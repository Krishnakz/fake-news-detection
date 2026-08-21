import joblib

# Load saved model and vectorizer
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")


def predict_news(news_text):
    transformed = vectorizer.transform([news_text])

    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed).max() * 100

    if prediction == 1:
        result = "Real News ✅"
    else:
        result = "Fake News ❌"

    return result, round(probability, 2)