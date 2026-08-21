from predict import predict_news

news = input("Enter News : ")

result, confidence = predict_news(news)

print("\nPrediction :", result)
print("Confidence :", confidence, "%")