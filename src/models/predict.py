import joblib


def predict_sentiment(texts):

    model = joblib.load(
        "models/sentiment_model.pkl"
    )

    predictions = model.predict(texts)

    return predictions
