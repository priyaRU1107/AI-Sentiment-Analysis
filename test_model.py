
import joblib

model = joblib.load("models/sentiment_model.pkl")


def test_positive_review():
    result = model.predict(["I love this product"])[0]
    assert result == "Positive"


def test_negative_review():
    result = model.predict(["Terrible customer service"])[0]
    assert result == "Negative"


def test_neutral_review():
    result = model.predict(["The package arrived yesterday"])[0]
    assert result == "Neutral"


def test_prediction_is_valid():
    result = model.predict(["This is a product"])[0]

    assert result in ["Positive", "Negative", "Neutral"]
