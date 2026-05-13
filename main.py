from sklearn.model_selection import train_test_split

from src.data.load_data import load_data
from src.data.preprocess import clean_text

from src.models.train import train_model
from src.models.predict import predict_sentiment
from src.models.evaluate import evaluate_model

from src.utils.helpers import print_separator


def main():

    print_separator()
    print("Loading dataset...")
    print_separator()

    df = load_data("data/raw/sample.csv")

    print(df.head())

    print_separator()
    print("Preprocessing text...")
    print_separator()

    df["clean_text"] = df["text"].apply(clean_text)

    X = df["clean_text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print_separator()
    print("Training model...")
    print_separator()

    model = train_model(
        X_train,
        y_train
    )

    print("Model training completed")

    print_separator()
    print("Evaluating model...")
    print_separator()

    evaluation = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("Accuracy:")
    print(evaluation["accuracy"])

    print("\nClassification Report:")
    print(evaluation["classification_report"])

    print("\nConfusion Matrix:")
    print(evaluation["confusion_matrix"])

    print_separator()
    print("Running prediction...")
    print_separator()

    sample_text = [
        "this movie was absolutely amazing"
    ]

    cleaned_sample = [
        clean_text(text)
        for text in sample_text
    ]

    prediction = predict_sentiment(
        cleaned_sample
    )

    print("Prediction:")
    print(prediction[0])

    print_separator()
    print("Pipeline completed")
    print_separator()


if __name__ == "__main__":
    main()
