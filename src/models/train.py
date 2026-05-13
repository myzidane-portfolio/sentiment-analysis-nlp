import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.feature_engineering import (
    create_tfidf_features
)


def train_model(
    X_train,
    y_train
):

    pipeline = Pipeline([
        (
            "tfidf",
            create_tfidf_features()
        ),
        (
            "model",
            LogisticRegression()
        )
    ])

    pipeline.fit(
        X_train,
        y_train
    )

    joblib.dump(
        pipeline,
        "models/sentiment_model.pkl"
    )

    return pipeline
