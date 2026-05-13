from src.data.preprocess import clean_text


def test_clean_text():

    text = "I LOVE this movie!!!"

    cleaned = clean_text(text)

    assert isinstance(
        cleaned,
        str
    )
