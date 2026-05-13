import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

STOPWORDS = set(stopwords.words("english"))

STEMMER = PorterStemmer()


def clean_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"@\w+|#\w+",
        "",
        text
    )

    text = re.sub(
        r"\d+",
        "",
        text
    )

    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    text = text.strip()

    tokens = text.split()

    tokens = [
        word
        for word in tokens
        if word not in STOPWORDS
    ]

    tokens = [
        STEMMER.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)
