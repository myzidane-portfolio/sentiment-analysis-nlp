import matplotlib.pyplot as plt


def plot_label_distribution(df):

    df["label"].value_counts().plot(
        kind="bar"
    )

    plt.xlabel("Sentiment")

    plt.ylabel("Count")

    plt.title(
        "Sentiment Distribution"
    )

    plt.show()
