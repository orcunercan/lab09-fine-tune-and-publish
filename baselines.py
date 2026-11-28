"""Two baselines: the most common training label, and TF-IDF with a logistic model."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def fit_most_common(texts, labels) -> DummyClassifier:
    """Always predicts the label that is most common in the training rows."""
    return DummyClassifier(strategy="most_frequent").fit(list(texts), list(labels))


def fit_tfidf(texts, labels, seed: int = 0) -> Pipeline:
    """Word and word-pair counts, weighted by TF-IDF, then logistic regression."""
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("logreg", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    return model.fit(list(texts), list(labels))
