
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
from pathlib import Path
from datetime import date, timedelta
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

from .preprocessing import clean_text


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every row of reviews.csv as a dictionary of strings."""

    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_pipeline(
    alpha: float = 1.0,
    feature_mode: str = "combined",
) -> Pipeline:
    """Create a TF-IDF classification pipeline with configurable regularisation."""

    word_features = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        strip_accents="unicode",
    )

    character_features = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )

    if feature_mode == "word":
        features = word_features

    elif feature_mode == "char":
        features = character_features

    elif feature_mode == "combined":
        features = FeatureUnion([
            ("word_features", word_features),
            ("character_features", character_features),
        ])

    else:
        raise ValueError(
            "feature_mode must be 'word', 'char', or 'combined'"
        )

    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                C=1.0 / alpha,
                class_weight="balanced",
                max_iter=2000,
                random_state=42,
            ),
        ),
    ])


@lru_cache(maxsize=1)
def get_models():
    """Train and cache the theme and sentiment models."""

    rows = load_reviews()

    labelled_rows = [
        row for row in rows
        if row["text"].strip()
        and row["theme"] in THEMES
        and row["sentiment"] in SENTIMENTS
    ]

    if not labelled_rows:
        raise RuntimeError("No labelled reviews found.")

    texts = [
        clean_text(row["text"])
        for row in labelled_rows
    ]

    themes = [
        row["theme"]
        for row in labelled_rows
    ]

    sentiments = [
        row["sentiment"]
        for row in labelled_rows
    ]

    # Selected using five-fold cross-validation on training data.
    theme_model = build_pipeline(
        alpha=1.0,
        feature_mode="combined",
    )

    sentiment_model = build_pipeline(
        alpha=0.5,
        feature_mode="char",
    )

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    return theme_model, sentiment_model


def classify(texts: list[str]) -> list[dict]:
    """Predict one theme and sentiment pair for each input review."""

    if not texts:
        return []

    cleaned_texts = [
        clean_text(text)
        for text in texts
    ]

    theme_model, sentiment_model = get_models()

    predicted_themes = theme_model.predict(cleaned_texts)
    predicted_sentiments = sentiment_model.predict(cleaned_texts)

    return [
        {
            "theme": str(theme),
            "sentiment": str(sentiment),
        }
        for theme, sentiment in zip(
            predicted_themes,
            predicted_sentiments,
        )
    ]


def weekly_report(
    reviews: list[dict],
    week_start: str,
) -> list[dict]:
    """Return the top three negative complaint themes for a seven-day week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    weekly_rows = []

    for index, review in enumerate(reviews):
        try:
            review_date = date.fromisoformat(review["date"])
        except (KeyError, TypeError, ValueError):
            continue

        if start <= review_date <= end:
            weekly_rows.append((index, review_date, review))

    # Classify reviews without both existing labels.
    unlabelled = [
        item for item in weekly_rows
        if not (
            item[2].get("theme")
            and item[2].get("sentiment")
        )
    ]

    predictions = classify([
        item[2].get("text", "")
        for item in unlabelled
    ])

    prediction_by_index = {
        item[0]: prediction
        for item, prediction in zip(unlabelled, predictions)
    }

    counts = {}
    examples = {}

    for index, review_date, review in weekly_rows:

        if index in prediction_by_index:
            theme = prediction_by_index[index]["theme"]
            sentiment = prediction_by_index[index]["sentiment"]
        else:
            theme = review["theme"]
            sentiment = review["sentiment"]

        if sentiment != "negative":
            continue

        if theme == "other" or theme not in THEMES:
            continue

        counts[theme] = counts.get(theme, 0) + 1

        text = review.get("text", "")
        candidate = (review_date, index, text)

        # Earliest date first; original list position breaks date ties.
        if (
            theme not in examples
            or candidate[:2] < examples[theme][:2]
        ):
            examples[theme] = candidate

    sorted_themes = sorted(
        counts,
        key=lambda theme: (-counts[theme], theme),
    )

    return [
        {
            "theme": theme,
            "count": counts[theme],
            "example": examples[theme][2],
        }
        for theme in sorted_themes[:3]
    ]
