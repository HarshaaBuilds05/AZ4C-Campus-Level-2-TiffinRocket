
"""Inspect incorrect predictions on held-out labelled reviews."""

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from reviews.classifier import (
    THEMES,
    SENTIMENTS,
    build_pipeline,
    load_reviews,
)
from reviews.preprocessing import clean_text


def analyse_errors(target, feature_mode, c):
    rows = [
        row for row in load_reviews()
        if row["text"].strip()
        and row["theme"] in THEMES
        and row["sentiment"] in SENTIMENTS
    ]

    texts = [clean_text(row["text"]) for row in rows]
    labels = [row[target] for row in rows]

    (
    train_texts,
    test_texts,
    y_train,
    y_test,
    train_rows,
    test_rows,
) = train_test_split(
    texts,
    labels,
    rows,
    test_size=0.25,
    random_state=42,
    stratify=labels,
)

    model = build_pipeline(
        alpha=1.0 / c,
        feature_mode=feature_mode,
    )

    model.fit(train_texts, y_train)
    predictions = model.predict(test_texts)

    print("\n" + "=" * 65)
    print(f"ERROR ANALYSIS: {target.upper()}")
    print("=" * 65)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    class_names = (
        list(THEMES) if target == "theme"
        else list(SENTIMENTS)
    )

    print("Confusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=class_names,
    ))
    print("Class order:", class_names)

    errors = []

    for row, actual, predicted in zip(
        test_rows,
        y_test,
        predictions,
    ):
        if actual != predicted:
            errors.append({
                "review_id": row["review_id"],
                "text": row["text"],
                "actual": actual,
                "predicted": predicted,
            })

    print(f"\nTotal incorrect predictions: {len(errors)}")

    for error in errors[:25]:
        print("\nReview ID:", error["review_id"])
        print("Text:", error["text"])
        print("Actual:", error["actual"])
        print("Predicted:", error["predicted"])

    if len(errors) > 25:
        print(f"\nShowing first 25 of {len(errors)} errors.")


if __name__ == "__main__":
    analyse_errors(
        target="theme",
        feature_mode="combined",
        c=1.0,
    )

    analyse_errors(
        target="sentiment",
        feature_mode="char",
        c=2.0,
    )
