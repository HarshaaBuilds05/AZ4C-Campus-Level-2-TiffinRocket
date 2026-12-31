
"""Compare rule-based and ML classifiers using holdout and cross-validation."""

from time import perf_counter

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

from reviews.classifier import (
    THEMES,
    SENTIMENTS,
    build_pipeline,
    load_reviews,
)
from reviews.preprocessing import clean_text


def rule_theme(text):
    """Simple keyword-based theme baseline."""
    text = clean_text(text)

    rules = {
        "late_delivery": [
            "late", "delay", "delayed", "minutes", "hour",
            "waited", "delivery took", "not arrived",
        ],
        "cold_food": [
            "cold", "cold food", "thanda", "thandi", "ice cold",
        ],
        "wrong_item": [
            "wrong item", "wrong order", "missing item",
            "different item", "not my order",
        ],
        "rude_staff": [
            "rude", "shouted", "abusive", "staff attitude",
            "driver shouted", "behaviour",
        ],
        "price": [
            "expensive", "overpriced", "price", "costly",
            "too much", "charged extra",
        ],
        "app_issue": [
            "app", "crashed", "payment failed", "login",
            "not working", "technical issue",
        ],
    }

    for theme, keywords in rules.items():
        if any(keyword in text for keyword in keywords):
            return theme

    return "other"


def rule_sentiment(text):
    """Simple positive/negative keyword baseline."""
    text = clean_text(text)

    positive_words = [
        "good", "great", "excellent", "loved", "amazing",
        "delicious", "perfect", "happy", "fresh", "tasty",
    ]

    negative_words = [
        "bad", "terrible", "worst", "cold", "rude",
        "late", "angry", "poor", "damaged", "disappointed",
        "wrong", "missing", "overpriced", "failed",
    ]

    positive_count = sum(word in text for word in positive_words)
    negative_count = sum(word in text for word in negative_words)

    if positive_count > negative_count:
        return "positive"
    if negative_count > positive_count:
        return "negative"

    return "neutral"


def get_rule_predictions(target, texts):
    """Get rule-based predictions for the selected task."""
    if target == "theme":
        return [rule_theme(text) for text in texts]

    return [rule_sentiment(text) for text in texts]



def evaluate():
    """Compare feature configurations, then evaluate the selected model once."""

    rows = [
        row for row in load_reviews()
        if row["text"].strip()
        and row["theme"] in THEMES
        and row["sentiment"] in SENTIMENTS
    ]

    print(f"Total labelled reviews: {len(rows)}")

    feature_modes = ("word", "char", "combined")

    for target in ("theme", "sentiment"):
        print(f"\n{'=' * 55}")
        print(f"{target.upper()} EVALUATION")
        print(f"{'=' * 55}")

        labels = [row[target] for row in rows]
        texts = [clean_text(row["text"]) for row in rows]

        # Keep the test set separate from model selection.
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

        print(f"Training reviews: {len(train_texts)}")
        print(f"Testing reviews:  {len(test_texts)}")

        # Cross-validation uses only the training portion.
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )

        cv_results_by_mode = {}

        print("\nFIVE-FOLD CROSS-VALIDATION ON TRAINING DATA")

        for feature_mode in feature_modes:
            model = build_pipeline(
                alpha=1.0 if target == "theme" else 0.5,
                feature_mode=feature_mode,
            )

            start = perf_counter()

            scores = cross_validate(
                model,
                train_texts,
                y_train,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "macro_f1": "f1_macro",
                },
                n_jobs=1,
            )

            elapsed = perf_counter() - start

            mean_accuracy = scores["test_accuracy"].mean()
            std_accuracy = scores["test_accuracy"].std()
            mean_f1 = scores["test_macro_f1"].mean()
            std_f1 = scores["test_macro_f1"].std()

            cv_results_by_mode[feature_mode] = {
                "accuracy": mean_accuracy,
                "macro_f1": mean_f1,
            }

            print(f"\n{feature_mode.upper()} FEATURES")
            print(
                f"Accuracy: {mean_accuracy:.4f} "
                f"+/- {std_accuracy:.4f}"
            )
            print(
                f"Macro F1: {mean_f1:.4f} "
                f"+/- {std_f1:.4f}"
            )
            print(f"CV time: {elapsed:.4f} seconds")

        # Select using cross-validation macro F1, not holdout results.
        best_mode = max(
            feature_modes,
            key=lambda mode: cv_results_by_mode[mode]["macro_f1"],
        )

        print(f"\nSelected feature configuration: {best_mode.upper()}")

        # Fit the selected configuration on all training reviews.
        final_model = build_pipeline(
            alpha=1.0 if target == "theme" else 0.5,
            feature_mode=best_mode,
        )

        start = perf_counter()
        final_model.fit(train_texts, y_train)
        training_time = perf_counter() - start

        # Evaluate on the untouched holdout set.
        start = perf_counter()
        ml_predictions = final_model.predict(test_texts)
        ml_time = perf_counter() - start

        raw_test_texts = [row["text"] for row in test_rows]

        start = perf_counter()
        rule_predictions = get_rule_predictions(
            target,
            raw_test_texts,
        )
        rule_time = perf_counter() - start

        print("\nFINAL HOLDOUT RESULTS")

        for name, predictions, elapsed in (
            ("RULE-BASED", rule_predictions, rule_time),
            (f"ML ({best_mode.upper()})", ml_predictions, ml_time),
        ):
            accuracy = accuracy_score(y_test, predictions)
            macro_f1 = f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )

            time_per_1000 = elapsed / len(y_test) * 1000

            print(f"\n{name}")
            print(f"Accuracy:      {accuracy:.4f}")
            print(f"Macro F1:      {macro_f1:.4f}")
            print(f"Time per 1000: {time_per_1000:.4f} seconds")

        print(f"\nML training time: {training_time:.4f} seconds")

    print("\nAPI cost: Rs. 0 (local models; no paid API used)")


if __name__ == "__main__":
    evaluate()
