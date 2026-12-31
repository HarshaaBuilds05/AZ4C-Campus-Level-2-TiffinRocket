# Research: TiffinRocket Review Classification

## 1. Problem Understanding

The objective of this project is to analyse customer reviews for TiffinRocket and identify:

- **Theme:** The main complaint or topic in a review.
- **Sentiment:** Whether the customer's opinion is positive, negative, or neutral.
- **Weekly report:** The three most frequent negative complaint themes during a selected seven-day period.

The supported themes are:

`late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, and `other`.

The sentiment labels are `positive`, `negative`, and `neutral`.

The dataset contains 1,432 reviews, of which 600 are labelled and available for supervised training and evaluation. The remaining 832 reviews are unlabelled.

## 2. Approaches Considered

I considered three approaches:

1. **Rule-based classification:** Keywords and predefined conditions.
2. **Machine learning:** TF-IDF features with Logistic Regression.
3. **External AI or language-model APIs:** Using a hosted language model for predictions.

I selected machine learning because it can learn patterns from labelled reviews and generalise to text that is not explicitly covered by predefined rules.

An external AI API was not selected because a local model avoids API costs, does not require network access during prediction, and makes the solution easier to reproduce.

## 3. Text Preprocessing

I implemented text preprocessing in `reviews/preprocessing.py`.

The preprocessing steps include:

- Unicode normalisation using NFKC.
- Case normalisation using `casefold()`.
- Replacing URLs with a common placeholder.
- Reducing repeated punctuation.
- Normalising whitespace.

I deliberately preserved negation words, emojis, and Hinglish expressions because they can carry important information about customer sentiment and complaints.

I avoided aggressive stop-word removal and stemming because short customer reviews often depend on individual words and their original context.

## 4. Model Selection

I used TF-IDF (Term Frequency–Inverse Document Frequency) to convert review text into numerical features.

I experimented with three feature configurations:

- **Word features:** Word unigrams and bigrams.
- **Character features:** Character n-grams from 2 to 5 characters.
- **Combined features:** A combination of word and character features.

I used Logistic Regression with balanced class weights to address differences in the number of examples across labels.

Separate models were trained for theme and sentiment classification because the two tasks have different prediction objectives.

### Selected configurations

| Task | Selected features | Logistic Regression C |
|---|---|---:|
| Theme classification | Combined word + character | 1.0 |
| Sentiment classification | Character | 2.0 |

The final configurations were selected using five-fold stratified cross-validation on the training portion of the dataset.

Character features can help capture spelling variations and informal language, while word features help identify meaningful words and phrases. Combining both was most effective for theme classification in these experiments.

## 5. Evaluation Methodology

The 600 labelled reviews were divided into:

- Training set: 450 reviews (75%).
- Holdout test set: 150 reviews (25%).

Stratified splitting was used to preserve label distributions.

I used five-fold stratified cross-validation on the training set to compare feature configurations. The holdout test set was kept separate for final evaluation.

The evaluation metrics were:

- **Accuracy:** Overall proportion of correct predictions.
- **Macro F1-score:** Average F1-score across classes, giving each class equal importance.

I compared the selected machine-learning models against a rule-based baseline.

## 6. Experimental Results

### Theme classification

| Approach | Accuracy | Macro F1 |
|---|---:|---:|
| Rule-based baseline | 52.67% | 44.95% |
| ML with combined features | 85.33% | 83.22% |

Cross-validation results for theme feature selection:

| Features | Accuracy (mean ± std) | Macro F1 (mean ± std) |
|---|---:|---:|
| Word | 85.11% ± 2.78% | 83.10% ± 4.02% |
| Character | 84.44% ± 2.72% | 82.40% ± 3.83% |
| Combined | 85.78% ± 2.57% | 83.86% ± 3.36% |

### Sentiment classification

| Approach | Accuracy | Macro F1 |
|---|---:|---:|
| Rule-based baseline | 41.33% | 39.37% |
| ML with character features | 87.33% | 81.98% |

Cross-validation results for sentiment feature selection:

| Features | Accuracy (mean ± std) | Macro F1 (mean ± std) |
|---|---:|---:|
| Word | 84.89% ± 2.59% | 80.47% ± 1.95% |
| Character | 86.22% ± 3.76% | 81.86% ± 3.28% |
| Combined | 85.56% ± 3.30% | 81.13% ± 2.82% |

The selected machine-learning models performed better than the rule-based baselines on the holdout evaluation.

### Runtime, training time and cost

The following are the measured prediction and training times from the local evaluation run.

| Approach | Theme prediction time per 1,000 | Sentiment prediction time per 1,000 | Training time |
|---|---:|---:|---:|
| Rule-based | 0.0227 sec | 0.0117 sec | Not applicable |
| TF-IDF + Logistic Regression | 0.1653 sec | 0.1081 sec | 0.4227 sec (theme), 0.2346 sec (sentiment) |

Prediction times are measured separately for theme and sentiment classification. Actual times may vary depending on hardware and execution conditions.

**API cost:** ₹0. No paid external API was used.

### Unlabelled reviews

The 832 unlabelled reviews were not used as labelled training examples or for supervised evaluation. Both models were trained using only the 600 labelled reviews.

When weekly reports process reviews without the required labels, the classifier predicts their theme and sentiment locally. This allows unlabelled reviews to contribute to weekly complaint summaries without treating their predictions as ground-truth labels.

The labelled set contains 583 unique texts out of 600. Repeated texts may appear in both the training and holdout sets because the split is performed at the review level rather than by unique text. This can introduce data leakage and make evaluation scores somewhat optimistic.

## 7. Weekly Report Implementation

The `weekly_report()` function:

1. Accepts a list of reviews and a week-start date.
2. Includes reviews from the start date through the following six days.
3. Uses existing theme and sentiment labels when both are available.
4. Classifies reviews when either label is missing.
5. Counts only negative reviews.
6. Excludes the `other` theme.
7. Sorts themes by descending complaint count, with alphabetical ordering for ties.
8. Returns up to three themes, including an example review for each.

When multiple example reviews have the same theme, the earliest review is selected. Original input order is used to break ties between reviews on the same date.

## 8. Limitations

The dataset contains only 600 labelled reviews, so some themes and language patterns have limited training examples.

Some limitations include:

- Sarcasm and mixed positive-negative opinions can be difficult to classify.
- Neutral sentiment is more challenging than positive or negative sentiment.
- Short or ambiguous reviews may not provide enough context.
- Informal spelling and language variations can affect predictions.
- Multiple complaints in a single review are difficult to represent using one primary theme.
- Duplicate review texts across training and testing may make evaluation results somewhat optimistic.
- The model may not generalise equally well to customer reviews from different sources or distributions.

The model predicts one primary theme and one sentiment per review, even when a review mentions multiple issues.

Performance on future reviews may differ from the reported evaluation results.

## 9. Tools and Libraries

- Python
- scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- FeatureUnion
- pytest

No paid external AI API was used. Classification is performed locally using trained machine-learning models.

## 10. AI Assistance

AI tools were used as development assistance for understanding the problem requirements, discussing model-selection options, debugging implementation issues, and improving documentation.

The implementation and evaluation were run locally. The reported metrics are from the project's local evaluation output.

## 11. Conclusion

The experiments show that TF-IDF with Logistic Regression provides a practical solution for classifying TiffinRocket customer reviews.

Combined word and character features performed best for theme classification, while character features performed best for sentiment classification in the cross-validation experiments.

The final solution provides local predictions without paid API dependencies and includes a weekly report for identifying frequent negative complaint themes.
