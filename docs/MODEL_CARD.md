# Model card

## Intended use

Offline study of English short-text classification. The original labels reflect the annotation process of Davidson et al. (2017). Context, quotation, identity terms and dialect can affect errors. No subgroup or temporal robustness study was performed. Avoid automated sanctions.

## Data and protocol

The raw file held 24,783 examples. Cleaning removed one empty text, 69 records belonging to conflicting normalized-label groups and 279 repeated normalized texts. The remaining 24,434 examples split into 19,547 training and 4,887 held-out examples using seed 42. No normalized string appears on both sides. Similar posts, authors and time periods can still overlap. Removing disagreement may bias the evaluation toward clearer cases.

The evaluation configuration uses word unigrams and bigrams, character-within-word n-grams of lengths 2–5, a 40-tree forest with maximum depth 40, three outer stratified folds and three calibration folds inside the SVM. Each outer training fold fits its own vocabulary. The SVM calibrator sees shared features within that outer fold. For stricter calibration studies, fit the vectorizer separately inside each calibration split and evaluate reliability on an independent calibration set.

## Held-out error analysis

| Actual label | Predicted hate | Predicted neither | Predicted offensive |
| --- | ---: | ---: | ---: |
| Hate | 97 | 35 | 149 |
| Neither | 5 | 754 | 61 |
| Offensive | 107 | 123 | 3,556 |

The ensemble achieved macro F1 0.7361, weighted F1 0.8984 and accuracy 0.9018. Its hate-class F1 was 0.3959. The historical `pr_auc_*` keys use scikit-learn average precision, with 0.3730 for hate. The mean of the three outer macro F1 scores was 0.7403 with standard deviation 0.0039. That spread is descriptive, not a confidence interval.

## Next validation

Compare class-specific thresholds using a validation split. Record false positives per 1,000 reviews, recall, calibration and review volume. Freeze the choice before evaluation on a new test set. Inspect failure categories with appropriate reviewer safeguards. The checked-in aggregate reports contain no tweet text.
