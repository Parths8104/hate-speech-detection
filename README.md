# Hate Speech Detection

A three-class text classifier for comparing how different models handle the distinction between targeted hate, offensive language and neither. It includes training, a reproducible split, a prediction command, a local API and a held-out evaluation.

## What the evaluation showed

The table reports a single stratified split of the [Davidson dataset](https://github.com/t-davidson/hate-speech-and-offensive-language). The test set contained 4,887 examples, including 281 labeled hate.

| Model | Macro F1 | Hate precision | Hate recall |
| --- | ---: | ---: | ---: |
| Training majority | 0.2910 | 0 | 0 |
| Balanced logistic regression | 0.7422 | 0.3605 | 0.5658 |
| Weighted ensemble | 0.7361 | 0.4641 | 0.3452 |

The ensemble correctly identified 97 of 281 hate examples. Logistic regression identified 159 but flagged more non-hate examples. The difference in macro F1 is small. Repeated splits and a review-cost target would be needed to justify a deployment choice.

[Run settings](results/davidson/run.json) · [Metrics](results/davidson/metrics.json) · [Confusion counts](results/davidson/reports/comparison.json) · [Model card](docs/MODEL_CARD.md)

## Start locally

Use Python 3.12 in the repository root. On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-eval.txt -e ".[dev]"
python -m pytest -q
python -m hsd.train --config config/sample.yaml
python -m hsd.predict "The team shipped an update"
uvicorn hsd.api:app --host 127.0.0.1 --port 8000
```

The 37 synthetic examples in `data/sample.csv` only exercise the software. The sample command writes `models/model.joblib`. Use a second terminal to check readiness and predictions.

```bash
curl http://127.0.0.1:8000/ready
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"Good morning everyone"}'
```

`/health` checks the process. `/ready` checks model loading. Only load a trusted, locally trained joblib artifact. Restart after replacing a model because the service caches the predictor.

## Reproduce the measured run

Obtain [labeled_data.csv](https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/data/labeled_data.csv) from the publisher. It contains offensive language. Keep the raw file outside version control. Use the environment above.

```bash
python scripts/prepare_davidson.py --in /path/to/labeled_data.csv
python -m hsd.train --config config/evaluation.yaml
python scripts/verify_evaluation.py
python -m hsd.predict --model models/evaluation/model.joblib "The team shipped an update"
```

Use `MODEL_PATH=models/evaluation/model.joblib` in the server environment to serve the measured configuration. The separate `config/config.yaml` uses a larger forest and five folds. Its results will differ.

The preprocessing pipeline normalizes text, combines word and character TF-IDF, and fits logistic regression, a calibrated linear SVM and a random forest. Soft voting uses weights 2, 2 and 1. Only the SVM has an explicit calibration stage. The API’s highest vote is a model score. Human review is essential for moderation decisions.
