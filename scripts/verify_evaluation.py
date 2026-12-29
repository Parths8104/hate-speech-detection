"""Verify the reference split, logistic comparator and local prediction API."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from hsd.api import app
from hsd.config import load_config
from hsd.data import build_dataset
from hsd.preprocess import clean_text

cfg = load_config("config/evaluation.yaml")
d = build_dataset(cfg)
folder = Path(cfg.train.artifact_dir)
pipe = joblib.load(folder / "model.joblib")["pipeline"]
ensemble = pipe.predict(d.X_test)
linear = Pipeline(
    [
        ("clean", clone(pipe.named_steps["clean"])),
        ("features", clone(pipe.named_steps["features"])),
        ("clf", clone(pipe.named_steps["clf"].estimators[0][1])),
    ]
)
linear.fit(d.X_train, d.y_train)
lr = linear.predict(d.X_test)
cm = confusion_matrix(d.y_test, ensemble, labels=d.labels)
raw = pd.read_csv(cfg.data.path)
raw["key"] = raw.text.map(clean_text)
raw = raw[raw.key != ""]
ambiguous = raw.groupby("key")["label"].transform("nunique") > 1
assert set(map(clean_text, d.X_train)).isdisjoint(map(clean_text, d.X_test))
if len(raw) != 24782 or len(d.X_test) != 4887:
    raise ValueError("This verification script expects the reference Davidson split")
report = {
    "source": "https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/data/labeled_data.csv",
    "reference_blob": "4f51a1ce6526ff5059da4f85cf4ea413db2c6a8b",
    "raw_rows": 24783,
    "empty_cleaned": 24783 - len(raw),
    "ambiguous_rows": int(ambiguous.sum()),
    "duplicates": int(raw[~ambiguous].duplicated("key").sum()),
    "label_order": d.labels,
    "ensemble_confusion_matrix": cm.tolist(),
    "logistic_regression": classification_report(d.y_test, lr, output_dict=True),
    "linear_confusion_matrix": confusion_matrix(d.y_test, lr, labels=d.labels).tolist(),
    "versions": {
        x: version(x)
        for x in ["scikit-learn", "numpy", "scipy", "joblib", "pandas", "pydantic", "matplotlib"]
    },
}
print("Macro F1, logistic regression", report["logistic_regression"]["macro avg"]["f1-score"])
(folder / "reports" / "comparison.json").write_text(json.dumps(report, indent=2))
os.environ["MODEL_PATH"] = str(folder / "model.joblib")
with TestClient(app) as client:
    assert client.get("/ready").status_code == 200
    for i in range(10):
        res = client.post("/predict", json={"text": d.X_test[i]})
        assert res.status_code == 200 and res.json()["label"] == ensemble[i]
print("API agrees on 10 held-out rows")
