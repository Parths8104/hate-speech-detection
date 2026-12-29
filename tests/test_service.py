import joblib
import pytest
from fastapi.testclient import TestClient

from hsd.api import app, get_predictor
from hsd.config import load_config
from hsd.data import build_dataset, load_dataframe
from hsd.models import build_pipeline


@pytest.fixture()
def client(monkeypatch, tmp_path):
    get_predictor.cache_clear()
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    with TestClient(app) as c:
        yield c
    get_predictor.cache_clear()


def test_not_ready(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json={"text": "hello"}).status_code == 503


def test_reload_and_serve(client, tmp_path):
    cfg = load_config("config/sample.yaml")
    cfg.model.random_forest.n_jobs = 1
    ds = build_dataset(cfg)
    pipeline = build_pipeline(cfg).fit(ds.X_train, ds.y_train)
    joblib.dump({"pipeline": pipeline, "labels": ds.labels}, tmp_path / "model.joblib")
    assert client.get("/ready").json()["labels"] == ds.labels
    output = client.post("/predict", json={"text": ds.X_test[0]}).json()
    assert output["label"] == pipeline.predict([ds.X_test[0]])[0]
    assert sum(output["scores"].values()) == pytest.approx(1, abs=0.0002)
    for text in [" ", "@someone", "x" * 5001]:
        assert client.post("/predict", json={"text": text}).status_code == 422


def test_normalized_duplicates(tmp_path):
    path = tmp_path / "tiny.csv"
    path.write_text("text,label\nHello,one\nhello @me,one\nConflicting,one\nconflicting,two\n")
    cfg = load_config("config/sample.yaml")
    cfg.data.path = str(path)
    assert list(load_dataframe(cfg)["text"]) == ["Hello"]
