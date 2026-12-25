"""Regression tests. Retrain in a temporary directory to avoid replacing your files."""
import json
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api
from src.data import INPUTS, ROOT, Customer, clean_inputs, engineer, load_data
from src.scoring import csv_for_export, load_bundle, score_one, score_table
from train import train


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    data = load_data()
    data["customerID"] = "=" + data["customerID"]
    report = train(data, folder / "test.joblib", folder / "reports")
    assert pd.read_csv(folder / "reports" / "test_predictions.csv")["customerID"].str.startswith("'=").all()
    return load_bundle(folder / "test.joblib"), report


@pytest.fixture
def example():
    return json.loads((ROOT / "examples" / "customer.json").read_text(encoding="utf-8"))


def test_source_counts_and_no_leakage():
    frame = load_data()
    assert len(frame) == 7043 and frame.customerID.is_unique
    assert frame.Churn.sum() == 1869
    assert (frame.TotalCharges == 0).sum() == 11
    assert set(engineer(frame).columns) == set(INPUTS) | {"AddonCount", "NewCustomer"}


def test_blank_charges(example):
    row = {**example, "tenure": 0, "TotalCharges": " "}
    assert clean_inputs(pd.DataFrame([row])).TotalCharges.iloc[0] == 0
    row["tenure"] = 8
    with pytest.raises(ValueError, match="CSV line 2, TotalCharges"):
        clean_inputs(pd.DataFrame([row]))


def test_schema(example):
    with pytest.raises(ValueError, match="Missing columns"):
        clean_inputs(pd.DataFrame({"wrong": [1]}))
    with pytest.raises(ValidationError):
        Customer(**{**example, "InternetService": "No"})
    with pytest.raises(ValidationError):
        Customer(**{**example, "MonthlyCharges": -1})


def test_selection_and_metrics(fitted):
    bundle, report = fitted
    assert report["rows"] == {"train": 4225, "validation": 1409, "test": 1409}
    assert report["winner"] == max(report["validation"],
                                   key=lambda r: r["average_precision"])["model"]
    assert 0 < bundle["threshold"] < 1
    m = report["test"]
    assert sum(m[k] for k in ["tp", "tn", "fp", "fn"]) == 1409
    assert 0 <= m["roc_auc"] <= 1


def test_batch_and_one_agree(fitted, example):
    bundle, _ = fitted
    table = pd.DataFrame([{**example, "Churn": "Yes"}, {**example, "Churn": "No"}])
    batch = score_table(bundle, table)
    single = score_one(bundle, Customer(**example))
    assert batch.churn_score.iloc[0] == pytest.approx(single["churn_score"])
    assert batch.churn_score.nunique() == 1
    assert single["segment"] in bundle["names"].values()
    assert single["review"] == (single["churn_score"] >= bundle["threshold"])


def test_shap_additivity(fitted, example):
    result = score_one(fitted[0], Customer(**example))
    info = result["explanation"]
    total = info["baseline"] + sum(info["contributions"].values())
    prob = 1 / (1 + math.exp(-total)) if info["unit"] == "log-odds" else total
    assert prob == pytest.approx(result["churn_score"], abs=1e-5)


def test_api(fitted, example, monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: fitted[0])
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ready"
    response = client.post("/predict", json=example)
    assert response.status_code == 200
    expected = score_table(fitted[0], pd.DataFrame([example])).churn_score.iloc[0]
    assert response.json()["churn_score"] == pytest.approx(expected)
    assert client.post("/predict", json={**example, "tenure": -1}).status_code == 422
    assert client.post("/predict", json={**example, "Churn": "Yes"}).status_code == 422


def test_export_ids():
    assert "'=1+1" in csv_for_export(pd.DataFrame({"customerID": ["=1+1"]}))
