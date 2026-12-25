"""Train once and write the reusable pipeline and evaluation reports."""
import json

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.data import MODEL, REPORTS, SEED, engineer, load_data
from src.model import evaluate, fit_segments, select_model
from src.scoring import score_table, csv_for_export


def train(data, model_path=MODEL, reports=REPORTS):
    reports.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    development, test = train_test_split(data, test_size=0.20, random_state=SEED,
                                         stratify=data.Churn)
    fit, validation = train_test_split(development, test_size=0.25, random_state=SEED,
                                       stratify=development.Churn)
    x_train, x_val = engineer(fit), engineer(validation)
    # Limit native thread pools to keep training manageable on laptops.
    with threadpool_limits(limits=2):
        bundle, ranks = select_model(x_train, fit.Churn, x_val, validation.Churn)
        bundle["segments"], bundle["names"] = fit_segments(x_train)
    background = x_train.sample(n=min(100, len(x_train)), random_state=SEED)
    bundle["background"] = bundle["model"].named_steps["transform"].transform(background)

    # Freeze model and threshold before using the held-out 20%.
    scored = score_table(bundle, test)
    metrics = evaluate(test.Churn, scored.churn_score.to_numpy(), bundle["threshold"])
    report = {
        "winner": bundle["name"], "threshold": bundle["threshold"],
        "rows": {"train": len(fit), "validation": len(validation), "test": len(test)},
        "validation": ranks, "test": metrics,
    }
    scored["actual_churn"] = test.Churn
    scored["tenure"] = test.tenure
    scored["monthly_charges"] = test.MonthlyCharges
    scored["addons"] = engineer(test).AddonCount
    scored["contract"] = test.Contract
    (reports / "test_predictions.csv").write_text(csv_for_export(scored), encoding="utf-8")
    profile = scored.groupby("segment").agg(
        customers=("actual_churn", "size"), churn_rate=("actual_churn", "mean"),
        mean_tenure=("tenure", "mean"), mean_monthly_charge=("monthly_charges", "mean"),
        mean_addons=("addons", "mean"))
    profile.round(4).to_csv(reports / "segments.csv")
    pd.DataFrame(ranks).to_csv(reports / "validation.csv", index=False)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(bundle, model_path, compress=3)
    return report


if __name__ == "__main__":
    result = train(load_data())
    print(json.dumps(result, indent=2))
    print("Model saved in", MODEL)
    print("Reports saved in", REPORTS)
