"""One prediction path for the CLI, Streamlit and FastAPI."""
import joblib
import numpy as np
import pandas as pd

from src.data import (CATEGORICAL, MODEL, NUMERIC, SEGMENT_COLS, Customer,
                      clean_inputs, engineer)


def load_bundle(path=MODEL):
    if not path.is_file():
        raise FileNotFoundError("Run python train.py from the project folder first.")
    # Load only artifacts you trained locally. Never accept a model upload.
    return joblib.load(path)


def next_action(row, flagged):
    """Ideas to review with the customer. These are rules, not causal estimates."""
    if not flagged:
        return "Use routine service follow-up."
    if row["tenure"] < 6:
        return "Check onboarding and first-bill questions."
    if row["TechSupport"] == "No":
        return "Ask about unresolved service issues and offer support."
    if row["Contract"] == "Month-to-month":
        return "Discuss plan flexibility and contract preferences."
    return "Review service satisfaction and recent billing concerns."


def score_table(bundle, frame):
    inputs = clean_inputs(frame)
    x = engineer(inputs)
    scores = bundle["model"].predict_proba(x)[:, 1]
    flags = scores >= bundle["threshold"]
    groups = bundle["segments"].predict(x[SEGMENT_COLS])
    results = pd.DataFrame({
        "churn_score": scores, "review": flags,
        "segment": [bundle["names"][int(i)] for i in groups],
        "suggested_action": [next_action(row, flag)
                             for row, flag in zip(inputs.to_dict("records"), flags)],
    }, index=frame.index)
    if "customerID" in frame:
        results.insert(0, "customerID", frame.customerID)
    else:
        results.insert(0, "csv_line", np.arange(2, len(frame) + 2))
    return results


def explain(bundle, x):
    """Group one-hot SHAP values back into original columns for one customer."""
    import shap
    pipeline = bundle["model"]
    transform = pipeline.named_steps["transform"]
    classifier = pipeline.named_steps["classifier"]
    matrix = transform.transform(x)
    if bundle["name"] == "Logistic regression":
        explainer = shap.LinearExplainer(classifier, bundle["background"])
    else:
        explainer = shap.TreeExplainer(classifier)
    explanation = explainer(matrix)
    values = explanation.values[0]
    base = np.ravel(explanation.base_values)
    if values.ndim == 2:  # Random forests return a contribution for each class.
        values = values[:, 1]
        baseline = float(base[1])
        unit = "probability"
    else:
        baseline = float(base[0])
        unit = "log-odds"

    encoder = transform.named_transformers_["categories"]
    columns = list(NUMERIC)
    for field, levels in zip(CATEGORICAL, encoder.categories_):
        columns.extend([field] * len(levels))
    grouped = pd.Series(values, index=columns).groupby(level=0).sum()
    ordered = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
    return {"unit": unit, "baseline": baseline,
            "contributions": {k: float(v) for k, v in ordered.items()}}


def score_one(bundle, customer: Customer):
    frame = pd.DataFrame([customer.model_dump()])
    result = score_table(bundle, frame).to_dict("records")[0]
    result.pop("csv_line")
    return {**result, "model": bundle["name"], "threshold": bundle["threshold"],
            "explanation": explain(bundle, engineer(frame))}


def csv_for_export(result):
    # Keep optional external customer IDs as plain text in spreadsheet applications.
    output = result.copy()
    if "customerID" in output:
        ids = output.customerID.astype("string").fillna("")
        special = ids.str.lstrip().str.startswith(("=", "+", "-", "@"))
        output["customerID"] = ids.mask(special, "'" + ids)
    return output.to_csv(index=False)
