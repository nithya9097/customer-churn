"""The same input rules apply to training, batch scoring, the API and the app."""
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Telco-Customer-Churn.csv"
REPORTS = ROOT / "reports"
MODEL = ROOT / "artifacts" / "churn.joblib"
SEED = 42

YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
PAYMENTS = ("Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)")
CONTRACTS = ("Month-to-month", "One year", "Two year")


class Customer(BaseModel):
    """One customer at the time of scoring. The true outcome is deliberately absent."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    tenure: int = Field(ge=0, le=72)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    PaperlessBilling: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon

    @model_validator(mode="after")
    def check_services(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines must match PhoneService.")
        for field in ADDONS:
            if (self.InternetService == "No") != (getattr(self, field) == "No internet service"):
                raise ValueError(f"{field} must match InternetService.")
        return self


INPUTS = list(Customer.model_fields)
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AddonCount", "NewCustomer"]
CATEGORICAL = [col for col in INPUTS if col not in NUMERIC]
SEGMENT_COLS = ["tenure", "MonthlyCharges", "AddonCount"]


def clean_inputs(frame):
    """Select only model inputs. Preserve row order and report bad rows by CSV line."""
    if frame.empty:
        raise ValueError("The table has no customer rows.")
    missing = sorted(set(INPUTS) - set(frame.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    data = frame[INPUTS].copy()
    # The IBM file uses spaces for unbilled new accounts. Do not hide other errors.
    blank = data.TotalCharges.fillna("").astype(str).str.strip().eq("")
    new = pd.to_numeric(data.tenure, errors="coerce").eq(0)
    data.loc[blank & new, "TotalCharges"] = 0
    rows = []
    for line, record in enumerate(data.to_dict("records"), start=2):
        try:
            rows.append(Customer.model_validate(record).model_dump())
        except ValidationError as exc:
            err = exc.errors()[0]
            field = ".".join(map(str, err["loc"])) or "services"
            raise ValueError(f"CSV line {line}, {field}: {err['msg']}") from exc
    return pd.DataFrame(rows, index=frame.index)


def load_data(path=DATA):
    raw = pd.read_csv(path)
    if not {"customerID", "Churn"}.issubset(raw.columns):
        raise ValueError("Training requires customerID and Churn columns.")
    ids = raw.customerID.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Each customerID must be present and unique.")
    labels = raw.Churn.str.strip().map({"Yes": 1, "No": 0})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Churn must contain both Yes and No, with no other labels.")
    data = clean_inputs(raw)
    data.insert(0, "customerID", ids)
    data["Churn"] = labels.astype(int)
    return data


def engineer(inputs):
    """These two features use only facts about the current row."""
    result = inputs[INPUTS].copy()
    result["AddonCount"] = result[ADDONS].eq("Yes").sum(axis=1)
    result["NewCustomer"] = (result.tenure < 6).astype(int)
    return result
