"""Launch with python -m streamlit run app.py from the project folder."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import ADDONS, CONTRACTS, MODEL, PAYMENTS, REPORTS, ROOT, Customer
from src.scoring import csv_for_export, load_bundle, score_one, score_table

st.set_page_config(page_title="Churn review", page_icon="◉", layout="wide")
TEAL, CORAL = "#087B72", "#CC5037"


@st.cache_resource
def cached_model(modified_time):
    return load_bundle()


def overview(report):
    metrics = report["test"]
    n = report["rows"]["test"]
    st.header("Which customers need attention?")
    st.caption(f"Held-out evaluation  •  {n:,} accounts  •  {report['winner']}  •  "
               f"Review threshold {report['threshold']:.2%}")
    cols = st.columns(4)
    cols[0].metric("Observed churn", f"{metrics['base_rate']:.1%}")
    cols[1].metric("Recall", f"{metrics['recall']:.1%}")
    cols[2].metric("Precision", f"{metrics['precision']:.1%}")
    cols[3].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    data = pd.read_csv(REPORTS / "test_predictions.csv")
    ranked = data.sort_values("churn_score", ascending=False, kind="stable")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Churn by predicted risk")
        chart = ranked.assign(band=pd.qcut(range(n), 10, labels=False) + 1)
        chart = chart.groupby("band", as_index=False).actual_churn.mean()
        fig = px.bar(chart, x="band", y="actual_churn", text_auto=".0%",
                     color_discrete_sequence=[TEAL], labels={"band": "Risk group",
                                                             "actual_churn": "Churn"})
        fig.add_hline(y=metrics["base_rate"], line_dash="dot", line_color=CORAL)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        fig.update_xaxes(dtick=1, title="Highest risk (1) to lowest risk (10)")
        fig.update_layout(height=310, margin=dict(l=0, r=4, t=10, b=0))
        st.plotly_chart(fig)
        st.caption("Each bar covers about 10% of accounts. The dotted line is the test average.")
    with right:
        st.subheader("Plan an outreach list")
        k = st.slider("Number of calls", 1, n, int(metrics["top_count"]))
        selected = ranked.head(k)
        hits = int(selected.actual_churn.sum())
        lift = (hits / k) / metrics["base_rate"]
        st.metric("Churners in selected group", f"{hits} of {k}")
        st.write(f"Observed churn was **{hits/k:.1%}**, or **{lift:.2f}×** the test average.")
        st.caption("Historical simulation. These counts cannot tell us how many calls would prevent churn.")
        st.download_button("Download ranked sample", csv_for_export(selected),
                           "review_sample.csv", "text/csv")
    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Model comparison")
        st.caption("Validation set only. We selected the highest average precision.")
        scores = pd.DataFrame(report["validation"])
        scores.columns = ["Model", "Average precision", "ROC AUC"]
        st.dataframe(scores.round(4), hide_index=True)
    with right:
        st.subheader("Review decisions")
        st.caption("Test set at the fixed threshold. Rows show the observed outcome.")
        matrix = pd.DataFrame({"Observed": ["Churned", "Stayed"],
                               "Review": [metrics["tp"], metrics["fp"]],
                               "Routine": [metrics["fn"], metrics["tn"]]})
        st.dataframe(matrix, hide_index=True)
        st.caption(f"F1 {metrics['f1']:.3f}  •  Average precision {metrics['average_precision']:.3f}"
                   f"  •  Accuracy {metrics['accuracy']:.1%}")
    st.subheader("Four customer segments")
    st.caption("K-Means groups by tenure, monthly charges and number of add-ons. "
               "Churn is measured after grouping.")
    profiles = pd.read_csv(REPORTS / "segments.csv")
    profiles.churn_rate = profiles.churn_rate.map("{:.1%}".format)
    profiles.columns = ["Segment", "Accounts", "Churn", "Avg. months", "Avg. bill", "Avg. add-ons"]
    st.dataframe(profiles.round(2), hide_index=True)


def individual(bundle):
    st.header("Score a customer")
    st.caption("Start with the example account. Scores update as you change the inputs.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Account details")
        a, b = st.columns(2)
        values = {
            "tenure": a.number_input("Months with provider", 0, 72, 2),
            "Contract": b.selectbox("Contract", CONTRACTS),
            "MonthlyCharges": a.number_input("Monthly charges", min_value=0.0, value=70.70),
            "TotalCharges": b.number_input("Total charges", min_value=0.0, value=151.65),
            "PaymentMethod": a.selectbox("Payment method", PAYMENTS),
            "PaperlessBilling": b.selectbox("Paperless billing", ["Yes", "No"]),
            "PhoneService": a.selectbox("Phone service", ["Yes", "No"]),
            "InternetService": b.selectbox("Internet service", ["Fiber optic", "DSL", "No"]),
        }
        phone = values["PhoneService"] == "Yes"
        values["MultipleLines"] = a.selectbox("Multiple lines", ["No", "Yes"]) if phone else "No phone service"
        online = values["InternetService"] != "No"
        selected = st.multiselect("Internet add-ons", ADDONS) if online else []
        for addon in ADDONS:
            values[addon] = ("Yes" if addon in selected else "No") if online else "No internet service"
    with right:
        st.subheader("Review recommendation")
        result = score_one(bundle, Customer(**values))
        a, b = st.columns(2)
        a.metric("Churn score", f"{result['churn_score']:.1%}")
        b.metric("Segment", result["segment"])
        decision = "Review" if result["review"] else "Routine"
        st.info(f"**{decision}** · {result['suggested_action']}")
        explanation = result["explanation"]
        st.markdown("**Factors with the largest influence**")
        impacts = pd.Series(explanation["contributions"]).head(7).sort_values()
        fig = px.bar(x=impacts.values, y=impacts.index, orientation="h",
                     labels={"x": "SHAP contribution in " + explanation["unit"], "y": ""})
        fig.update_traces(marker_color=[CORAL if value > 0 else TEAL for value in impacts])
        fig.update_layout(height=265, margin=dict(t=5, b=5, l=0, r=5))
        st.plotly_chart(fig)
        st.caption("Positive values raise the model score. Negative values lower it. "
                   "Contributions explain this prediction and do not establish causes.")
        st.download_button("Save prediction", json.dumps(result, indent=2), "prediction.json")


def batch(bundle):
    st.header("Score a customer file")
    st.write("Upload a CSV or use the five example accounts below. Keep the sample column names.")
    example = ROOT / "examples" / "customers.csv"
    st.download_button("Download CSV template", example.read_bytes(), "customers.csv", "text/csv")
    uploaded = st.file_uploader("Customer CSV", type="csv")
    try:
        raw = pd.read_csv(uploaded if uploaded is not None else example,
                          dtype={"customerID": "string"}, keep_default_na=False)
        result = score_table(bundle, raw).sort_values("churn_score", ascending=False)
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        return
    st.caption(f"{len(result):,} customers  •  {int(result.review.sum()):,} flagged for review")
    st.dataframe(result, hide_index=True)
    st.download_button("Download scores", csv_for_export(result), "scored.csv", "text/csv")


st.sidebar.title("Churn review")
page = st.sidebar.radio("Workspace", ["Overview", "Score a customer", "Batch scoring"])
st.sidebar.divider()
st.sidebar.caption("IBM Telco sample  •  Portfolio demo")
if not MODEL.exists() or not (REPORTS / "metrics.json").exists():
    st.warning("Run python train.py in the project folder, then refresh this page.")
    st.stop()
model = cached_model(MODEL.stat().st_mtime_ns)
st.sidebar.caption(f"{model['name']}  •  Threshold {model['threshold']:.2%}")
if page == "Overview":
    overview(json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8")))
elif page == "Score a customer":
    individual(model)
else:
    batch(model)
