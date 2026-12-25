"""Fit the candidates and pick a threshold without looking at the test set."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import CATEGORICAL, NUMERIC, SEED, SEGMENT_COLS


def build_pipeline(classifier):
    transform = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
    ])
    return Pipeline([("transform", transform), ("classifier", classifier)])


def best_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The final point has no threshold. Clip the denominator to avoid dividing by zero.
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def select_model(x_train, y_train, x_val, y_val):
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1500, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=8,
                                                 random_state=SEED, n_jobs=2),
        "XGBoost": XGBClassifier(n_estimators=160, learning_rate=0.04, max_depth=3,
                                 eval_metric="logloss", random_state=SEED, n_jobs=2),
    }
    leaderboard = []
    best_ap = -1
    for name, classifier in candidates.items():
        model = build_pipeline(classifier).fit(x_train, y_train)
        scores = model.predict_proba(x_val)[:, 1]
        ap = float(average_precision_score(y_val, scores))
        leaderboard.append({"model": name, "average_precision": ap,
                            "roc_auc": float(roc_auc_score(y_val, scores))})
        if ap > best_ap:
            best_ap = ap
            winner = {"name": name, "model": model, "threshold": best_threshold(y_val, scores)}
    return winner, sorted(leaderboard, key=lambda row: -row["average_precision"])


def fit_segments(x_train):
    # Standardization prevents units such as dollars from dominating the distances.
    segments = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=20,
                                                       random_state=SEED))
    segments.fit(x_train[SEGMENT_COLS])
    centers = segments[0].inverse_transform(segments[1].cluster_centers_)
    # Give clusters consistent display names in order of increasing average tenure.
    names = {int(label): f"Group {rank}" for rank, label in enumerate(
        np.argsort(centers[:, 0]), start=1)}
    return segments, names


def evaluate(y, scores, threshold):
    actual = np.asarray(y)
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, predictions, labels=[0, 1]).ravel()
    k = int(np.ceil(0.10 * len(scores)))
    top = np.argsort(-scores, kind="stable")[:k]
    return {
        "roc_auc": float(roc_auc_score(actual, scores)),
        "average_precision": float(average_precision_score(actual, scores)),
        "brier_score": float(brier_score_loss(actual, scores)),
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "base_rate": float(actual.mean()), "top_count": k,
        "top_churners": int(actual[top].sum()),
        "lift_at_10pct": float(actual[top].mean() / actual.mean()),
    }
