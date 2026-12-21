"""Purpose-tag classifier: TF-IDF + metadata features, K-means cluster features, AdaBoost."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from . import PURPOSES

TEXT_COL = "caption"
CAT_COLS = ["channel", "format"]


class KMeansClusterFeatures(BaseEstimator, TransformerMixin):
    """Reduce TF-IDF with SVD, cluster with K-means, and emit one-hot cluster membership.

    Lets the supervised model use unsupervised content groupings as features, fitted
    only on training folds so there is no leakage.
    """

    def __init__(self, n_clusters: int = 12, n_components: int = 50, random_state: int = 0):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.svd_ = TruncatedSVD(self.n_components, random_state=self.random_state).fit(X)
        Z = self.svd_.transform(X)
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(Z)
        return self

    def transform(self, X):
        labels = self.kmeans_.predict(self.svd_.transform(X))
        return sparse.csr_matrix(np.eye(self.n_clusters)[labels])


def _time_features(df: pd.DataFrame) -> np.ndarray:
    ts = pd.to_datetime(df["posted_at"])
    return np.column_stack([
        ts.dt.hour / 23.0,
        (ts.dt.day_of_week >= 5).astype(float),
        df["has_cta_link"].astype(float),
    ])


def build_pipeline(n_estimators: int = 300, learning_rate: float = 0.5, n_clusters: int = 12,
                   max_depth: int = 3, random_state: int = 0) -> Pipeline:
    text = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("union", FeatureUnion([
            ("raw", FunctionTransformer(accept_sparse=True)),
            ("clusters", KMeansClusterFeatures(n_clusters=n_clusters, random_state=random_state)),
        ])),
    ])
    features = ColumnTransformer([
        ("text", text, TEXT_COL),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("time", FunctionTransformer(_time_features), ["posted_at", "has_cta_link"]),
    ])
    clf = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=max_depth, random_state=random_state),
        n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state,
    )
    return Pipeline([("features", features), ("clf", clf)])


def _baseline(estimator) -> Pipeline:
    features = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), TEXT_COL),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline([("features", features), ("clf", estimator)])


@dataclass
class TrainResult:
    model: Pipeline
    metrics: dict = field(default_factory=dict)


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2, cv_folds: int = 5,
                       random_state: int = 0) -> TrainResult:
    X, y = df.drop(columns=["purpose"]), df["purpose"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                              random_state=random_state)
    model = build_pipeline(random_state=random_state)
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    baselines = {}
    for name, est in {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "single_decision_tree": DecisionTreeClassifier(max_depth=8, random_state=random_state),
    }.items():
        b = _baseline(est).fit(X_tr, y_tr).predict(X_te)
        baselines[name] = {"accuracy": accuracy_score(y_te, b), "macro_f1": f1_score(y_te, b, average="macro")}

    metrics = {
        "n_train": len(X_tr), "n_test": len(X_te),
        "cv_accuracy_mean": float(cv_scores.mean()), "cv_accuracy_std": float(cv_scores.std()),
        "test_accuracy": float(accuracy_score(y_te, pred)),
        "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
        "labels": PURPOSES,
        "confusion_matrix": confusion_matrix(y_te, pred, labels=PURPOSES).tolist(),
        "per_class": classification_report(y_te, pred, labels=PURPOSES, output_dict=True),
        "baselines": baselines,
    }
    return TrainResult(model=model, metrics=metrics)


def save(result: TrainResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2))


def load(model_path: Path) -> Pipeline:
    return joblib.load(model_path)


def tag_assets(model: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Add predicted purpose and confidence columns to an asset export."""
    X = df.drop(columns=["purpose"], errors="ignore")
    proba = model.predict_proba(X)
    out = df.copy()
    out["predicted_purpose"] = model.classes_[proba.argmax(1)]
    out["confidence"] = proba.max(1).round(3)
    return out
