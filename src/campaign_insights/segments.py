"""Unsupervised content segmentation with K-means on text + performance features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .kpi import add_rates


def segment_assets(df: pd.DataFrame, k_range=range(4, 11), random_state: int = 0,
                   sample: int = 2000) -> tuple[pd.DataFrame, dict]:
    """Cluster assets into content segments, choosing k by silhouette score.

    Returns the assets with a `segment` column and a dict of diagnostics
    (silhouette per k, chosen k, top terms per segment).
    """
    df = add_rates(df)
    tfidf = TfidfVectorizer(min_df=3, stop_words="english")
    T = tfidf.fit_transform(df["caption"])
    svd = TruncatedSVD(20, random_state=random_state)
    text = svd.fit_transform(T)
    perf = StandardScaler().fit_transform(np.column_stack([
        np.log1p(df["impressions"]), df["ctr"], df["engagement_rate"],
    ]))
    Z = np.hstack([StandardScaler().fit_transform(text), perf * 1.5])

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(Z), min(sample, len(Z)), replace=False)
    scores = {}
    for k in k_range:
        labels = KMeans(k, n_init=10, random_state=random_state).fit_predict(Z)
        scores[k] = float(silhouette_score(Z[idx], labels[idx]))
    best_k = max(scores, key=scores.get)
    km = KMeans(best_k, n_init=10, random_state=random_state).fit(Z)

    out = df.copy()
    out["segment"] = km.labels_
    terms = np.array(tfidf.get_feature_names_out())
    top_terms = {}
    for s in range(best_k):
        mean_w = np.asarray(T[km.labels_ == s].mean(0)).ravel()
        top_terms[s] = terms[mean_w.argsort()[::-1][:5]].tolist()
    return out, {"silhouette": scores, "k": best_k, "top_terms": top_terms}


def segment_summary(df: pd.DataFrame, diagnostics: dict) -> pd.DataFrame:
    g = df.groupby("segment").agg(
        assets=("asset_id", "count"),
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        engagements=("engagements", "sum"),
        top_channel=("channel", lambda s: s.mode().iat[0]),
        top_purpose=("purpose", lambda s: s.mode().iat[0]),
    )
    g["ctr"] = g["clicks"] / g["impressions"]
    g["engagement_rate"] = g["engagements"] / g["impressions"]
    g["top_terms"] = [", ".join(diagnostics["top_terms"][s]) for s in g.index]
    return g.reset_index().sort_values("engagement_rate", ascending=False)
