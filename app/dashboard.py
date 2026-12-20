"""Streamlit dashboard: KPIs, purpose-tag performance and K-means content segments.

Run locally:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_insights import model as M
from campaign_insights.data import generate_assets
from campaign_insights.kpi import add_rates, kpi_table, period_over_period, weekly_trend
from campaign_insights.segments import segment_assets, segment_summary

st.set_page_config(page_title="Campaign Insights", layout="wide")


@st.cache_data(show_spinner="Generating data and training the classifier…")
def load(n: int, seed: int):
    df = generate_assets(n, seed)
    res = M.train_and_evaluate(df)
    tagged = M.tag_assets(res.model, df)
    seg, diag = segment_assets(tagged)
    return seg, res.metrics, diag


with st.sidebar:
    st.header("Data")
    n = st.select_slider("Synthetic assets", [1000, 2500, 4700], value=4700)
    seed = st.number_input("Seed", value=42, step=1)
    df, metrics, diag = load(n, int(seed))
    st.caption("All data is synthetic. See the README for how it is generated.")
    st.header("Filters")
    channels = st.multiselect("Channel", sorted(df.channel.unique()), default=sorted(df.channel.unique()))
    purposes = st.multiselect("Predicted purpose", sorted(df.predicted_purpose.unique()),
                              default=sorted(df.predicted_purpose.unique()))
    dmin, dmax = df.posted_at.min().date(), df.posted_at.max().date()
    dr = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)

f = df[df.channel.isin(channels) & df.predicted_purpose.isin(purposes)]
if isinstance(dr, tuple) and len(dr) == 2:
    f = f[(f.posted_at.dt.date >= dr[0]) & (f.posted_at.dt.date <= dr[1])]
if f.empty:
    st.warning("No assets match these filters.")
    st.stop()

st.title("Campaign Insights")
tab_kpi, tab_purpose, tab_seg, tab_model = st.tabs(["Overview", "By purpose", "Content segments", "Model"])

with tab_kpi:
    pop = period_over_period(f)
    c = st.columns(4)
    for col, (k, label, fmt) in zip(c, [("impressions", "Impressions", "{:,.0f}"), ("reach", "Reach", "{:,.0f}"),
                                        ("ctr", "CTR", "{:.2%}"), ("engagement_rate", "Engagement rate", "{:.2%}")]):
        d = pop["change"][k]
        col.metric(label + " (last 7 days)", fmt.format(pop["current"][k]), None if d is None else f"{d:+.1%}")
    tr = weekly_trend(f, "channel")
    metric = st.radio("Trend metric", ["engagement_rate", "ctr", "impressions"], horizontal=True)
    fig = px.line(tr, x="week", y=metric, color="channel")
    if metric != "impressions":
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(kpi_table(f, "channel"), width="stretch", hide_index=True)

with tab_purpose:
    by = kpi_table(f, ["predicted_purpose", "format"])
    st.plotly_chart(px.density_heatmap(by, x="format", y="predicted_purpose", z="engagement_rate",
                                       histfunc="avg", text_auto=".1%", color_continuous_scale="Blues"),
                    width="stretch")
    hourly = add_rates(f).assign(hour=f.posted_at.dt.hour).groupby(["hour", "predicted_purpose"])["ctr"].mean()
    st.plotly_chart(px.line(hourly.reset_index(), x="hour", y="ctr", color="predicted_purpose",
                            title="Average CTR by posting hour").update_yaxes(tickformat=".1%"),
                    width="stretch")

with tab_seg:
    st.write(f"K-means picked **k = {diag['k']}** segments by silhouette score.")
    summ = segment_summary(f, diag)
    st.dataframe(summ, width="stretch", hide_index=True)
    sil = pd.DataFrame({"k": list(diag["silhouette"]), "silhouette": list(diag["silhouette"].values())})
    st.plotly_chart(px.line(sil, x="k", y="silhouette", markers=True, title="Silhouette by k"),
                    width="stretch")

with tab_model:
    a, b, c = st.columns(3)
    a.metric("CV accuracy", f"{metrics['cv_accuracy_mean']:.1%}", f"±{metrics['cv_accuracy_std']:.1%}",
             delta_color="off")
    b.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
    c.metric("Test macro F1", f"{metrics['test_macro_f1']:.1%}")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"])
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels={"x": "Predicted", "y": "Actual"}), width="stretch")
    st.dataframe(pd.DataFrame(metrics["baselines"]).T.style.format("{:.1%}"), width="stretch")
    st.subheader("Lowest-confidence tags (send to human review)")
    st.dataframe(f.nsmallest(20, "confidence")[["asset_id", "caption", "channel", "predicted_purpose",
                                                 "confidence"]], width="stretch", hide_index=True)
