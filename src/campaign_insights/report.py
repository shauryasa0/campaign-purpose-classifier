"""Automated KPI report: one command turns an asset export into a self-contained HTML report."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
from jinja2 import Template

from .kpi import kpi_table, period_over_period, weekly_trend

TEMPLATE = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Campaign KPI report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2933}
 h1{margin-bottom:.2rem} .sub{color:#616e7c;margin-top:0}
 .tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.5rem 0}
 .tile{border:1px solid #e4e7eb;border-radius:8px;padding:1rem}
 .tile .v{font-size:1.6rem;font-weight:600} .tile .l{color:#616e7c;font-size:.85rem}
 .up{color:#127a3a} .down{color:#b42318}
 table{border-collapse:collapse;width:100%;font-size:.9rem} th,td{padding:.4rem .6rem;border-bottom:1px solid #e4e7eb;text-align:right}
 th:first-child,td:first-child{text-align:left}
</style></head><body>
<h1>Campaign KPI report</h1>
<p class="sub">Week ending {{ end }} · generated {{ generated }} · {{ n_assets }} assets</p>
<div class="tiles">
{% for t in tiles %}<div class="tile"><div class="l">{{ t.label }}</div><div class="v">{{ t.value }}</div>
<div class="{{ 'up' if t.delta_pos else 'down' }}">{{ t.delta }} vs prior week</div></div>{% endfor %}
</div>
<h2>Highlights</h2><ul>{% for h in highlights %}<li>{{ h }}</li>{% endfor %}</ul>
<h2>Weekly trend</h2>{{ trend|safe }}
<h2>Performance by purpose</h2>{{ purpose_chart|safe }}{{ purpose_table|safe }}
<h2>Performance by channel</h2>{{ channel_table|safe }}
</body></html>""")


def _pct(x):
    return "n/a" if x is None else f"{x:+.1%}"


def _fmt_table(t: pd.DataFrame) -> str:
    t = t.copy()
    for c in ("ctr", "engagement_rate"):
        t[c] = t[c].map("{:.2%}".format)
    for c in ("impressions", "reach", "clicks", "engagements"):
        t[c] = t[c].map("{:,}".format)
    return t.to_html(index=False, border=0, na_rep="–")


def _highlights(df: pd.DataFrame, purpose_col: str) -> list[str]:
    by_p = kpi_table(df, purpose_col).sort_values("engagement_rate", ascending=False)
    by_c = kpi_table(df, "channel").sort_values("ctr", ascending=False)
    by_f = kpi_table(df, "format").sort_values("engagement_rate", ascending=False)
    top_p, top_c, top_f = by_p.iloc[0], by_c.iloc[0], by_f.iloc[0]
    return [
        f"{top_p[purpose_col].title()} content had the highest engagement rate ({top_p.engagement_rate:.2%}).",
        f"{top_c.channel.title()} drove the best click-through rate ({top_c.ctr:.2%}).",
        f"{top_f.format.title()} was the strongest format for engagement ({top_f.engagement_rate:.2%}).",
    ]


def build_report(df: pd.DataFrame, out_path: Path, purpose_col: str = "purpose") -> Path:
    pop = period_over_period(df)
    cur, chg = pop["current"], pop["change"]
    tiles = [
        {"label": "Impressions", "value": f"{cur['impressions']:,}", "delta": _pct(chg["impressions"])},
        {"label": "Reach", "value": f"{cur['reach']:,}", "delta": _pct(chg["reach"])},
        {"label": "CTR", "value": f"{cur['ctr']:.2%}", "delta": _pct(chg["ctr"])},
        {"label": "Engagement rate", "value": f"{cur['engagement_rate']:.2%}", "delta": _pct(chg["engagement_rate"])},
    ]
    for t, k in zip(tiles, ["impressions", "reach", "ctr", "engagement_rate"]):
        t["delta_pos"] = (chg[k] or 0) >= 0

    trend = weekly_trend(df)
    fig_t = px.line(trend, x="week", y=["ctr", "engagement_rate"], labels={"value": "rate", "variable": ""})
    by_p = kpi_table(df, purpose_col)
    fig_p = px.bar(by_p, x=purpose_col, y=["ctr", "engagement_rate"], barmode="group",
                   labels={"value": "rate", "variable": ""})
    for f in (fig_t, fig_p):
        f.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10}, yaxis_tickformat=".1%")

    html = TEMPLATE.render(
        end=pop["window_end"].date(), generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_assets=len(df), tiles=tiles, highlights=_highlights(df, purpose_col),
        trend=fig_t.to_html(full_html=False, include_plotlyjs=False),
        purpose_chart=fig_p.to_html(full_html=False, include_plotlyjs=False),
        purpose_table=_fmt_table(by_p), channel_table=_fmt_table(kpi_table(df, "channel")),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path
