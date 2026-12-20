"""KPI calculations for social, web and email campaign exports."""

from __future__ import annotations

import pandas as pd


def add_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    imp = out["impressions"].clip(lower=1)
    out["ctr"] = out["clicks"] / imp
    out["engagement_rate"] = out["engagements"] / imp
    return out


def kpi_table(df: pd.DataFrame, by: list[str] | str) -> pd.DataFrame:
    """Aggregate impressions, reach, clicks, engagements and rates by any grouping.

    Rates are recomputed from summed counts (not averaged), which is how
    platform dashboards report them.
    """
    by = [by] if isinstance(by, str) else by
    g = df.groupby(by, observed=True).agg(
        assets=("asset_id", "count"),
        impressions=("impressions", "sum"),
        reach=("reach", "sum"),
        clicks=("clicks", "sum"),
        engagements=("engagements", "sum"),
        spend_usd=("spend_usd", "sum"),
    )
    g["ctr"] = g["clicks"] / g["impressions"].clip(lower=1)
    g["engagement_rate"] = g["engagements"] / g["impressions"].clip(lower=1)
    g["cost_per_click"] = (g["spend_usd"] / g["clicks"].where(g["clicks"] > 0)).round(2)
    return g.reset_index()


def weekly_trend(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    d = df.copy()
    d["week"] = pd.to_datetime(d["posted_at"]).dt.to_period("W").dt.start_time
    return kpi_table(d, ["week"] + ([by] if by else []))


def period_over_period(df: pd.DataFrame, end: pd.Timestamp | None = None, days: int = 7) -> dict:
    """Compare the latest `days` window with the window before it."""
    ts = pd.to_datetime(df["posted_at"])
    end = end or ts.max()
    cur = df[(ts > end - pd.Timedelta(days=days)) & (ts <= end)]
    prev = df[(ts > end - pd.Timedelta(days=2 * days)) & (ts <= end - pd.Timedelta(days=days))]

    def totals(d):
        imp = max(int(d["impressions"].sum()), 1)
        return {"assets": len(d), "impressions": int(d["impressions"].sum()), "reach": int(d["reach"].sum()),
                "ctr": d["clicks"].sum() / imp, "engagement_rate": d["engagements"].sum() / imp}

    c, p = totals(cur), totals(prev)
    change = {k: ((c[k] - p[k]) / p[k] if p[k] else None) for k in c}
    return {"window_end": end, "days": days, "current": c, "previous": p, "change": change}
