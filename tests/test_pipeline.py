import pandas as pd
import pytest

from campaign_insights import PURPOSES
from campaign_insights import model as M
from campaign_insights.data import generate_assets
from campaign_insights.kpi import kpi_table, period_over_period
from campaign_insights.report import build_report
from campaign_insights.segments import segment_assets


@pytest.fixture(scope="module")
def df():
    return generate_assets(800, seed=1)


def test_generator_shape_and_sanity(df):
    assert len(df) == 800
    assert set(df.purpose) <= set(PURPOSES)
    assert (df.clicks <= df.impressions).all()
    assert (df.reach <= df.impressions).all()
    assert generate_assets(50, seed=3).equals(generate_assets(50, seed=3))


def test_kpi_rates_use_summed_counts(df):
    t = kpi_table(df, "channel")
    row = t.iloc[0]
    assert row.ctr == pytest.approx(row.clicks / row.impressions)
    assert t.assets.sum() == len(df)


def test_period_over_period_keys(df):
    pop = period_over_period(df)
    assert set(pop["current"]) == {"assets", "impressions", "reach", "ctr", "engagement_rate"}


def test_classifier_beats_majority_baseline(df):
    res = M.train_and_evaluate(df, cv_folds=3)
    m = res.metrics
    assert m["test_accuracy"] > m["baselines"]["majority_class"]["accuracy"] + 0.3
    tagged = M.tag_assets(res.model, df.head(20))
    assert tagged.confidence.between(0, 1).all()
    assert set(tagged.predicted_purpose) <= set(PURPOSES)


def test_segments(df):
    seg, diag = segment_assets(df, k_range=range(3, 6))
    assert seg.segment.nunique() == diag["k"]


def test_report_writes_html(df, tmp_path):
    out = build_report(df, tmp_path / "r.html")
    html = out.read_text()
    assert "Campaign KPI report" in html and "Performance by purpose" in html


def test_tune_logs_trials(df, tmp_path):
    from campaign_insights.tune import expand_grid, run_trials

    assert len(expand_grid({"max_depth": [2, 3], "learning_rate": [0.5, 1.0]})) == 4
    with pytest.raises(ValueError):
        expand_grid({"bogus": [1]})
    log = tmp_path / "trials.csv"
    run_trials(df, {"n_estimators": [20], "max_depth": [2]}, log, cv_folds=2)
    run_trials(df, {"n_estimators": [20], "max_depth": [3]}, log, cv_folds=2)
    assert len(pd.read_csv(log)) == 2
