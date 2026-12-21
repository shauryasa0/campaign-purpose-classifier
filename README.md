# Campaign Purpose Classifier

![CI](https://github.com/shauryasa0/campaign-purpose-classifier/actions/workflows/ci.yml/badge.svg)

An end-to-end marketing analytics pipeline that **tags campaign assets by purpose** (awareness, promotion, event, engagement, recruitment) with AdaBoost and K-means, **automates weekly KPI reporting**, and serves an **interactive dashboard** for social, web and email performance.

> This is a public re-implementation of the kind of work I do as a Marketing Insights Analyst. It runs entirely on **synthetic data** produced by `campaign_insights.data`. No data from any real organization is included.

## Why

Marketing teams publish thousands of posts, emails and banners, but rarely tag *why* each one exists. Without a purpose tag you can't answer questions like "do event posts outperform promotions on TikTok?" Tagging by hand doesn't scale, so this project learns the tag from the caption and metadata, then feeds it into automated reporting.

## Architecture

```mermaid
flowchart LR
    A[Asset export<br/>CSV: caption, channel,<br/>format, metrics] --> B[Features<br/>TF-IDF 1-2 grams<br/>+ one-hot channel/format<br/>+ time & CTA flags]
    B --> C[K-means on SVD<br/>text embedding<br/>→ cluster features]
    B --> D[AdaBoost<br/>depth-3 trees, 300 rounds]
    C --> D
    D --> E[Purpose tags<br/>+ confidence]
    E --> F[KPI engine<br/>CTR, ER, reach,<br/>week-over-week]
    A --> G[K-means content<br/>segments, k by silhouette]
    F --> H[HTML KPI report]
    F --> I[Streamlit dashboard]
    G --> I
```

## Results (synthetic data, 4,700 assets, 80/20 split)

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Majority class | 25.6% | 8.2% |
| Single decision tree | 45.5% | 39.3% |
| Logistic regression | 86.1% | 85.3% |
| **AdaBoost + K-means features** | **85.7%** | **84.8%** |

5-fold CV accuracy for AdaBoost: **87.2% ± 0.7%**.

### Tuning

I ran 12 configurations (`n_estimators` 150/300 × `learning_rate` 0.5/1.0 × `max_depth` 2/3/4), scored by 5-fold CV macro F1 on the training split only. The full log is in [`experiments/trials.csv`](experiments/trials.csv).

- **More rounds mattered most.** 300 estimators beat 150 in 5 of 6 pairings. The biggest gain was at depth 2 (0.835 → 0.867), where weak learners need more rounds.
- **Depth and learning rate barely mattered at 300 rounds.** The best setting (depth 2, lr 0.5: 0.867 ± 0.008) is within one standard deviation of the default (depth 3, lr 0.5: 0.864 ± 0.011).
- I kept the default. A gain smaller than the CV noise isn't a real improvement, and switching on it would amount to tuning to noise.

What I took from it:
- Boosting turns a weak single tree (45%) into a strong classifier (86%), which is the whole point of AdaBoost.
- A linear model on TF-IDF is just as good here. On text-heavy features that's expected, and I keep it as a baseline so the ensemble has to justify itself.
- The generator flips 4% of labels and mixes vocabulary across purposes on purpose, so the ceiling is well below 100%. **Recruitment** has the lowest recall (71%) because it is the smallest class (12% of assets), so its misses spill into the larger classes, most often event and awareness.
- Low-confidence predictions are surfaced in the dashboard for human review rather than trusted blindly.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"

campaign-insights all          # generate → train → tag → report
streamlit run app/dashboard.py # dashboard at http://localhost:8501
pytest -q
```

Individual steps: `campaign-insights generate | train | tag | report | tune --help`.

## Hyperparameter trials

Edit [`experiments/grid.json`](experiments/grid.json), then run `campaign-insights tune --note "what I'm testing"`.
Each configuration is scored with 5-fold CV (macro F1) on the training split only, and every trial is appended to
`experiments/trials.csv`, so the full tuning history stays in the repo. See [`experiments/README.md`](experiments/README.md).
A sample report is in [`reports/sample_kpi_report.html`](reports/sample_kpi_report.html).

## Dashboard

- **Overview:** last-7-day KPI tiles with week-over-week change and trends by channel
- **By purpose:** engagement heatmap by purpose × format, and CTR by posting hour
- **Content segments:** K-means segments (k chosen by silhouette) with top terms and performance
- **Model:** CV/test metrics, confusion matrix, baselines, and lowest-confidence tags for review

## Project layout

```
src/campaign_insights/
  data.py      synthetic asset generator
  model.py     feature pipeline, K-means cluster features, AdaBoost, evaluation
  segments.py  K-means content segmentation
  kpi.py       KPI aggregation and period-over-period
  report.py    HTML report (Plotly + Jinja)
  cli.py       command-line entry point
app/dashboard.py  Streamlit app
tests/            pytest suite (runs in CI)
```

## Using your own data

Any CSV with `asset_id, campaign_id, posted_at, channel, format, caption, has_cta_link, impressions, reach, clicks, engagements, spend_usd` works. Include a `purpose` column for training. Tagging and reporting don't need one.

## License

MIT
