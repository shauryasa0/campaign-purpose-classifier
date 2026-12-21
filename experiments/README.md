# Hyperparameter trials

1. Edit `grid.json`. Each key lists the values to try; every combination is run.
   Tunable: `n_estimators`, `learning_rate`, `max_depth` (tree depth), `n_clusters` (K-means features).
2. Run `campaign-insights tune --note "what I'm testing"`.
3. Every trial is appended to `trials.csv` (macro F1, 5-fold CV on the training split only).
4. When you pick a winner, set it as the default in `build_pipeline` (`src/campaign_insights/model.py`),
   run `campaign-insights train` once to get the final test score, and update the README results table.

Only look at the test score for the final pick. Checking it on every trial quietly overfits to the test set.
