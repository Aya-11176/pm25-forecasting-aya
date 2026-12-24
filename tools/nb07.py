"""Notebook 07: refreshed strict one-day-ahead results, ablation and learning curve."""

def cells():
    return [
        ("md", """# 07 · Strict one-day-ahead forecasting — Gradient Boosting (G7)

**Primary operational experiment.** Predict PM2.5 on day *t* using only information available no later than *t−1*. Same-day meteorological, satellite and pollutant measurements are excluded. The earlier 34-feature experiment remains a separate same-day-covariate sensitivity analysis and is not the primary day-ahead result."""),
        ("code", """from pathlib import Path
import json
import pandas as pd
ROOT = Path.cwd().parent
OUT = ROOT / 'results/G7/strict_day_ahead'
print('Project root:', ROOT)
print('Strict result folder:', OUT)"""),
        ("md", "## 1 · Strict input feature whitelist"),
        ("code", """features = pd.read_csv(OUT / 'feature_manifest.csv')
print('Strict feature count:', len(features))
features"""),
        ("md", "## 2 · Full 36-configuration hyperparameter search"),
        ("code", """grid = pd.read_csv(OUT / 'grid_search_summary.csv')
selected = json.loads((OUT / 'selected_config.json').read_text())
print('Selected configuration:', selected['best'])
print('Configurations evaluated:', len(grid))
grid"""),
        ("md", "## 3 · Temporal, spatial and diagnostic random cross-validation"),
        ("code", """cv = pd.read_csv(OUT / 'cv_results.csv')
cv.groupby(['scheme', 'feature_set']).agg(
    folds=('fold', 'count'), mean_RMSE=('rmse', 'mean'), sd_RMSE=('rmse', 'std'),
    mean_MAE=('mae', 'mean'), mean_R2=('r2', 'mean')
).round(3)"""),
        ("md", "## 4 · Independent held-out test and persistence baseline"),
        ("code", """test = pd.read_csv(OUT / 'test_results.csv')
test[['model','n_features','n_train','n_test','n_test_stations','rmse','mae','r2',
      'rmse_ci95_low_station_bootstrap','rmse_ci95_high_station_bootstrap']].round(3)"""),
        ("md", "## 5 · Permutation importance, ranking stability and paired persistence comparison"),
        ("code", """importance = pd.read_csv(OUT / 'feature_importance_summary.csv')
comparisons = pd.read_csv(OUT / 'comparisons.csv')
print('Top permutation-importance features:')
print(importance.head(12).round(4).to_string(index=False))
comparisons.round(4)"""),
        ("md", "## 6 · Strict feature-family ablation\n\nEach family is removed in turn from the full 21-feature set. All variants use the same five temporal folds and selected parameters. Holm-adjusted comparisons are included; interpret the five-fold p-values cautiously."),
        ("code", """ablation = pd.read_csv(OUT / 'ablation_summary.csv')
ablation_comparisons = pd.read_csv(OUT / 'ablation_comparisons.csv')
print(ablation.round(3).to_string(index=False))
print(ablation_comparisons.round(4).to_string(index=False))"""),
        ("md", "## 7 · Training-size curve and monthly held-out test errors\n\nThe learning curve uses a fixed temporal validation block. Monthly errors are descriptive summaries of the already-held-out test predictions; they are not used for tuning."),
        ("code", """size_curve = pd.read_csv(OUT / 'training_size_curve.csv')
monthly = pd.read_csv(OUT / 'test_monthly.csv')
print(size_curve.round(3).to_string(index=False))
monthly.round(3)"""),
        ("md", """## Interpretation and limitations

- The strict model uses 21 features available no later than the previous day; the spatial experiment uses 10 features and removes PM2.5 history for unseen stations.
- The full 36-configuration grid selected 100 estimators, learning rate 0.05 and max depth 3.
- Removing PM2.5 history worsened mean temporal CV RMSE in all five folds, but the exact p-value is 0.0625 and the Holm-adjusted p-value is 0.25; this is descriptive, not statistically significant after correction.
- The independent test period is used only for final evaluation and monthly error description, not hyperparameter selection.
- The 34-feature same-day-covariate experiment is a separate prediction setting and must not be presented as the operational next-day forecast."""),
    ]
