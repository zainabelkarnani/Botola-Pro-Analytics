# Botola Pro Analytics — Football Match Prediction & Season Simulation

A sports data science project focused on match-outcome classification and probabilistic league standings for Morocco's Botola Pro. Two approaches compare machine learning outcome probabilities and Poisson goal modeling with Elo ratings, followed by Monte Carlo season simulations.

## Project snapshot

| Indicator | Value |
|---|---:|
| Match records | 3,784 |
| Seasons | 2010–2011 to 2025–2026 (16 seasons, last partial) |
| Played matches in final snapshot | 184 |
| Remaining fixtures in snapshot | 56 |
| ML classifiers compared | 9 |
| Simulations per approach | 10,000 |
| Best recorded classifier | CatBoost |
| Best recorded accuracy | 46.88% |
| Best recorded macro-F1 | 45.54% |

The 2025–2026 forecasts are historical project outputs based on match data through 9 June 2026, not live predictions or verified final standings.

## Methodology

1. Collect and consolidate historical match results; clean round identifiers.
2. Engineer pre-match features: points, rankings, goals, recent form and home/away performance. An enriched V2 dataset additionally includes head-to-head features and other indicators.
3. Train and compare nine classifiers for home win, draw and away win. The saved training script uses the original feature dataset (V1), excludes the first two rounds, and evaluates on 2023–2024 and 2024–2025. The target season is excluded from training and evaluation.
4. Predict outcome probabilities for remaining fixtures and simulate final standings.
5. Independently estimate expected goals using Poisson regression and Elo ratings and simulate alternative final standings.

## Recorded model comparison

![Model comparison](images/model_comparison.png)

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| CatBoost | 46.88% | 45.54% |
| XGBoost | 45.54% | 44.61% |
| Random Forest | 44.87% | 43.25% |
| Gradient Boosting | 43.75% | 42.86% |
| LightGBM | 43.53% | 42.22% |
| Extra Trees | 42.41% | 38.66% |
| Hist. Gradient Boosting | 40.85% | 38.54% |
| SVC (RBF) | 41.07% | 37.63% |
| Logistic Regression | 40.18% | 33.69% |

Source: saved `model_results.csv` in the original project. These are recorded results, not a newly executed benchmark.

## Season simulation results

![Champion probabilities](images/champion_probabilities.png)

| Team | ML champion probability | Poisson–Elo champion probability | Poisson–Elo top-three probability |
|---|---:|---:|---:|
| FAR Rabat | 41.60% | 45.78% | 87.00% |
| Berkane | 20.96% | 24.14% | 68.23% |
| Maghreb Fez | 23.28% | 17.46% | 63.98% |
| Raja Casablanca | 9.16% | 6.72% | 46.88% |
| Wydad AC | 5.00% | 5.90% | 33.91% |

FAR Rabat led both simulated title-probability distributions. Differences across the two approaches illustrate model uncertainty rather than definitive outcomes.

## Repository structure

```text
Botola-Pro-Analytics/
├── scripts/       # Original Python pipeline
├── results/       # Saved aggregate evaluation and simulation outputs
├── images/        # Charts generated from saved results
├── data/          # Source and local data instructions
├── requirements.txt
└── README.md
```

## Local reproduction

Create a Python environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Supply authorized historical season CSV files in the repository root as described in [data/README.md](data/README.md). Run the scripts from the repository root, in this order:

```bash
python scripts/merge_all_seasons.py
python scripts/clean_all_seasons_rounds.py
python scripts/build_features_from_matches.py
python scripts/train_model.py
python scripts/build_remaining_fixtures.py
python scripts/predict_remaining_matches.py
python scripts/build_predicted_final_standings.py
python scripts/simulate_final_top3.py
python scripts/poisson_elo_monte_carlo.py
```

The optional `build_features_from_matches_v2.py` script produces an enriched dataset, but the supplied training script is configured for V1. Original scripts write generated CSV outputs to the root and model artifacts to `models/`. The historical snapshot is required to reproduce the saved forecast. Selenium collection scripts are retained for reference and may require updated selectors or season settings; review the source site's terms before using them.

## Limitations and future work

- Football match outcomes are inherently uncertain; the recorded classifier accuracy is modest.
- The same evaluation seasons are used to select the best model, so an additional untouched temporal test set is recommended.
- Compare against simple majority-class and Elo-only baselines; assess probability calibration and log loss.
- Check fixture completeness, official tie-break rules and data quality before interpreting final rankings.
- The project has not been rerun end-to-end in this packaging step. Package versions are not pinned because original environment versions were not supplied.
- Raw and match-level derived data and serialized models are excluded pending confirmation of redistribution rights.

## Technologies

Python, Pandas, NumPy, Selenium, Scikit-learn, CatBoost, XGBoost, LightGBM, Elo ratings, Poisson regression, Monte Carlo simulation.
