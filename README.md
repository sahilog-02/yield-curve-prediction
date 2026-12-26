# Yield Curve Prediction

Can the shape of the US Treasury curve today tell us where it moves next quarter? This project forecasts
quarterly changes in eight Treasury tenors and the 10Y-2Y slope, then tests whether the forecasts beat simple baselines.

## Results

<!-- results -->
| Model | Slope direction | 95% interval | Slope RMSE vs no-change | Later holdout |
|---|---|---|---|---|
| OLS | 62.7% (37/59) | 50% to 74% | 0.98 | 2/5 |
| Ridge | 62.7% (37/59) | 50% to 74% | 0.98 | 2/5 |
| LASSO | 47.5% (28/59) | 35% to 60% | 1.00 | 2/5 |
| KNN | 62.7% (37/59) | 50% to 74% | 0.98 | 2/5 |
| CART | 69.5% (41/59) | 57% to 80% | 0.98 | 3/5 |
| MLP | 67.8% (40/59) | 55% to 78% | 0.98 | 2/5 |
| Majority baseline | 49.2% (29/59) | 37% to 62% | - | 2/5 |
| Momentum baseline | 61.0% (36/59) | 48% to 72% | - | 3/5 |

- Best-of-6 permutation test, which ignores streaks: p = 0.009
- Best-of-6 circular-shift test, which preserves streaks: p = 0.153
- Variance explained by 3 PCA factors: 99.96% (first training window: 99.95%)
- LASSO dropped every feature for slope in 36 of 59 refits, so those forecasts are a constant
- Quarters with no slope change, excluded from direction scoring: 0
<!-- /results -->

![Slope-direction accuracy](results/direction_accuracy.png)

**What this shows**

- Five of six models called the slope direction correctly 63% to 69% of the time, against 49% for always guessing the more common direction.
- A simple momentum rule, repeating last quarter's direction, gets 61%. OLS, Ridge and KNN beat it by one quarter in 59, and the best model (CART) by five, which is not statistically significant (paired sign test p = 0.38). Most of the predictability here is persistence.
- The evidence is suggestive, not conclusive. Plain shuffling gives p of about 0.01, but slope moves come in streaks, and a test that keeps those streaks gives about 0.15.
- Direction is easier than size: slope RMSE is at most about 2% better than assuming no change.
- For individual tenors, the linear models had 3M and 6M RMSE about 11% to 16% below no-change (not tested for significance). No model beats no-change from 5Y to 10Y.
- This is a forecasting study. It does not include trading costs, carry or a strategy.

![RMSE by tenor](results/rmse_vs_no_change.png)
![PCA loadings](results/pca_loadings.png)
![Slope history](results/slope_history.png)

## Method

The design below was committed before the first scored run.

- **Data:** ten daily FRED series from 1986: yields at 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y and 10Y, the effective fed funds rate, and the Baa-10Y credit spread. Each quarter uses the last day on which all ten were observed.
- **Features at quarter t:** three PCA factors of the yields (level, slope, curvature), fed funds and the credit spread.
- **Targets:** the change from t to t+1 in each tenor and in the slope.
- **Models:** OLS, Ridge, LASSO, KNN, CART and an MLP averaged over ten seeds.
- **Walk-forward test:** 59 quarterly refits on an expanding window, for target quarters 2010Q4 to 2025Q2. 2025Q3 to 2026Q3 is reported separately as a later holdout; it is too short to support conclusions.
- **Leakage control:** scaling, PCA and tuning are refit inside every window using only data available at the forecast date. Tuning uses time-ordered folds.
- **Baselines:** "no change" for RMSE, plus two for direction: the more common past direction, and momentum (repeat the last change).
- **Significance:** Wilson 95% intervals, plus permutation and circular-shift tests on the best model's accuracy that correct for choosing among six.

## Changes after the first scored run

The original design is in the first commit. Three things changed after seeing results:

1. **MLP bug fix.** scikit-learn 1.10 averages the multi-output MLP loss over outputs but not its gradient, so with nine targets the gradient was nine times too large and the optimiser stalled. Fitting one network per target fixes it. A tanh activation was tried first (38/59) and dropped because it did not fix the cause. MLP accuracy went from 37/59 to 40/59; the best model did not change.
2. **Stricter significance test.** The circular-shift test was added because the permutation test ignores streaks. It weakens the conclusion.
3. **Momentum baseline.** Added because slope moves are persistent, which makes the majority baseline too easy to beat.

## Run it

Built with Python 3.14.

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
python pipeline.py
```

A full run takes a few minutes. The first run downloads the data from FRED (no API key needed) and rewrites `results/` and the table above.
Raw data is not committed, because the credit spread is derived from Moody's data.
