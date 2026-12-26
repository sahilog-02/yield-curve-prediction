# Yield Curve Prediction

Can the shape of the US Treasury curve today tell us where it moves next quarter? This project forecasts
quarterly changes in eight Treasury tenors and the 10Y-2Y slope, then tests whether the forecasts beat simple baselines.

## Results

<!-- results -->
Not run yet.
<!-- /results -->

## Method

The design below was committed before the first scored run.

- **Data:** ten daily FRED series from 1986: yields at 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y and 10Y, the effective fed funds rate, and the Baa-10Y credit spread. Each quarter uses the last day on which all ten were observed.
- **Features at quarter t:** three PCA factors of the yields (level, slope, curvature), fed funds and the credit spread.
- **Targets:** the change from t to t+1 in each tenor and in the slope.
- **Models:** OLS, Ridge, LASSO, KNN, CART and an MLP averaged over ten seeds.
- **Walk-forward test:** 59 quarterly refits on an expanding window, for target quarters 2010Q4 to 2025Q2. 2025Q3 to 2026Q3 is reported separately as a later holdout; it is too short to support conclusions.
- **Leakage control:** scaling, PCA and tuning are refit inside every window using only data available at the forecast date. Tuning uses time-ordered folds.
- **Baselines:** "no change" for RMSE, and the more common past direction for direction.
- **Significance:** Wilson 95% intervals, plus a permutation test on the best model's accuracy that corrects for choosing among six.

## Run it

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
python pipeline.py
```

The first run downloads the data from FRED (no API key needed) and rewrites `results/` and the table above.
Raw data is not committed, because the credit spread is derived from Moody's data.
