"""Walk-forward forecasts of quarterly US Treasury yield-curve moves. Run: python pipeline.py"""
import json
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # parallelism is across quarters, not inside BLAS
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).parent
DATA, RESULTS = ROOT / "data", ROOT / "results"

TENORS = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10"]
MACRO = ["DFF", "BAA10Y"]
SERIES = TENORS + MACRO
FIRST_TARGET, LAST_TARGET, HOLDOUT_END = "2010Q4", "2025Q2", "2026Q3"
N_MAIN = 59
SEEDS = range(10)

MODELS = {
    "OLS": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100, 1000]}),
    "LASSO": (Lasso(max_iter=50_000), {"model__alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]}),
    "KNN": (KNeighborsRegressor(), {"model__n_neighbors": [3, 5, 10, 20]}),
    "CART": (DecisionTreeRegressor(random_state=0), {"model__max_depth": [1, 2, 3], "model__min_samples_leaf": [5, 10]}),
    # One network per target: scikit-learn 1.10's multi-output loss is averaged over outputs but its gradient is not, which breaks lbfgs
    "MLP": (
        MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=2000, random_state=0)),
        {"model__estimator__alpha": [0.1, 1, 10, 100]},
    ),
}


def load_daily():
    """Download each FRED series once; delete data/ to refresh."""
    DATA.mkdir(exist_ok=True)
    columns = []
    for name in SERIES:
        path = DATA / f"{name}.csv"
        if not path.exists():
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={name}"
            pd.read_csv(url).to_csv(path, index=False)
        columns.append(pd.read_csv(path, index_col=0, parse_dates=True, na_values=".")[name])
    return pd.concat(columns, axis=1, join="inner").dropna()


def quarter_end(daily):
    """Last day of each quarter on which every series was observed."""
    return daily.groupby(daily.index.to_period("Q")).tail(1).to_period("Q").loc[:HOLDOUT_END]


def make_targets(quarterly):
    """Row t holds the change from quarter t to t+1, so it is only known at t+1."""
    y = quarterly[TENORS].shift(-1) - quarterly[TENORS]
    y["SLOPE"] = y["DGS10"] - y["DGS2"]
    return y.round(2)  # FRED quotes 2 decimals; stops float noise giving flat quarters a sign


def make_pipeline(model):
    curve = Pipeline([("scale", StandardScaler()), ("pca", PCA(3))])
    features = ColumnTransformer([("curve", curve, TENORS), ("macro", "passthrough", MACRO)])
    return Pipeline([("features", features), ("scale", StandardScaler()), ("model", model)])


def training_set(quarterly, origin):
    """Pairs whose target quarter is no later than the forecast origin."""
    past = quarterly.loc[:origin]
    return past.iloc[:-1], make_targets(past).iloc[:-1]


def forecast(quarterly, origin, name):
    """Tune and fit on data up to `origin`, then predict the change to the next quarter."""
    X, y = training_set(quarterly, origin)
    model, grid = MODELS[name]
    search = GridSearchCV(make_pipeline(clone(model)), grid, cv=TimeSeriesSplit(5, test_size=8), scoring="neg_mean_squared_error", error_score="raise")
    fitted = search.fit(X, y).best_estimator_
    x_now = quarterly.loc[[origin]]
    if name == "MLP":  # a single seed is too noisy on this few rows
        pred = np.mean([clone(fitted).set_params(model__estimator__random_state=s).fit(X, y).predict(x_now)[0] for s in SEEDS], axis=0)
    else:
        pred = fitted.predict(x_now)[0]
    row = dict(zip(y.columns, pred))
    if name == "LASSO":
        row["slope_coefs"] = int(np.count_nonzero(fitted["model"].coef_[-1]))
    return {"target_quarter": str(origin + 1), "model": name, **row}


def majority_direction(quarterly, origin):
    """Baseline: the more common slope direction so far."""
    slope = training_set(quarterly, origin)[1]["SLOPE"]
    return 1 if (slope > 0).sum() >= (slope < 0).sum() else -1


def momentum_direction(quarterly, origin):
    """Baseline: the slope repeats the direction of its latest known change."""
    return np.sign(training_set(quarterly, origin)[1]["SLOPE"].iloc[-1])


def permutation_p(pred_sign, actual_sign, n=20_000, seed=0):
    """P(best model's accuracy >= observed) when actual directions are shuffled.

    Taking the max over models inside each shuffle corrects for picking the best one.
    """
    rng = np.random.default_rng(seed)
    observed = (pred_sign == actual_sign[:, None]).mean(axis=0).max()
    best = [(pred_sign == rng.permutation(actual_sign)[:, None]).mean(axis=0).max() for _ in range(n)]
    return (1 + np.sum(np.array(best) >= observed - 1e-12)) / (n + 1)


def shift_p(pred_sign, actual_sign):
    """Same best-of-models test, but rotating the actual series so its streaks survive."""
    n = len(actual_sign)
    observed = (pred_sign == actual_sign[:, None]).mean(axis=0).max()
    best = [(pred_sign == np.roll(actual_sign, k)[:, None]).mean(axis=0).max() for k in range(1, n)]
    return (1 + np.sum(np.array(best) >= observed - 1e-12)) / n


def direction_table(pred, actual, baselines):
    """Accuracy on quarters where the slope actually moved."""
    moved = actual != 0
    signs = np.sign(pred.assign(**baselines))[moved]
    truth = np.sign(actual[moved])
    rows = {}
    for name in signs:
        hits = int((signs[name] == truth).sum())
        ci = binomtest(hits, len(truth)).proportion_ci(method="wilson")
        rows[name] = {"hits": hits, "n": len(truth), "accuracy": hits / len(truth), "ci_low": ci.low, "ci_high": ci.high}
    return pd.DataFrame(rows).T


def evaluate(quarterly, forecasts):
    actual = make_targets(quarterly)
    actual.index = (actual.index + 1).astype(str)
    main = forecasts[forecasts.target_quarter <= LAST_TARGET]
    late = forecasts[forecasts.target_quarter > LAST_TARGET]
    assert main.target_quarter.nunique() == N_MAIN

    def slope_wide(df):
        return df.pivot(index="target_quarter", columns="model", values="SLOPE")[list(MODELS)]

    def baselines(index):
        origins = [pd.Period(q, "Q") - 1 for q in index]
        rules = {"Majority baseline": majority_direction, "Momentum baseline": momentum_direction}
        return {name: [rule(quarterly, o) for o in origins] for name, rule in rules.items()}

    pred = slope_wide(main)
    truth = actual.loc[pred.index, "SLOPE"]
    direction = direction_table(pred, truth, baselines(pred.index))

    # RMSE relative to predicting no change; below 1 beats it
    ratio = {}
    for name, group in main.groupby("model"):
        group = group.set_index("target_quarter")
        act = actual.loc[group.index]
        ratio[name] = np.sqrt(((group[act.columns] - act) ** 2).mean() / (act**2).mean())
    ratio = pd.DataFrame(ratio).T.loc[list(MODELS)]

    moved = truth != 0
    late_pred = slope_wide(late)
    late_dir = direction_table(late_pred, actual.loc[late_pred.index, "SLOPE"], baselines(late_pred.index))

    pre = quarterly.loc[: pd.Period(FIRST_TARGET, "Q") - 1, TENORS]
    pca = PCA(3).fit(StandardScaler().fit_transform(pre))
    full = PCA(3).fit(StandardScaler().fit_transform(quarterly.loc[:LAST_TARGET, TENORS]))
    signs, true_signs = np.sign(pred[moved]).to_numpy(), np.sign(truth[moved]).to_numpy()
    summary = {
        "quarters": len(quarterly),
        "first_quarter": str(quarterly.index[0]),
        "refits": N_MAIN,
        "flat_slope_quarters_excluded": int((~moved).sum()),
        "best_model": direction.loc[list(MODELS), "accuracy"].idxmax(),
        "best_of_6_permutation_p": permutation_p(signs, true_signs),
        "best_of_6_circular_shift_p": shift_p(signs, true_signs),
        "pca3_variance_first_training_window": float(pca.explained_variance_ratio_.sum()),
        "pca3_variance_full_sample": float(full.explained_variance_ratio_.sum()),
        "lasso_constant_slope_forecasts": int((main.loc[main.model == "LASSO", "slope_coefs"] == 0).sum()),
        "later_holdout_quarters": int(late_pred.shape[0]),
    }
    return direction, ratio, late_dir, summary


def update_readme(direction, ratio, late_dir, s):
    lines = ["| Model | Slope direction | 95% interval | Slope RMSE vs no-change | Later holdout |", "|---|---|---|---|---|"]
    for name, r in direction.iterrows():
        rmse = f"{ratio.loc[name, 'SLOPE']:.2f}" if name in ratio.index else "-"
        late = late_dir.loc[name]
        lines.append(f"| {name} | {r.accuracy:.1%} ({r.hits:.0f}/{r.n:.0f}) | {r.ci_low:.0%} to {r.ci_high:.0%} | {rmse} | {late.hits:.0f}/{late.n:.0f} |")
    lines += [
        "",
        f"- Best-of-6 permutation test, which ignores streaks: p = {s['best_of_6_permutation_p']:.3f}",
        f"- Best-of-6 circular-shift test, which preserves streaks: p = {s['best_of_6_circular_shift_p']:.3f}",
        f"- Variance explained by 3 PCA factors: {s['pca3_variance_full_sample']:.2%} (first training window: {s['pca3_variance_first_training_window']:.2%})",
        f"- LASSO dropped every feature for slope in {s['lasso_constant_slope_forecasts']} of {s['refits']} refits, so those forecasts are a constant",
        f"- Quarters with no slope change, excluded from direction scoring: {s['flat_slope_quarters_excluded']}",
    ]
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    block = "<!-- results -->\n" + "\n".join(lines) + "\n<!-- /results -->"
    text = re.sub(r"<!-- results -->.*<!-- /results -->", lambda _: block, text, flags=re.S)
    path.write_text(text, encoding="utf-8")


def main():
    RESULTS.mkdir(exist_ok=True)
    quarterly = quarter_end(load_daily())
    origins = pd.period_range(FIRST_TARGET, HOLDOUT_END, freq="Q") - 1
    rows = Parallel(n_jobs=max(1, os.cpu_count() // 2))(delayed(forecast)(quarterly, o, m) for m in MODELS for o in origins)
    forecasts = pd.DataFrame(rows)
    direction, ratio, late_dir, summary = evaluate(quarterly, forecasts)

    forecasts.round(6).to_csv(RESULTS / "forecasts.csv", index=False)
    direction.round(4).to_csv(RESULTS / "slope_direction.csv", index_label="model")
    ratio.round(4).to_csv(RESULTS / "rmse_vs_no_change.csv", index_label="model")
    late_dir.round(4).to_csv(RESULTS / "later_holdout_direction.csv", index_label="model")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    update_readme(direction, ratio, late_dir, summary)

    from charts import draw_all
    draw_all(quarterly.loc[:LAST_TARGET], direction, ratio)
    print(direction.round(3), ratio.round(3), late_dir.round(3), json.dumps(summary, indent=2), sep="\n\n")


if __name__ == "__main__":
    main()
