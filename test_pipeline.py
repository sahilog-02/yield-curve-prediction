"""Leakage and scoring checks on synthetic data; no network needed."""
import numpy as np
import pandas as pd
import pytest

import pipeline as p

ORIGIN = pd.Period("2010Q3", "Q")


@pytest.fixture
def quarterly():
    rng = np.random.default_rng(0)
    index = pd.period_range("1990Q1", "2015Q4", freq="Q")
    level = 5 + rng.normal(0, 0.4, len(index)).cumsum()
    noise = rng.normal(0, 0.2, (len(index), len(p.SERIES)))
    return pd.DataFrame(level[:, None] + noise, index=index, columns=p.SERIES).round(2)


@pytest.mark.parametrize("name", p.MODELS)
def test_forecast_ignores_the_future(quarterly, name):
    corrupted = quarterly.copy()
    corrupted.loc[ORIGIN + 1 :] = 999.0
    assert p.forecast(quarterly, ORIGIN, name) == p.forecast(corrupted, ORIGIN, name)


def test_last_training_target_is_the_origin_quarter(quarterly):
    X, y = p.training_set(quarterly, ORIGIN)
    assert X.index[-1] == y.index[-1] == ORIGIN - 1
    expected = quarterly.loc[ORIGIN, "DGS2"] - quarterly.loc[ORIGIN - 1, "DGS2"]
    assert y["DGS2"].iloc[-1] == pytest.approx(expected)


def test_quarter_end_uses_one_common_date():
    days = pd.to_datetime(["2020-03-30", "2020-03-31", "2020-06-30"])
    daily = pd.DataFrame({"a": [1, 2, 3]}, index=days)
    assert p.quarter_end(daily)["a"].tolist() == [2, 3]


def test_flat_quarters_are_not_scored():
    index = list("abcd")
    pred = pd.DataFrame({"m": [0.1, -0.1, 0.1, 0.1]}, index=index)
    table = p.direction_table(pred, pd.Series([0.2, -0.3, 0.0, -0.1], index=index), {"base": [1, 1, 1, 1]})
    assert (table.loc["m", "hits"], table.loc["m", "n"]) == (2, 3)


def test_permutation_test_separates_skill_from_noise():
    truth = np.tile([1, -1], 30)
    noise = np.random.default_rng(1).choice([-1, 1], (60, 6))
    assert p.permutation_p(noise, truth, n=500) > 0.05
    assert p.permutation_p(np.column_stack([noise, truth]), truth, n=500) < 0.01


def test_shift_test_separates_skill_from_noise():
    rng = np.random.default_rng(2)
    truth = rng.choice([-1, 1], 60)
    assert p.shift_p(truth[:, None], truth) == pytest.approx(1 / 60)
    assert p.shift_p(rng.choice([-1, 1], (60, 6)), truth) > 0.05


def test_momentum_uses_the_latest_known_slope_change(quarterly):
    slope = (quarterly["DGS10"] - quarterly["DGS2"]).round(2)
    expected = np.sign(round(slope[ORIGIN] - slope[ORIGIN - 1], 2))
    assert p.momentum_direction(quarterly, ORIGIN) == expected
