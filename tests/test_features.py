import numpy as np

from prop99.features import (
    did_frame,
    gap_to_donor_mean,
    outcome_matrix,
    predictor_matrix,
    split_years,
    standardize,
)


def test_outcome_matrix_is_years_by_states(panel):
    wide = outcome_matrix(panel)
    assert wide.shape == (31, 11)
    assert wide.index[0] == 1970 and wide.index[-1] == 2000
    assert not wide.isna().any().any()


def test_predictor_matrix_averages_the_window(panel, cfg):
    spec = cfg["synth"]
    table = predictor_matrix(panel, spec["predictors"], spec["outcome_lags"], 1988)
    window = panel[(panel["state"] == "State05") & panel["year"].between(1980, 1988)]
    assert np.isclose(table.loc["retprice 1980-1988", "State05"], window["retprice"].mean())
    wide = outcome_matrix(panel)
    assert np.isclose(table.loc["cigsale 1975", "California"], wide.loc[1975, "California"])
    assert table.shape == (7, 11)


def test_predictor_matrix_never_uses_years_after_the_cut(panel, cfg):
    spec = cfg["synth"]
    before = predictor_matrix(panel, spec["predictors"], spec["outcome_lags"], 1984)
    changed = panel.copy()
    changed.loc[changed["year"] > 1984, ["cigsale", "retprice", "lnincome", "beer", "age15to24"]] *= 3.0
    after = predictor_matrix(changed, spec["predictors"], spec["outcome_lags"], 1984)
    assert before.equals(after)
    assert "cigsale 1988" not in before.index
    assert "retprice 1980-1984" in before.index


def test_standardize_gives_unit_spread(panel, cfg):
    spec = cfg["synth"]
    table = standardize(predictor_matrix(panel, spec["predictors"], spec["outcome_lags"], 1988))
    assert np.allclose(table.std(axis=1, ddof=0), 1.0)


def test_split_years_and_did_frame(panel):
    pre, post = split_years(panel["year"].unique(), 1989)
    assert pre[-1] == 1988 and post[0] == 1989 and len(pre) + len(post) == 31
    frame = did_frame(panel, "California", 1989)
    assert frame["d"].sum() == 12
    assert set(frame.loc[frame["d"] == 1, "state"]) == {"California"}


def test_gap_to_donor_mean(panel):
    wide = outcome_matrix(panel)
    gap = gap_to_donor_mean(wide, "California", ["State01", "State02"])
    expected = wide.loc[1990, "California"] - (wide.loc[1990, "State01"] + wide.loc[1990, "State02"]) / 2
    assert np.isclose(gap.loc[1990], expected)
