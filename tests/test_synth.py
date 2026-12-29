import numpy as np
import pandas as pd
import pytest

from prop99.evaluate import filtered_p_values, ratio_p_value, well_fitted
from prop99.features import outcome_matrix, predictor_matrix, split_years, standardize
from prop99.synth import (
    SynthFit,
    leave_one_out,
    placebo_fits,
    rmspe,
    simplex_least_squares,
    synthetic_control,
)
from tests.conftest import TRUE_WEIGHTS, make_panel


def _setup(panel, cfg):
    wide = outcome_matrix(panel)
    donors = [s for s in wide.columns if s != "California"]
    pre, post = split_years(wide.index, 1989)
    spec = cfg["synth"]
    table = standardize(predictor_matrix(panel, spec["predictors"], spec["outcome_lags"], 1988))
    return wide, donors, pre, post, table


def test_simplex_least_squares_recovers_known_weights():
    rng = np.random.default_rng(1)
    a = rng.normal(100, 20, size=(30, 8))
    truth = np.array([0.6, 0.0, 0.25, 0.0, 0.0, 0.15, 0.0, 0.0])
    w = simplex_least_squares(a, a @ truth)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all()
    assert np.allclose(w, truth, atol=1e-3)


def test_simplex_least_squares_stays_on_the_simplex_when_target_is_outside():
    a = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    w = simplex_least_squares(a, np.array([10.0, 10.0]))
    assert np.isclose(w.sum(), 1.0) and (w >= -1e-12).all()
    assert w[2] > 0.99


def test_rmspe():
    assert np.isclose(rmspe(np.array([3.0, -4.0])), np.sqrt(12.5))


def test_outcomes_method_finds_the_planted_donors_and_effect(cfg):
    from prop99.data import clean

    panel = clean(make_panel(noise=0.05, seed=5), cfg)[0]  # low noise, so the blend is identifiable
    wide, donors, pre, post, _ = _setup(panel, cfg)
    fit = synthetic_control(wide, "California", donors, pre, "outcomes")
    for state, weight in TRUE_WEIGHTS.items():
        assert abs(fit.weights[state] - weight) < 0.08
    assert fit.pre_rmspe < 0.5
    assert abs(fit.gap.loc[post].mean() - (-15.0)) < 1.5


def test_covariates_method_returns_valid_weights_and_effect(panel, cfg):
    wide, donors, pre, post, table = _setup(panel, cfg)
    fit = synthetic_control(wide, "California", donors, pre, "covariates", table, cfg["synth"])
    assert np.isclose(fit.weights.sum(), 1.0) and (fit.weights >= 0).all()
    assert np.isclose(fit.importance.sum(), 1.0)
    assert abs(fit.gap.loc[post].mean() - (-15.0)) < 4.0


def test_weights_do_not_depend_on_post_period_data(panel, cfg):
    wide, donors, pre, _, table = _setup(panel, cfg)
    shocked = wide.copy()
    shocked.loc[shocked.index >= 1989] += np.random.default_rng(3).normal(0, 30, shocked.loc[1989:].shape)
    for method, predictors in (("outcomes", None), ("covariates", table)):
        a = synthetic_control(wide, "California", donors, pre, method, predictors, cfg["synth"])
        b = synthetic_control(shocked, "California", donors, pre, method, predictors, cfg["synth"])
        assert np.allclose(a.weights, b.weights)


def test_no_effect_gives_a_gap_near_zero(cfg):
    from prop99.data import clean

    panel = clean(make_panel(effect=0.0, seed=4), cfg)[0]
    wide, donors, pre, post, _ = _setup(panel, cfg)
    fit = synthetic_control(wide, "California", donors, pre, "outcomes")
    assert abs(fit.gap.loc[post].mean()) < 1.5


def test_bad_inputs_raise(panel, cfg):
    wide, donors, pre, _, _ = _setup(panel, cfg)
    with pytest.raises(ValueError, match="own donor"):
        synthetic_control(wide, "California", donors + ["California"], pre, "outcomes")
    with pytest.raises(ValueError, match="unknown method"):
        synthetic_control(wide, "California", donors, pre, "magic")
    with pytest.raises(ValueError, match="predictor table"):
        synthetic_control(wide, "California", donors, pre, "covariates")


def test_placebos_exclude_themselves_and_treated_ranks_first(panel, cfg):
    wide, donors, pre, post, _ = _setup(panel, cfg)
    fit = synthetic_control(wide, "California", donors, pre, "outcomes")
    placebos = placebo_fits(wide, donors, pre, "outcomes")
    assert set(placebos) == set(donors)
    for state, placebo in placebos.items():
        assert state not in placebo.weights.index and "California" not in placebo.weights.index
    test = ratio_p_value(fit, placebos)
    assert test["rank"] == 1 and np.isclose(test["p"], 1 / 11)


def test_leave_one_out_removes_each_weighted_donor(panel, cfg):
    wide, donors, pre, _, _ = _setup(panel, cfg)
    fit = synthetic_control(wide, "California", donors, pre, "outcomes")
    refits = leave_one_out(wide, fit, pre, min_weight=0.05)
    assert set(TRUE_WEIGHTS) <= set(refits)
    for state, refit in refits.items():
        assert state not in refit.weights.index


def _fake_fit(unit: str, pre: float, post_gap: float) -> SynthFit:
    years = [1987, 1988, 1989, 1990]
    gap = pd.Series([pre, -pre, post_gap, post_gap], index=years)
    return SynthFit(unit, "outcomes", pd.Series(dtype=float), None, gap * 0, gap, pre_rmspe=pre,
                    post_rmspe=abs(post_gap))


def test_ratio_and_filtered_p_values_on_hand_built_fits():
    treated = _fake_fit("T", 1.0, -10.0)
    placebos = {"A": _fake_fit("A", 1.0, -2.0), "B": _fake_fit("B", 1.0, 3.0),
                "C": _fake_fit("C", 30.0, -60.0), "D": _fake_fit("D", 0.5, -6.0)}
    test = ratio_p_value(treated, placebos)
    assert test["rank"] == 2 and test["n"] == 5 and np.isclose(test["p"], 0.4)
    assert test["next_highest_state"] == "D"
    assert well_fitted(treated, placebos, 2) == ["A", "B", "D"]
    filtered = filtered_p_values(treated, placebos, [1989, 1990], [2, 50])
    assert filtered["2"] == {"kept": 3, "as_negative": 0, "p": 0.25}
    assert filtered["50"]["as_negative"] == 1 and np.isclose(filtered["50"]["p"], 0.4)
