import numpy as np
import pandas as pd

from prop99 import did
from prop99.data import clean
from prop99.evaluate import bootstrap_mean_ci, effect_summary
from prop99.features import did_frame, outcome_matrix, split_years
from tests.conftest import make_panel


def _wide(panel):
    wide = outcome_matrix(panel)
    donors = [s for s in wide.columns if s != "California"]
    pre, post = split_years(wide.index, 1989)
    return wide, donors, pre, post


def test_before_after_includes_the_common_decline(panel):
    wide, donors, pre, post = _wide(panel)
    naive = did.before_after(wide, "California", pre, post)
    assert naive < did.did_2x2(wide, "California", donors, pre, post) - 5


def test_twfe_matches_the_two_by_two_estimate(panel):
    wide, donors, pre, post = _wide(panel)
    simple = did.did_2x2(wide, "California", donors, pre, post)
    regression = did.twfe(did_frame(panel, "California", 1989))
    assert np.isclose(regression["effect"], simple, atol=1e-6)
    assert regression["n_obs"] == len(panel)


def test_event_gaps_are_zero_in_the_reference_year(panel):
    wide, donors, _, _ = _wide(panel)
    gaps = did.event_gaps(wide, "California", donors, 1988)
    assert gaps.loc[1988] == 0
    assert gaps.loc[1995] < -8


def test_trend_adjustment_fixes_a_drifting_state(cfg):
    panel = clean(make_panel(effect=-15.0, drift=-1.0, seed=2), cfg)[0]
    wide, donors, pre, post = _wide(panel)
    plain = did.did_2x2(wide, "California", donors, pre, post)
    adjusted = did.trend_adjusted(wide, "California", donors, pre, post)
    assert did.pre_trend_slope(wide, "California", donors, pre) < -0.7
    assert abs(plain - (-15.0)) > 8          # the drift is counted as an effect
    assert abs(adjusted - (-15.0)) < abs(plain - (-15.0))


def test_counterfactuals_match_the_state_before_treatment(panel):
    wide, donors, pre, _ = _wide(panel)
    counterfactual = did.did_counterfactual(wide, "California", donors, pre)
    assert abs((wide["California"] - counterfactual).loc[pre].mean()) < 1e-9


def test_placebo_distribution_and_p_value(panel):
    wide, donors, pre, post = _wide(panel)
    placebos = did.placebo_distribution(did.did_2x2, wide, donors, pre, post)
    assert list(placebos.index) == donors
    assert np.isclose(did.randomization_p(-100.0, placebos), 1 / 11)
    assert did.randomization_p(0.0, placebos) == 1.0


def test_noise_interval_is_the_effect_minus_placebo_quantiles():
    placebos = pd.Series(np.linspace(-10, 10, 201))
    low, high = did.noise_interval(-20.0, placebos, level=0.90)
    assert np.isclose(low, -29.0) and np.isclose(high, -11.0)


def test_effect_summary_periods_and_shares():
    years = list(range(1989, 1993))
    gap = pd.Series([-10.0, -10.0, -30.0, -30.0], index=years)
    counterfactual = pd.Series(100.0, index=years)
    out = effect_summary(gap, counterfactual, years, [[1989, 1990], [1991, 1992]])
    assert out["avg"] == -20.0 and np.isclose(out["avg_pct"], -0.2)
    assert out["last"] == -30.0 and out["cumulative"] == -80.0
    assert out["periods"]["1991-1992"] == {"avg": -30.0, "pct": -0.3}


def test_bootstrap_ci_brackets_the_mean_and_is_repeatable():
    values = np.random.default_rng(0).normal(5.0, 1.0, 60)
    low, high = bootstrap_mean_ci(values, 500, seed=1)
    assert low < values.mean() < high
    assert [low, high] == bootstrap_mean_ci(values, 500, seed=1)
