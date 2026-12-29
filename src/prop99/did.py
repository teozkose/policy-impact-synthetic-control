"""Before/after, difference-in-differences and trend-adjusted estimators, with placebo inference.

Every estimator here builds its counterfactual from the plain average of the donor states. They differ in
what they assume about how the treated state would have moved relative to that average.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from prop99.features import gap_to_donor_mean


def before_after(wide: pd.DataFrame, unit: str, pre_years: list[int], post_years: list[int]) -> float:
    """Naive estimate: the state's own post-period average minus its pre-period average."""
    return float(wide.loc[post_years, unit].mean() - wide.loc[pre_years, unit].mean())


def did_2x2(wide: pd.DataFrame, unit: str, donors: list[str], pre_years: list[int],
            post_years: list[int]) -> float:
    """Difference-in-differences: change in the state minus the change in the donor average."""
    gap = gap_to_donor_mean(wide, unit, donors)
    return float(gap.loc[post_years].mean() - gap.loc[pre_years].mean())


def did_counterfactual(wide: pd.DataFrame, unit: str, donors: list[str], fit_years: list[int]) -> pd.Series:
    """What DiD predicts without treatment: the donor average shifted by the state's usual distance from it."""
    gap = gap_to_donor_mean(wide, unit, donors)
    return wide[donors].mean(axis=1) + gap.loc[fit_years].mean()


def trend_counterfactual(wide: pd.DataFrame, unit: str, donors: list[str], fit_years: list[int]) -> pd.Series:
    """Like DiD, but the distance from the donor average is allowed to keep drifting at its fitted linear rate."""
    gap = gap_to_donor_mean(wide, unit, donors)
    slope, intercept = np.polyfit(fit_years, gap.loc[fit_years].to_numpy(float), 1)
    years = wide.index.to_numpy(float)
    return wide[donors].mean(axis=1) + intercept + slope * years


def trend_adjusted(wide: pd.DataFrame, unit: str, donors: list[str], pre_years: list[int],
                   post_years: list[int]) -> float:
    """Average post-period gap between the state and its trend-adjusted counterfactual."""
    counterfactual = trend_counterfactual(wide, unit, donors, pre_years)
    return float((wide[unit] - counterfactual).loc[post_years].mean())


def pre_trend_slope(wide: pd.DataFrame, unit: str, donors: list[str], pre_years: list[int]) -> float:
    """Yearly drift of the state away from the donor average before treatment. Zero under parallel trends."""
    gap = gap_to_donor_mean(wide, unit, donors)
    return float(np.polyfit(pre_years, gap.loc[pre_years].to_numpy(float), 1)[0])


def event_gaps(wide: pd.DataFrame, unit: str, donors: list[str], reference_year: int) -> pd.Series:
    """Event-study path: the gap to the donor average in each year, relative to the reference year.

    With one treated state these are exactly the year-by-treated coefficients of a two-way fixed effects
    event-study regression, without having to fit it.
    """
    gap = gap_to_donor_mean(wide, unit, donors)
    return (gap - gap.loc[reference_year]).rename(unit)


def twfe(frame: pd.DataFrame) -> dict[str, Any]:
    """Two-way fixed effects regression with errors clustered by state.

    frame: long table with state, year, cigsale and the treatment dummy d. The clustered interval is
    reported for reference only: with a single treated state it is known to be far too narrow.
    """
    model = smf.ols("cigsale ~ d + C(state) + C(year)", data=frame)
    result = model.fit(cov_type="cluster", cov_kwds={"groups": frame["state"].astype("category").cat.codes})
    low, high = result.conf_int().loc["d"]
    return {"effect": float(result.params["d"]), "se_cluster": float(result.bse["d"]),
            "ci_cluster": [float(low), float(high)], "p_cluster": float(result.pvalues["d"]),
            "n_obs": int(result.nobs), "r2": float(result.rsquared)}


def placebo_distribution(estimator: Any, wide: pd.DataFrame, donors: list[str], *args: Any) -> pd.Series:
    """Apply an estimator to every donor state as if it had been treated, using the other donors."""
    return pd.Series({state: estimator(wide, state, [d for d in donors if d != state], *args)
                      for state in donors})


def randomization_p(effect: float, placebos: pd.Series) -> float:
    """Two-sided permutation p-value: the share of states (the treated one included) at least as extreme."""
    extreme = int((placebos.abs() >= abs(effect)).sum())
    return (1 + extreme) / (1 + len(placebos))


def noise_interval(effect: float, placebos: pd.Series, level: float = 0.90) -> list[float]:
    """Effect minus the central `level` range of placebo effects: what untreated states show by chance."""
    tail = (1.0 - level) / 2.0
    low, high = placebos.quantile([tail, 1.0 - tail])
    return [float(effect - high), float(effect - low)]
