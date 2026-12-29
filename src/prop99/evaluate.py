"""Scoring: effect summaries, permutation inference for synthetic control, and the hold-out comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from prop99.did import did_counterfactual, trend_counterfactual
from prop99.features import predictor_matrix, standardize
from prop99.synth import SynthFit, fit_many, rmspe


def effect_summary(gap: pd.Series, counterfactual: pd.Series, post_years: list[int],
                   periods: list[list[int]]) -> dict[str, Any]:
    """Average, final-year and per-period effects in outcome units and as a share of the counterfactual."""
    last = post_years[-1]
    out: dict[str, Any] = {
        "avg": float(gap.loc[post_years].mean()),
        "avg_pct": float(gap.loc[post_years].sum() / counterfactual.loc[post_years].sum()),
        "last": float(gap.loc[last]),
        "last_pct": float(gap.loc[last] / counterfactual.loc[last]),
        "cumulative": float(gap.loc[post_years].sum()),
        "periods": {},
    }
    for start, end in periods:
        years = [y for y in post_years if start <= y <= end]
        out["periods"][f"{start}-{end}"] = {
            "avg": float(gap.loc[years].mean()),
            "pct": float(gap.loc[years].sum() / counterfactual.loc[years].sum()),
        }
    return out


def ratio_p_value(treated: SynthFit, placebos: dict[str, SynthFit]) -> dict[str, Any]:
    """Permutation test on the post/pre RMSPE ratio: the treated state's rank among all states."""
    ratios = pd.Series({state: fit.ratio for state, fit in placebos.items()})
    n = len(ratios) + 1
    rank = 1 + int((ratios >= treated.ratio).sum())
    return {"ratio": float(treated.ratio), "rank": rank, "n": n, "p": rank / n,
            "next_highest": float(ratios.max()), "next_highest_state": str(ratios.idxmax())}


def well_fitted(treated: SynthFit, placebos: dict[str, SynthFit], k: float) -> list[str]:
    """Placebo states whose pre-period fit is no worse than k times the treated state's."""
    return [state for state, fit in placebos.items() if fit.pre_rmspe <= k * treated.pre_rmspe]


def filtered_p_values(treated: SynthFit, placebos: dict[str, SynthFit], post_years: list[int],
                      filters: list[float]) -> dict[str, dict[str, Any]]:
    """Share of states with an average post-period gap at least as negative as the treated state's,
    after dropping placebos that could not be fitted before treatment."""
    effect = float(treated.gap.loc[post_years].mean())
    out: dict[str, dict[str, Any]] = {}
    for k in filters:
        kept = well_fitted(treated, placebos, k)
        lower = sum(float(placebos[s].gap.loc[post_years].mean()) <= effect for s in kept)
        out[str(k)] = {"kept": len(kept), "as_negative": lower, "p": (1 + lower) / (1 + len(kept))}
    return out


def placebo_effects(placebos: dict[str, SynthFit], states: list[str], years: list[int]) -> pd.Series:
    """Average gap over `years` for each listed placebo state."""
    return pd.Series({s: float(placebos[s].gap.loc[years].mean()) for s in states})


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int, level: float = 0.95) -> list[float]:
    """Percentile bootstrap interval for the mean of `values` (one value per state)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))]


def holdout_comparison(panel: pd.DataFrame, wide: pd.DataFrame, cfg: dict[str, Any],
                       workers: int = 1) -> dict[str, Any]:
    """Which counterfactual method predicts untreated outcomes best, out of sample?

    Every state (the treated one included, since nothing here is after the policy) is fitted on the early
    pre-period and scored on the later pre-period it never saw. No state was treated in those years, so a
    good method should leave an error near zero. Returns per-state RMSPE by method and the summary.
    """
    study, synth_cfg = cfg["study"], cfg["synth"]
    early = synth_cfg["early"]
    pre_years = [y for y in wide.index if y < study["treatment_year"]]
    fit_years = [y for y in pre_years if y < early["holdout_first_year"]]
    check_years = [y for y in pre_years if y >= early["holdout_first_year"]]
    states = list(wide.columns)
    table = standardize(predictor_matrix(panel, early["predictors"], early["outcome_lags"] + [fit_years[-1]],
                                         fit_years[-1]))
    scores: dict[str, dict[str, float]] = {m: {} for m in ("last_value", "did", "trend", "synth_cov",
                                                              "synth_out")}
    jobs_cov, jobs_out = [], []
    for state in states:
        donors = [s for s in states if s != state]
        actual = wide.loc[check_years, state]
        scores["last_value"][state] = rmspe(actual - wide.loc[fit_years[-1], state])
        scores["did"][state] = rmspe(actual - did_counterfactual(wide, state, donors, fit_years).loc[check_years])
        scores["trend"][state] = rmspe(actual - trend_counterfactual(wide, state, donors,
                                                                     fit_years).loc[check_years])
        sub = wide.loc[fit_years + check_years]
        jobs_cov.append((sub, state, donors, fit_years, "covariates", table, synth_cfg))
        jobs_out.append((sub, state, donors, fit_years, "outcomes", None, None))
    for key, jobs in (("synth_cov", jobs_cov), ("synth_out", jobs_out)):
        for fit in fit_many(jobs, workers):
            scores[key][fit.unit] = fit.post_rmspe
    per_state = pd.DataFrame(scores)
    summary: dict[str, Any] = {}
    for i, method in enumerate(per_state.columns):
        values = per_state[method].to_numpy(float)
        summary[method] = {
            "mean": float(values.mean()), "median": float(np.median(values)),
            "ci": bootstrap_mean_ci(values, synth_cfg["boot"], synth_cfg["seed"] + i),
            "treated": float(per_state.loc[study["treated"], method]),
        }
    diff = (per_state["synth_cov"] - per_state["did"]).to_numpy(float)
    summary["synth_cov_minus_did"] = {"mean": float(diff.mean()),
                                      "ci": bootstrap_mean_ci(diff, synth_cfg["boot"], synth_cfg["seed"] + 99),
                                      "share_states_better": float((diff < 0).mean())}
    return {"fit_years": [fit_years[0], fit_years[-1]], "check_years": [check_years[0], check_years[-1]],
            "n_states": len(states), "methods": summary, "per_state": per_state}
