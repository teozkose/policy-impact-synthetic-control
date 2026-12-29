"""Synthetic control written from scratch.

A synthetic control is a weighted average of untreated states, with weights that are non-negative and
sum to one, chosen so the average looks like the treated state before the policy. Two versions:

- "covariates": match a set of predictors (covariate averages and a few outcome years). Each predictor
  gets an importance, and the importances are searched so the resulting weights track the outcome
  best over the whole pre-period (the nested problem of Abadie, Diamond and Hainmueller, 2010).
- "outcomes": match every pre-period year of the outcome directly, with no covariates.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

METHODS = ("covariates", "outcomes")


@dataclass
class SynthFit:
    """One fitted synthetic control and what it implies."""

    unit: str
    method: str
    weights: pd.Series            # donor state -> weight
    importance: pd.Series | None  # predictor -> importance (covariates method only)
    synthetic: pd.Series          # year -> synthetic outcome
    gap: pd.Series                # year -> actual minus synthetic
    pre_rmspe: float
    post_rmspe: float

    @property
    def ratio(self) -> float:
        """Post-period RMSPE over pre-period RMSPE: how much larger the gap gets after treatment."""
        return self.post_rmspe / self.pre_rmspe if self.pre_rmspe > 0 else float("inf")


def rmspe(gap: np.ndarray | pd.Series) -> float:
    """Root mean squared prediction error of a gap series."""
    values = np.asarray(gap, dtype=float)
    return float(np.sqrt(np.mean(values**2))) if values.size else float("nan")


def simplex_least_squares(a: np.ndarray, b: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """Minimise ||a w - b||^2 over weights w >= 0 that sum to one."""
    n = a.shape[1]
    if n == 1:
        return np.ones(1)
    scale = float(np.sqrt(np.mean(a**2))) or 1.0  # keep the objective near 1 so the solver's tolerances mean something
    a, b = a / scale, b / scale
    gram = a.T @ a
    cross = a.T @ b
    if start is None:
        # warm start: non-negative least squares with a heavy extra row that pulls the weights to sum to one
        heavy = 100.0 * float(np.abs(a).max())
        start, _ = nnls(np.vstack([a, np.full((1, n), heavy)]), np.append(b, heavy))
        start = start / start.sum() if start.sum() > 0 else np.full(n, 1.0 / n)
    w0 = start
    result = minimize(
        lambda w: float(w @ gram @ w - 2.0 * cross @ w),
        w0,
        jac=lambda w: 2.0 * (gram @ w - cross),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w = np.clip(result.x, 0.0, None)
    return w / w.sum()


def _softmax(theta: np.ndarray) -> np.ndarray:
    e = np.exp(theta - theta.max())
    return e / e.sum()


def fit_importance(x1: np.ndarray, x0: np.ndarray, z1: np.ndarray, z0: np.ndarray, starts: int = 3,
                   maxiter: int = 150, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Search predictor importances v so the implied donor weights fit the pre-period outcome best.

    x1 (k,), x0 (k, donors): standardised predictors. z1 (t,), z0 (t, donors): pre-period outcomes.
    Returns (v, w). The search is not convex, so it runs from several starts and keeps the best.
    """
    k = x0.shape[0]

    def weights_for(theta: np.ndarray) -> np.ndarray:
        root_v = np.sqrt(_softmax(theta))
        return simplex_least_squares(x0 * root_v[:, None], x1 * root_v)

    def loss(theta: np.ndarray) -> float:
        return float(np.mean((z1 - z0 @ weights_for(theta)) ** 2))

    rng = np.random.default_rng(seed)
    best_theta, best_loss = np.zeros(k), float("inf")
    # equal importances, then one start leaning on each predictor, then random starts
    initial = [np.zeros(k)] + [4.0 * np.eye(k)[i] for i in range(k)]
    initial += [rng.normal(0.0, 2.0, k) for _ in range(max(0, starts))]
    for theta0 in initial:
        result = minimize(loss, theta0, method="Nelder-Mead",
                          options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6})
        if result.fun < best_loss:
            best_theta, best_loss = result.x, float(result.fun)
    return _softmax(best_theta), weights_for(best_theta)


def synthetic_control(wide: pd.DataFrame, unit: str, donors: list[str], pre_years: list[int],
                      method: str = "covariates", predictors: pd.DataFrame | None = None,
                      settings: dict[str, Any] | None = None) -> SynthFit:
    """Fit a synthetic control for `unit` from `donors` using data in `pre_years` only.

    wide: years x states outcome table. predictors: standardised predictors x states (covariates method).
    Years after the last pre-period year are treated as the post-period.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; use one of {METHODS}")
    if unit in donors:
        raise ValueError("the treated unit cannot be its own donor")
    settings = settings or {}
    z1 = wide.loc[pre_years, unit].to_numpy(float)
    z0 = wide.loc[pre_years, donors].to_numpy(float)
    importance = None
    if method == "covariates":
        if predictors is None:
            raise ValueError("the covariates method needs a predictor table")
        v, w = fit_importance(predictors[unit].to_numpy(float), predictors[donors].to_numpy(float), z1, z0,
                              starts=settings.get("v_starts", 3), maxiter=settings.get("v_maxiter", 150),
                              seed=settings.get("seed", 0))
        importance = pd.Series(v, index=predictors.index, name="importance")
    else:
        w = simplex_least_squares(z0, z1)
    weights = pd.Series(w, index=donors, name="weight")
    synthetic = pd.Series(wide[donors].to_numpy(float) @ w, index=wide.index, name="synthetic")
    gap = (wide[unit] - synthetic).rename("gap")
    post_years = [y for y in wide.index if y > max(pre_years)]
    return SynthFit(unit, method, weights, importance, synthetic, gap,
                    pre_rmspe=rmspe(gap.loc[pre_years]), post_rmspe=rmspe(gap.loc[post_years]))


def _fit_job(job: tuple) -> SynthFit:
    wide, unit, donors, pre_years, method, predictors, settings = job
    return synthetic_control(wide, unit, donors, pre_years, method, predictors, settings)


def fit_many(jobs: list[tuple], workers: int = 1) -> list[SynthFit]:
    """Run several independent fits, in parallel processes when workers > 1."""
    if workers <= 1 or len(jobs) <= 1:
        return [_fit_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_fit_job, jobs))


def placebo_fits(wide: pd.DataFrame, donors: list[str], pre_years: list[int], method: str = "covariates",
                 predictors: pd.DataFrame | None = None, settings: dict[str, Any] | None = None,
                 workers: int = 1) -> dict[str, SynthFit]:
    """Pretend each donor state was treated and fit it from the remaining donors.

    The truly treated state is never in `donors`, so it cannot help build a placebo.
    """
    jobs = [(wide, state, [d for d in donors if d != state], pre_years, method, predictors, settings)
            for state in donors]
    return {fit.unit: fit for fit in fit_many(jobs, workers)}


def leave_one_out(wide: pd.DataFrame, fit: SynthFit, pre_years: list[int],
                  predictors: pd.DataFrame | None = None, settings: dict[str, Any] | None = None,
                  min_weight: float = 0.01, workers: int = 1) -> dict[str, SynthFit]:
    """Refit after removing each donor that carries real weight, one at a time."""
    donors = list(fit.weights.index)
    dropped = [state for state, w in fit.weights.items() if w >= min_weight]
    jobs = [(wide, fit.unit, [d for d in donors if d != state], pre_years, fit.method, predictors, settings)
            for state in dropped]
    return dict(zip(dropped, fit_many(jobs, workers), strict=True))


def predictor_balance(table: pd.DataFrame, fit: SynthFit) -> pd.DataFrame:
    """Predictor values for the treated state, its synthetic control and the plain donor average."""
    donors = list(fit.weights.index)
    out = pd.DataFrame({
        "treated": table[fit.unit],
        "synthetic": table[donors].to_numpy(float) @ fit.weights.to_numpy(float),
        "donor_mean": table[donors].mean(axis=1),
    })
    if fit.importance is not None:
        out["importance"] = fit.importance.reindex(out.index)
    return out
