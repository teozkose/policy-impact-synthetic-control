"""Turn the long panel into the matrices the estimators need."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def outcome_matrix(panel: pd.DataFrame, column: str = "cigsale") -> pd.DataFrame:
    """Wide table of the outcome: one row per year, one column per state."""
    return panel.pivot(index="year", columns="state", values=column).sort_index()


def predictor_matrix(panel: pd.DataFrame, predictors: dict[str, list[int]], outcome_lags: list[int],
                     last_pre_year: int) -> pd.DataFrame:
    """Predictors by state: covariate averages over their windows plus the outcome in chosen years.

    Windows and lags are cut at `last_pre_year`, so nothing measured after treatment can enter.
    Rows are predictors, columns are states.
    """
    rows: dict[str, pd.Series] = {}
    for col, (start, end) in predictors.items():
        end = min(end, last_pre_year)
        window = panel[panel["year"].between(start, end)]
        if window[col].notna().any():
            rows[f"{col} {start}-{end}"] = window.groupby("state")[col].mean()
    wide = outcome_matrix(panel)
    for year in outcome_lags:
        if year <= last_pre_year and year in wide.index:
            rows[f"cigsale {year}"] = wide.loc[year]
    table = pd.DataFrame(rows).T
    return table.dropna(axis=0, how="any")


def standardize(table: pd.DataFrame) -> pd.DataFrame:
    """Divide each predictor row by its spread across states so no predictor wins on units alone."""
    spread = table.std(axis=1, ddof=0).replace(0, 1.0)
    return table.div(spread, axis=0)


def gap_to_donor_mean(wide: pd.DataFrame, unit: str, donors: list[str]) -> pd.Series:
    """Outcome of one state minus the plain average of the donor states, by year."""
    return wide[unit] - wide[donors].mean(axis=1)


def did_frame(panel: pd.DataFrame, treated: str, treatment_year: int) -> pd.DataFrame:
    """Long frame with the treatment dummy for a two-way fixed effects regression."""
    frame = panel[["state", "year", "cigsale"]].copy()
    frame["d"] = ((frame["state"] == treated) & (frame["year"] >= treatment_year)).astype(float)
    return frame


def period_labels(periods: list[list[int]]) -> list[str]:
    """[[1989, 1992]] -> ['1989-1992']."""
    return [f"{a}-{b}" for a, b in periods]


def split_years(years: Any, treatment_year: int) -> tuple[list[int], list[int]]:
    """Years before the treatment year, and from it onward."""
    years = np.asarray(sorted(years))
    return years[years < treatment_year].tolist(), years[years >= treatment_year].tolist()
