"""Checks the panel must pass before any estimate is made. Failures are collected and raised together."""

from __future__ import annotations

from typing import Any

import pandas as pd

from prop99.data import COLUMNS


class ValidationError(ValueError):
    """Raised with every failed check listed, so a bad download is fixed in one pass."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("panel failed validation:\n- " + "\n- ".join(problems))


def check_schema(panel: pd.DataFrame) -> list[str]:
    """Required columns exist and the numeric ones are numeric."""
    problems = [f"missing column: {c}" for c in COLUMNS if c not in panel.columns]
    for col in COLUMNS[1:]:
        if col in panel.columns and not pd.api.types.is_numeric_dtype(panel[col]):
            problems.append(f"column {col} is not numeric")
    return problems


def check_panel_shape(panel: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """One row per state and year, every state observed in every year, the treated state present."""
    study = cfg["study"]
    problems: list[str] = []
    dupes = int(panel.duplicated(["state", "year"]).sum())
    if dupes:
        problems.append(f"{dupes} repeated state-year rows")
    years = set(range(study["first_year"], study["last_year"] + 1))
    seen = panel.groupby("state")["year"].agg(set)
    gaps = {state: sorted(years - have) for state, have in seen.items() if years - have}
    for state, missing in list(gaps.items())[:5]:
        problems.append(f"{state} is missing years {missing[:5]}")
    if len(gaps) > 5:
        problems.append(f"{len(gaps) - 5} more states have missing years")
    extra = sorted(set(panel["year"]) - years)
    if extra:
        problems.append(f"years outside {study['first_year']}-{study['last_year']}: {extra[:5]}")
    if study["treated"] not in set(panel["state"]):
        problems.append(f"treated state {study['treated']} is not in the panel")
    expected = cfg["validation"].get("n_states")
    if expected and panel["state"].nunique() != expected:
        problems.append(f"{panel['state'].nunique()} states, expected {expected}")
    return problems


def check_values(panel: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """The outcome and price are never null; every measured value sits inside its plausible range."""
    problems: list[str] = []
    for col in ("cigsale", "retprice"):
        nulls = int(panel[col].isna().sum())
        if nulls:
            problems.append(f"{nulls} null values in {col}")
    for col, (low, high) in cfg["validation"]["ranges"].items():
        values = panel[col].dropna()
        bad = int(((values < low) | (values > high)).sum())
        if bad:
            problems.append(f"{bad} values of {col} outside [{low}, {high}]")
    return problems


def check_predictor_windows(panel: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Every state needs at least one value of each covariate inside its averaging window."""
    problems: list[str] = []
    for col, (start, end) in cfg["synth"]["predictors"].items():
        window = panel[panel["year"].between(start, end)]
        counts = window.groupby("state")[col].count()
        empty = counts[counts == 0].index.tolist()
        if empty:
            problems.append(f"{col} has no data in {start}-{end} for {len(empty)} states, e.g. {empty[:3]}")
    return problems


def validate_panel(panel: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run every check. Raises ValidationError listing all failures; returns a summary when clean."""
    problems = check_schema(panel)
    if not problems:
        problems += check_panel_shape(panel, cfg)
        problems += check_values(panel, cfg)
        problems += check_predictor_windows(panel, cfg)
    if problems:
        raise ValidationError(problems)
    return {
        "rows": int(len(panel)),
        "states": int(panel["state"].nunique()),
        "years": int(panel["year"].nunique()),
        "first_year": int(panel["year"].min()),
        "last_year": int(panel["year"].max()),
        "duplicates": 0,
        "balanced": True,
        "checks_passed": 4,
    }
