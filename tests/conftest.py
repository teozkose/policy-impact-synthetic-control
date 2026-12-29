"""Generated state-year panels with a known effect, so tests never download anything."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from prop99.config import load_config

TREATED = "California"
TRUE_WEIGHTS = {"State01": 0.5, "State02": 0.3, "State03": 0.2}


def make_panel(n_donors: int = 10, effect: float = -15.0, drift: float = 0.0, noise: float = 0.5,
               seed: int = 0) -> pd.DataFrame:
    """A balanced 1970-2000 panel. The treated state is a fixed blend of three donors before 1989,
    then drops by `effect`. `drift` adds a yearly linear trend to the treated state only."""
    rng = np.random.default_rng(seed)
    years = np.arange(1970, 2001)
    common = 130 - 1.2 * (years - 1970) + np.cumsum(rng.normal(0, 1.0, len(years)))
    factor = np.cumsum(rng.normal(0, 1.5, len(years)))
    sales: dict[str, np.ndarray] = {}
    for i in range(1, n_donors + 1):
        level, loading = rng.uniform(-25, 25), rng.uniform(-1.5, 1.5)
        own = np.cumsum(rng.normal(0, 0.6, len(years)))  # each state also wanders on its own
        sales[f"State{i:02d}"] = common + level + loading * factor + own + rng.normal(0, noise, len(years))
    blend = sum(w * sales[s] for s, w in TRUE_WEIGHTS.items())
    sales[TREATED] = (blend + rng.normal(0, noise / 2, len(years)) + drift * (years - 1970)
                      + np.where(years >= 1989, effect, 0.0))
    rows = []
    for j, (state, values) in enumerate(sorted(sales.items())):
        for year, value in zip(years, values, strict=True):
            rows.append({
                "state": state, "year": float(year), "cigsale": float(value),
                "lnincome": 9.4 + 0.02 * (year - 1970) + 0.01 * j if year >= 1972 else np.nan,
                "beer": 20.0 + j if year >= 1984 else np.nan,
                "age15to24": 0.17 + 0.001 * j if year <= 1990 else np.nan,
                "retprice": 35.0 + 5.0 * (year - 1970) + j,
            })
    return pd.DataFrame(rows)


@pytest.fixture()
def cfg() -> dict:
    """The real config with small search settings and the generated panel's size."""
    config = copy.deepcopy(load_config())
    config["validation"]["n_states"] = 11
    config["synth"].update({"v_starts": 2, "v_maxiter": 400, "workers": 1, "boot": 200})
    return config


@pytest.fixture()
def raw() -> pd.DataFrame:
    return make_panel()


@pytest.fixture()
def panel(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from prop99.data import clean

    return clean(raw, cfg)[0]
