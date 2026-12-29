"""Download, load and clean the state-year panel of cigarette sales."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from prop99.config import resolve

COLUMNS = ["state", "year", "cigsale", "lnincome", "beer", "age15to24", "retprice"]
COVARIATES = ["lnincome", "beer", "age15to24", "retprice"]


def download(cfg: dict[str, Any], force: bool = False) -> Path:
    """Fetch the CSV once and cache it under data/. Returns the local path."""
    path = resolve(cfg["data"]["csv"])
    if path.exists() and not force and path.stat().st_size >= cfg["data"]["min_csv_bytes"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(cfg["data"]["url"], timeout=60)
    response.raise_for_status()
    if len(response.content) < cfg["data"]["min_csv_bytes"]:
        raise RuntimeError(f"download is only {len(response.content)} bytes; expected the full panel")
    path.write_bytes(response.content)
    return path


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV exactly as published."""
    return pd.read_csv(path)


def clean(raw: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Tidy the raw table into the analysis panel and record what each step changed.

    Returns the panel (one row per state and year, sorted) and a list of cleaning steps with counts.
    """
    study = cfg["study"]
    steps: list[dict[str, Any]] = [{"step": "Rows as downloaded", "rows": int(len(raw)), "changed": 0}]
    df = raw.copy()

    stripped = df["state"].astype(str).str.strip()
    steps.append({"step": "Trim whitespace in state names", "rows": int(len(df)),
                  "changed": int((stripped != df["state"]).sum())})
    df["state"] = stripped

    fractional = int((df["year"] % 1 != 0).sum())
    df = df[df["year"] % 1 == 0].copy()
    df["year"] = df["year"].astype(int)
    steps.append({"step": "Cast year from float to integer (drop fractional years)", "rows": int(len(df)),
                  "changed": fractional})

    in_window = df["year"].between(study["first_year"], study["last_year"])
    steps.append({"step": f"Keep {study['first_year']}-{study['last_year']}", "rows": int(in_window.sum()),
                  "changed": int((~in_window).sum())})
    df = df[in_window]

    dupes = int(df.duplicated(["state", "year"]).sum())
    df = df.drop_duplicates(["state", "year"])
    steps.append({"step": "Drop repeated state-year rows", "rows": int(len(df)), "changed": dupes})

    df = df[COLUMNS].sort_values(["state", "year"]).reset_index(drop=True)
    blanked: list[str] = []
    for col in ("lnincome", "beer", "age15to24"):
        low, high = cfg["validation"]["ranges"][col]
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        blanked += [f"{r.state} {r.year} {col}={getattr(r, col):g}" for r in df[bad].itertuples()]
        df.loc[bad, col] = float("nan")
    steps.append({"step": "Blank covariate values outside their plausible range", "rows": int(len(df)),
                  "changed": len(blanked), "detail": "; ".join(blanked)})
    df["treated"] = (df["state"] == study["treated"]).astype(int)
    df["post"] = (df["year"] >= study["treatment_year"]).astype(int)
    steps.append({"step": "Add treated and post flags", "rows": int(len(df)), "changed": 0})
    return df, steps


def covariate_coverage(panel: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """For each covariate: how many values are missing and which years have data for every state."""
    out: dict[str, dict[str, Any]] = {}
    n_states = panel["state"].nunique()
    for col in COVARIATES:
        per_year = panel.groupby("year")[col].count()
        full = per_year[per_year == n_states].index
        out[col] = {
            "missing": int(panel[col].isna().sum()),
            "missing_share": float(panel[col].isna().mean()),
            "first_full_year": int(full.min()) if len(full) else None,
            "last_full_year": int(full.max()) if len(full) else None,
        }
    return out
