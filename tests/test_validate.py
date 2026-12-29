import numpy as np
import pandas as pd
import pytest

from prop99.data import clean, covariate_coverage
from prop99.validate import ValidationError, validate_panel


def test_clean_panel_passes(panel, cfg):
    summary = validate_panel(panel, cfg)
    assert summary["states"] == 11 and summary["years"] == 31 and summary["balanced"]


def test_clean_casts_years_and_flags_treatment(raw, cfg):
    panel, steps = clean(raw, cfg)
    assert panel["year"].dtype.kind == "i"
    assert panel.loc[panel["treated"] == 1, "state"].unique().tolist() == ["California"]
    assert panel.loc[panel["post"] == 1, "year"].min() == 1989
    assert steps[0]["rows"] == len(raw)


def test_clean_blanks_implausible_covariate_and_counts_it(raw, cfg):
    raw.loc[(raw["state"] == "State04") & (raw["year"] == 1997), "beer"] = 2.5
    panel, steps = clean(raw, cfg)
    step = next(s for s in steps if s["step"].startswith("Blank"))
    assert step["changed"] == 1 and "State04 1997" in step["detail"]
    assert np.isnan(panel.loc[(panel["state"] == "State04") & (panel["year"] == 1997), "beer"]).all()
    validate_panel(panel, cfg)


def test_clean_drops_repeated_rows(raw, cfg):
    doubled = pd.concat([raw, raw.iloc[:3]], ignore_index=True)
    panel, steps = clean(doubled, cfg)
    assert len(panel) == len(raw)
    assert next(s for s in steps if s["step"].startswith("Drop repeated"))["changed"] == 3


def test_duplicate_rows_fail(panel, cfg):
    broken = pd.concat([panel, panel.iloc[:2]], ignore_index=True)
    with pytest.raises(ValidationError, match="repeated state-year"):
        validate_panel(broken, cfg)


def test_missing_year_fails(panel, cfg):
    broken = panel[~((panel["state"] == "State02") & (panel["year"] == 1985))]
    with pytest.raises(ValidationError, match="State02 is missing years"):
        validate_panel(broken, cfg)


def test_all_problems_are_reported_together(panel, cfg):
    broken = panel.copy()
    broken.loc[0, "cigsale"] = np.nan
    broken.loc[5, "retprice"] = 9999.0
    with pytest.raises(ValidationError) as err:
        validate_panel(broken, cfg)
    assert len(err.value.problems) == 2
    assert any("null values in cigsale" in p for p in err.value.problems)
    assert any("retprice outside" in p for p in err.value.problems)


def test_missing_column_fails(panel, cfg):
    with pytest.raises(ValidationError, match="missing column: retprice"):
        validate_panel(panel.drop(columns="retprice"), cfg)


def test_empty_predictor_window_fails(panel, cfg):
    broken = panel.copy()
    broken.loc[broken["state"] == "State03", "beer"] = np.nan
    with pytest.raises(ValidationError, match="beer has no data in 1984-1988"):
        validate_panel(broken, cfg)


def test_covariate_coverage_reports_spans(panel):
    coverage = covariate_coverage(panel)
    assert coverage["beer"]["first_full_year"] == 1984
    assert coverage["age15to24"]["last_full_year"] == 1990
    assert coverage["retprice"]["missing"] == 0
