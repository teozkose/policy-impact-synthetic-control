"""Run the study end to end: data -> validation -> estimators -> placebo tests -> figures -> metrics.

Usage: python -m prop99.pipeline [data|run|report|all]
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import pandas as pd

from prop99 import did
from prop99.config import load_config, resolve
from prop99.data import clean, covariate_coverage, download, load_raw
from prop99.evaluate import (
    effect_summary,
    filtered_p_values,
    holdout_comparison,
    placebo_effects,
    ratio_p_value,
    well_fitted,
)
from prop99.features import did_frame, outcome_matrix, predictor_matrix, split_years, standardize
from prop99.synth import SynthFit, leave_one_out, placebo_fits, predictor_balance, synthetic_control
from prop99.validate import validate_panel


def stage_data(cfg: dict[str, Any]) -> pd.DataFrame:
    """Download, clean and validate; write the panel and a data summary."""
    raw = load_raw(download(cfg))
    panel, steps = clean(raw, cfg)
    summary = validate_panel(panel, cfg)
    summary["cleaning"] = steps
    summary["coverage"] = covariate_coverage(panel)
    panel.to_csv(resolve(cfg["data"]["panel"]), index=False)
    results = resolve(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    (results / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"data: {summary['rows']} rows, {summary['states']} states, {summary['first_year']}-{summary['last_year']}")
    return panel


def did_block(wide: pd.DataFrame, panel: pd.DataFrame, cfg: dict[str, Any], treated: str, donors: list[str],
              pre: list[int], post: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Naive, DiD and trend-adjusted estimates with placebo inference, plus the event-study paths."""
    study = cfg["study"]
    out: dict[str, Any] = {"before_after": did.before_after(wide, treated, pre, post)}

    effect = did.did_2x2(wide, treated, donors, pre, post)
    placebos = did.placebo_distribution(did.did_2x2, wide, donors, pre, post)
    counterfactual = did.did_counterfactual(wide, treated, donors, pre)
    out["did"] = {
        **effect_summary(wide[treated] - counterfactual, counterfactual, post, study["periods"]),
        "twfe": did.twfe(did_frame(panel, treated, study["treatment_year"])),
        "p_placebo": did.randomization_p(effect, placebos),
        "band": did.noise_interval(effect, placebos),
    }

    slope = did.pre_trend_slope(wide, treated, donors, pre)
    slopes = did.placebo_distribution(did.pre_trend_slope, wide, donors, pre)
    out["pre_trend"] = {"slope": slope, "p_placebo": did.randomization_p(slope, slopes),
                        "drift_over_pre_period": slope * (pre[-1] - pre[0])}

    effect_t = did.trend_adjusted(wide, treated, donors, pre, post)
    placebos_t = did.placebo_distribution(did.trend_adjusted, wide, donors, pre, post)
    counterfactual_t = did.trend_counterfactual(wide, treated, donors, pre)
    out["trend"] = {
        **effect_summary(wide[treated] - counterfactual_t, counterfactual_t, post, study["periods"]),
        "p_placebo": did.randomization_p(effect_t, placebos_t),
        "band": did.noise_interval(effect_t, placebos_t),
    }

    ref = cfg["did"]["reference_year"]
    event = did.event_gaps(wide, treated, donors, ref)
    event_placebos = pd.DataFrame({s: did.event_gaps(wide, s, [d for d in donors if d != s], ref)
                                   for s in donors})
    out["event"] = {str(y): float(v) for y, v in event.items()}
    art = {"event": event, "event_placebos": event_placebos, "did_counterfactual": counterfactual,
           "trend_counterfactual": counterfactual_t}
    return out, art


def synth_block(fit: SynthFit, placebos: dict[str, SynthFit], cfg: dict[str, Any],
                post: list[int]) -> dict[str, Any]:
    """Effect, fit quality and permutation inference for one synthetic control specification."""
    study, synth_cfg = cfg["study"], cfg["synth"]
    kept = well_fitted(fit, placebos, synth_cfg["band_filter"])
    effect = float(fit.gap.loc[post].mean())
    weights = fit.weights[fit.weights >= 0.001].sort_values(ascending=False)
    pre_fit = pd.Series({s: f.pre_rmspe for s, f in placebos.items()})
    return {
        "worst_fitted": {s: float(v) for s, v in pre_fit.nlargest(3).items()},
        **effect_summary(fit.gap, fit.synthetic, post, study["periods"]),
        "pre_rmspe": fit.pre_rmspe, "post_rmspe": fit.post_rmspe,
        "weights": {s: float(w) for s, w in weights.items()},
        "n_donors_used": int((fit.weights >= 0.01).sum()),
        "ratio_test": ratio_p_value(fit, placebos),
        "filtered": filtered_p_values(fit, placebos, post, synth_cfg["rmspe_filters"]),
        "band": did.noise_interval(effect, placebo_effects(placebos, kept, post)),
        "band_states": len(kept),
        "median_placebo_pre_rmspe": float(pd.Series({s: f.pre_rmspe for s, f in placebos.items()}).median()),
    }


def run_analysis(panel: pd.DataFrame, cfg: dict[str, Any],
                 workers: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every estimate and check, from a validated panel. Returns (metrics, artifacts for figures)."""
    study, synth_cfg = cfg["study"], cfg["synth"]
    workers = synth_cfg.get("workers", 1) if workers is None else workers
    treated = study["treated"]
    wide = outcome_matrix(panel)
    donors = [s for s in wide.columns if s != treated]
    pre, post = split_years(wide.index, study["treatment_year"])
    timings: dict[str, float] = {}

    start = time.time()
    metrics: dict[str, Any] = {"study": {"treated": treated, "treatment_year": study["treatment_year"],
                                         "pre_years": [pre[0], pre[-1]], "post_years": [post[0], post[-1]],
                                         "n_donors": len(donors),
                                         "treated_pre_mean": float(wide.loc[pre, treated].mean()),
                                         "treated_post_mean": float(wide.loc[post, treated].mean()),
                                         "treated_last_pre": float(wide.loc[pre[-1], treated]),
                                         "treated_last": float(wide.loc[post[-1], treated]),
                                         "donor_pre_mean": float(wide.loc[pre, donors].mean(axis=1).mean()),
                                         "donor_post_mean": float(wide.loc[post, donors].mean(axis=1).mean())}}
    did_metrics, art = did_block(wide, panel, cfg, treated, donors, pre, post)
    metrics.update(did_metrics)
    timings["did"] = time.time() - start

    start = time.time()
    raw_table = predictor_matrix(panel, synth_cfg["predictors"], synth_cfg["outcome_lags"], pre[-1])
    table = standardize(raw_table)
    fit_cov = synthetic_control(wide, treated, donors, pre, "covariates", table, synth_cfg)
    placebos_cov = placebo_fits(wide, donors, pre, "covariates", table, synth_cfg, workers)
    fit_out = synthetic_control(wide, treated, donors, pre, "outcomes")
    placebos_out = placebo_fits(wide, donors, pre, "outcomes")
    metrics["synth"] = {"covariates": synth_block(fit_cov, placebos_cov, cfg, post),
                        "outcomes": synth_block(fit_out, placebos_out, cfg, post)}
    balance = predictor_balance(raw_table, fit_cov)
    metrics["synth"]["covariates"]["balance"] = {
        name: {k: float(v) for k, v in row.items()} for name, row in balance.iterrows()}
    timings["synthetic_control_and_placebos"] = time.time() - start

    start = time.time()
    loo = leave_one_out(wide, fit_cov, pre, table, synth_cfg, synth_cfg["leave_one_out_min_weight"], workers)
    loo_effects = {s: float(f.gap.loc[post].mean()) for s, f in loo.items()}
    metrics["leave_one_out"] = {"effects": loo_effects, "pre_rmspe": {s: f.pre_rmspe for s, f in loo.items()},
                                "min": min(loo_effects.values()), "max": max(loo_effects.values())}

    early = synth_cfg["early"]
    fake = early["in_time_placebo_year"]
    fake_pre = [y for y in pre if y < fake]
    fake_post = [y for y in pre if y >= fake]
    early_table = standardize(predictor_matrix(panel, early["predictors"],
                                               early["outcome_lags"] + [fake_pre[-1]], fake_pre[-1]))
    fit_fake = synthetic_control(wide.loc[pre], treated, donors, fake_pre, "covariates", early_table, synth_cfg)
    metrics["in_time_placebo"] = {
        "fake_year": fake, "pre_rmspe": fit_fake.pre_rmspe, "post_rmspe": fit_fake.post_rmspe,
        "ratio": fit_fake.ratio, "avg_gap": float(fit_fake.gap.loc[fake_post].mean()),
        "avg_gap_pct": float(fit_fake.gap.loc[fake_post].sum() / fit_fake.synthetic.loc[fake_post].sum()),
        "years": [fake_post[0], fake_post[-1]],
    }
    timings["robustness"] = time.time() - start

    start = time.time()
    holdout = holdout_comparison(panel, wide, cfg, workers)
    per_state = holdout.pop("per_state")
    holdout["worst_states"] = {s: float(v) for s, v in per_state["synth_cov"].nlargest(3).items()}
    metrics["holdout"] = holdout
    timings["holdout_comparison"] = time.time() - start
    metrics["timings_seconds"] = {k: round(v, 1) for k, v in timings.items()}

    art.update({"wide": wide, "treated": treated, "donors": donors, "pre": pre, "post": post,
                "fit_cov": fit_cov, "fit_out": fit_out, "placebos_cov": placebos_cov, "loo": loo,
                "fit_fake": fit_fake, "holdout_per_state": per_state, "balance": balance})
    return metrics, art


def write_tables(metrics: dict[str, Any], art: dict[str, Any], results: Any) -> None:
    """Small CSVs behind the figures, so the numbers can be checked without re-running."""
    wide, treated, donors = art["wide"], art["treated"], art["donors"]
    paths = pd.DataFrame({
        "actual": wide[treated], "donor_mean": wide[donors].mean(axis=1),
        "did_counterfactual": art["did_counterfactual"], "trend_counterfactual": art["trend_counterfactual"],
        "synthetic_covariates": art["fit_cov"].synthetic, "synthetic_outcomes": art["fit_out"].synthetic,
    })
    paths.round(3).to_csv(results / "paths.csv")
    placebos = art["placebos_cov"]
    table = pd.DataFrame({
        "pre_rmspe": {s: f.pre_rmspe for s, f in placebos.items()},
        "post_rmspe": {s: f.post_rmspe for s, f in placebos.items()},
        "ratio": {s: f.ratio for s, f in placebos.items()},
        "avg_post_gap": {s: float(f.gap.loc[art["post"]].mean()) for s, f in placebos.items()},
    })
    fit = art["fit_cov"]
    table.loc[treated] = [fit.pre_rmspe, fit.post_rmspe, fit.ratio, float(fit.gap.loc[art["post"]].mean())]
    table.sort_values("ratio", ascending=False).round(3).to_csv(results / "placebo_states.csv",
                                                                index_label="state")
    art["holdout_per_state"].round(3).to_csv(results / "holdout_by_state.csv", index_label="state")


def stage_run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Estimate everything from the saved panel, write metrics, tables and figures."""
    from prop99.figures import make_figures

    panel = pd.read_csv(resolve(cfg["data"]["panel"]))
    validate_panel(panel, cfg)
    metrics, art = run_analysis(panel, cfg)
    results = resolve(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    summary_path = results / "data_summary.json"
    if summary_path.exists():
        metrics["data"] = json.loads(summary_path.read_text(encoding="utf-8"))
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_tables(metrics, art, results)
    make_figures(metrics, art, results)
    cov = metrics["synth"]["covariates"]
    print(f"run: synthetic control effect {cov['avg']:.1f} packs per person a year, "
          f"p = {cov['ratio_test']['p']:.3f}; timings {metrics['timings_seconds']}")
    return metrics


def stage_report(cfg: dict[str, Any]) -> None:
    """Render README.md and docs/index.html from results/metrics.json."""
    from prop99.report import render_all

    render_all(cfg)
    print("report: wrote README.md and docs/index.html")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    args = sys.argv[1:] if argv is None else argv
    stage = args[0] if args else "all"
    cfg = load_config()
    if stage in ("data", "all"):
        stage_data(cfg)
    if stage in ("run", "all"):
        stage_run(cfg)
    if stage in ("report", "all"):
        stage_report(cfg)
    if stage not in ("data", "run", "report", "all"):
        raise SystemExit(f"unknown stage {stage!r}; use data, run, report or all")


if __name__ == "__main__":
    main()
