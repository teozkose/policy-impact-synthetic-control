"""Figures for the README and the report page. Each function draws one PNG from the run's artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BLUE, ORANGE, GREY, GREEN, RED = "#1f4e79", "#d9822b", "#b5b5b5", "#3a7d44", "#b03a2e"
ESTIMATOR_LABELS = {
    "before_after": "Before / after (California only)",
    "did": "Difference-in-differences",
    "trend": "DiD with California's own trend",
    "synth_cov": "Synthetic control (covariates)",
    "synth_out": "Synthetic control (outcomes only)",
}


def _style(ax: Any, title: str, ylabel: str, xlabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _policy_line(ax: Any, year: int, label: str = "Tax takes effect") -> None:
    ax.axvline(year - 0.5, color="black", lw=0.9, ls=":")
    ax.text(year - 0.3, ax.get_ylim()[1], label, fontsize=8, va="top")


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_trends(metrics: dict[str, Any], art: dict[str, Any], path: Path) -> None:
    """California against the donor average and its synthetic control."""
    wide, treated, donors, fit = art["wide"], art["treated"], art["donors"], art["fit_cov"]
    year = metrics["study"]["treatment_year"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(wide.index, wide[donors].mean(axis=1), color=GREY, lw=2, label=f"Average of {len(donors)} other states")
    ax.plot(wide.index, fit.synthetic, color=ORANGE, lw=2, ls="--", label=f"Synthetic {treated}")
    ax.plot(wide.index, wide[treated], color=BLUE, lw=2.4, label=treated)
    _style(ax, "Cigarette sales per person: California, its synthetic control and the other states",
           "Packs per person per year")
    _policy_line(ax, year)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, path)


def plot_event_study(metrics: dict[str, Any], art: dict[str, Any], path: Path) -> None:
    """Event-study gaps with the range seen for untreated states."""
    event, placebos = art["event"], art["event_placebos"]
    year = metrics["study"]["treatment_year"]
    low, high = placebos.quantile(0.05, axis=1), placebos.quantile(0.95, axis=1)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.fill_between(event.index, low, high, color=GREY, alpha=0.45, label="5th-95th percentile, untreated states")
    ax.axhline(0, color="black", lw=0.8)
    ax.plot(event.index, event, color=BLUE, lw=2.2, marker="o", ms=3.5, label="California")
    slope = metrics["pre_trend"]["slope"]
    _style(ax, f"Event study: California was already drifting {slope:+.1f} packs a year before the tax",
           f"Gap to other states, relative to {metrics['study']['pre_years'][1]} (packs)")
    _policy_line(ax, year)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, path)


def plot_placebo_gaps(metrics: dict[str, Any], art: dict[str, Any], path: Path, k: float = 5) -> None:
    """California's gap against the gaps of every well-fitted placebo state."""
    fit, placebos = art["fit_cov"], art["placebos_cov"]
    year = metrics["study"]["treatment_year"]
    kept = [s for s, f in placebos.items() if f.pre_rmspe <= k * fit.pre_rmspe]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, state in enumerate(kept):
        ax.plot(placebos[state].gap.index, placebos[state].gap, color=GREY, lw=0.9,
                label=f"{len(kept)} placebo states" if i == 0 else None)
    ax.axhline(0, color="black", lw=0.8)
    ax.plot(fit.gap.index, fit.gap, color=BLUE, lw=2.4, label="California")
    _style(ax, f"Actual minus synthetic: California against placebo states (pre-period fit within {k:g}x)",
           "Gap in packs per person")
    _policy_line(ax, year)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, path)


def plot_rmspe_ratios(metrics: dict[str, Any], art: dict[str, Any], path: Path) -> None:
    """Post/pre RMSPE ratio for every state, largest first."""
    fit, placebos = art["fit_cov"], art["placebos_cov"]
    ratios = pd.Series({s: f.ratio for s, f in placebos.items()})
    ratios[art["treated"]] = fit.ratio
    ratios = ratios.sort_values()
    colors = [BLUE if s == art["treated"] else GREY for s in ratios.index]
    fig, ax = plt.subplots(figsize=(7.5, 8))
    ax.barh(ratios.index, ratios.to_numpy(), color=colors)
    test = metrics["synth"]["covariates"]["ratio_test"]
    _style(ax, f"How much the gap grows after 1988: California ranks {test['rank']} of {test['n']} "
               f"(p = {test['p']:.3f})", "", "Post-period RMSPE / pre-period RMSPE")
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", alpha=0)
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, path)


def plot_robustness(metrics: dict[str, Any], art: dict[str, Any], path: Path) -> None:
    """Leave-one-out synthetic controls and the in-time placebo, side by side."""
    wide, treated, fit, fake = art["wide"], art["treated"], art["fit_cov"], art["fit_fake"]
    year = metrics["study"]["treatment_year"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for i, (_state, loo_fit) in enumerate(art["loo"].items()):
        ax.plot(loo_fit.synthetic.index, loo_fit.synthetic, color=GREY, lw=1.2,
                label="Synthetic, one donor removed" if i == 0 else None)
    ax.plot(wide.index, fit.synthetic, color=ORANGE, lw=2, ls="--", label="Synthetic California")
    ax.plot(wide.index, wide[treated], color=BLUE, lw=2.4, label="California")
    _style(ax, "Leave one donor out", "Packs per person per year")
    _policy_line(ax, year)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax = axes[1]
    fake_year = metrics["in_time_placebo"]["fake_year"]
    ax.plot(fake.synthetic.index, fake.synthetic, color=ORANGE, lw=2, ls="--",
            label=f"Synthetic fitted on {fake.synthetic.index[0]}-{fake_year - 1} only")
    ax.plot(fake.synthetic.index, wide.loc[fake.synthetic.index, treated], color=BLUE, lw=2.4, label="California")
    _style(ax, f"In-time placebo: a fake tax in {fake_year}", "Packs per person per year")
    _policy_line(ax, fake_year, "Fake start")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, path)


def plot_estimates(metrics: dict[str, Any], art: dict[str, Any], path: Path) -> None:
    """Average effect by estimator with placebo noise bands, next to each method's hold-out error."""
    rows = [("before_after", metrics["before_after"], None),
            ("did", metrics["did"]["avg"], metrics["did"]["band"]),
            ("trend", metrics["trend"]["avg"], metrics["trend"]["band"]),
            ("synth_cov", metrics["synth"]["covariates"]["avg"], metrics["synth"]["covariates"]["band"]),
            ("synth_out", metrics["synth"]["outcomes"]["avg"], metrics["synth"]["outcomes"]["band"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ys = np.arange(len(rows))[::-1]
    for y, (key, effect, band) in zip(ys, rows, strict=True):
        color = BLUE if key.startswith("synth") else (RED if key == "before_after" else GREEN)
        if band:
            ax.plot(band, [y, y], color=color, lw=2.5, alpha=0.6)
        ax.plot(effect, y, "o", color=color, ms=8)
        ax.text(effect, y - 0.36, f"{effect:.1f}", ha="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(ys, [ESTIMATOR_LABELS[k] for k, _, _ in rows])
    ax.set_ylim(-0.7, len(rows) - 0.5)
    _style(ax, "Average effect on sales, 1989-2000", "", "Packs per person per year (line: 90% placebo noise band)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", alpha=0)

    ax = axes[1]
    hold = metrics["holdout"]["methods"]
    keys = ["last_value", "did", "trend", "synth_cov", "synth_out"]
    labels = ["Last value\ncarried on", "DiD", "DiD +\nown trend", "Synthetic\n(covariates)", "Synthetic\n(outcomes)"]
    means = [hold[k]["mean"] for k in keys]
    errs = [[m - hold[k]["ci"][0] for m, k in zip(means, keys, strict=True)],
            [hold[k]["ci"][1] - m for m, k in zip(means, keys, strict=True)]]
    ax.bar(labels, means, yerr=errs, capsize=4, color=[GREY, GREEN, GREEN, BLUE, BLUE])
    check = metrics["holdout"]["check_years"]
    ax.set_title(f"Error predicting {check[0]}-{check[1]} from earlier years", loc="left", fontsize=11,
                 fontweight="bold")
    ax.set_ylabel(f"Mean RMSPE in packs, {metrics['holdout']['n_states']} states (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)
    _save(fig, path)


def make_figures(metrics: dict[str, Any], art: dict[str, Any], results: Path) -> list[Path]:
    """Draw every figure into `results` and return the paths."""
    results = Path(results)
    jobs = {"trends": plot_trends, "event_study": plot_event_study, "placebo_gaps": plot_placebo_gaps,
            "rmspe_ratios": plot_rmspe_ratios, "robustness": plot_robustness, "estimates": plot_estimates}
    paths = []
    for name, draw in jobs.items():
        path = results / f"{name}.png"
        draw(metrics, art, path)
        paths.append(path)
    return paths
