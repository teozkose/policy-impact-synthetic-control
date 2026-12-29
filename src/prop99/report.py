"""Render README.md (from README.template.md) and docs/index.html from results/metrics.json,
so every number in the write-up comes from the last run."""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

from prop99.config import ROOT, resolve

ESTIMATORS = [
    ("before_after", "Before / after, California only (naive baseline)"),
    ("did", "Difference-in-differences (two-way fixed effects)"),
    ("trend", "DiD with California's own pre-period trend"),
    ("synth_cov", "Synthetic control, covariates + lagged sales"),
    ("synth_out", "Synthetic control, pre-period sales only"),
]
HOLDOUT = [
    ("last_value", "Last value carried forward (naive baseline)"),
    ("did", "Difference-in-differences"),
    ("trend", "DiD with the state's own trend"),
    ("synth_cov", "Synthetic control, covariates + lagged sales"),
    ("synth_out", "Synthetic control, pre-period sales only"),
]
PREDICTOR_LABELS = {"lnincome": "Log income per person", "retprice": "Retail price (cents per pack)",
                    "age15to24": "Share aged 15-24", "beer": "Beer (gallons per person)",
                    "cigsale": "Cigarette sales (packs per person)"}


def num(x: float, digits: int = 1) -> str:
    """Signed-safe fixed-point number with a real minus sign left as '-'."""
    return f"{x:.{digits}f}"


def pct(x: float, digits: int = 0) -> str:
    """0.239 -> '24%'."""
    return f"{100 * abs(x):.{digits}f}%"


def band(pair: list[float], digits: int = 1) -> str:
    """[-33.3, -4.1] -> '-33.3 to -4.1'."""
    return f"{pair[0]:.{digits}f} to {pair[1]:.{digits}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """Rows of strings -> a GitHub markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def estimator_rows(m: dict[str, Any]) -> list[list[str]]:
    """One row per estimator: average effect, share, 2000 effect, placebo band and p-value."""
    cov, out = m["synth"]["covariates"], m["synth"]["outcomes"]
    blocks = {"did": m["did"], "trend": m["trend"], "synth_cov": cov, "synth_out": out}
    p_values = {"did": m["did"]["p_placebo"], "trend": m["trend"]["p_placebo"],
                "synth_cov": cov["ratio_test"]["p"], "synth_out": out["ratio_test"]["p"]}
    rows = [[ESTIMATORS[0][1], num(m["before_after"]),
             pct(m["before_after"] / m["study"]["treated_pre_mean"]), "n/a", "n/a", "n/a"]]
    for key, label in ESTIMATORS[1:]:
        b = blocks[key]
        rows.append([label, f"**{num(b['avg'])}**" if key == "synth_cov" else num(b["avg"]), pct(b["avg_pct"]),
                     num(b["last"]), band(b["band"]), f"{p_values[key]:.3f}"])
    return rows


def holdout_rows(m: dict[str, Any]) -> list[list[str]]:
    methods = m["holdout"]["methods"]
    return [[label, num(methods[k]["mean"]), band(methods[k]["ci"]), num(methods[k]["median"]),
             num(methods[k]["treated"])] for k, label in HOLDOUT]


def balance_rows(m: dict[str, Any]) -> list[list[str]]:
    rows = []
    for name, r in m["synth"]["covariates"]["balance"].items():
        col, years = name.split(" ")
        digits = 3 if col in ("age15to24", "lnincome") else 1
        rows.append([f"{PREDICTOR_LABELS[col]}, {years}", num(r["treated"], digits), num(r["synthetic"], digits),
                     num(r["donor_mean"], digits)])
    return rows


def period_rows(m: dict[str, Any]) -> list[list[str]]:
    cov, out, d = m["synth"]["covariates"], m["synth"]["outcomes"], m["did"]
    return [[period, f"{num(cov['periods'][period]['avg'])} ({pct(cov['periods'][period]['pct'])})",
             f"{num(out['periods'][period]['avg'])} ({pct(out['periods'][period]['pct'])})",
             f"{num(d['periods'][period]['avg'])} ({pct(d['periods'][period]['pct'])})"]
            for period in cov["periods"]]


def cleaning_rows(m: dict[str, Any]) -> list[list[str]]:
    return [[s["step"] + (f" ({s['detail']})" if s.get("detail") else ""), f"{s['rows']:,}", f"{s['changed']:,}"]
            for s in m["data"]["cleaning"]]


def coverage_rows(m: dict[str, Any]) -> list[list[str]]:
    labels = {"lnincome": "lnincome", "beer": "beer", "age15to24": "age15to24", "retprice": "retprice"}
    return [[f"`{labels[k]}`", f"{c['missing']:,} ({pct(c['missing_share'])})",
             f"{c['first_full_year']}-{c['last_full_year']}"] for k, c in m["data"]["coverage"].items()]


def build_values(m: dict[str, Any]) -> dict[str, str]:
    """Every placeholder in README.template.md, as display strings."""
    study, cov, out = m["study"], m["synth"]["covariates"], m["synth"]["outcomes"]
    did, trend, hold, loo, fake = m["did"], m["trend"], m["holdout"], m["leave_one_out"], m["in_time_placebo"]
    test = cov["ratio_test"]
    filt = cov["filtered"]
    diff = hold["methods"]["synth_cov_minus_did"]
    top = list(cov["weights"].items())
    worst = list(hold["worst_states"].items())
    hardest = list(cov["worst_fitted"].items())
    importance = max(cov["balance"].items(), key=lambda kv: kv[1]["importance"])
    return {
        "ROWS": f"{m['data']['rows']:,}", "STATES": str(m["data"]["states"]), "DONORS": str(study["n_donors"]),
        "YEARS": f"{m['data']['first_year']}-{m['data']['last_year']}",
        "CA_PRE": num(study["treated_pre_mean"]), "CA_POST": num(study["treated_post_mean"]),
        "CA_1988": num(study["treated_last_pre"]), "CA_2000": num(study["treated_last"]),
        "DONOR_PRE": num(study["donor_pre_mean"]), "DONOR_POST": num(study["donor_post_mean"]),
        "BA": num(m["before_after"]), "BA_ABS": num(abs(m["before_after"])),
        "SLOPE_ABS": num(abs(m["pre_trend"]["slope"]), 2),
        "BA_PCT": pct(m["before_after"] / study["treated_pre_mean"]),
        "DID": num(did["avg"]), "DID_PCT": pct(did["avg_pct"]), "DID_BAND": band(did["band"]),
        "DID_P": f"{did['p_placebo']:.2f}", "DID_CI": band(did["twfe"]["ci_cluster"]),
        "DID_SE": num(did["twfe"]["se_cluster"]),
        "SLOPE": num(m["pre_trend"]["slope"], 2), "DRIFT": num(abs(m["pre_trend"]["drift_over_pre_period"])),
        "SLOPE_P": f"{m['pre_trend']['p_placebo']:.2f}",
        "TREND": num(trend["avg"]), "TREND_PCT": pct(trend["avg_pct"]), "TREND_P": f"{trend['p_placebo']:.2f}",
        "TREND_BAND": band(trend["band"]),
        "SC": num(abs(cov["avg"])), "SC_SIGNED": num(cov["avg"]), "SC_PCT": pct(cov["avg_pct"]),
        "SC_LAST": num(abs(cov["last"])), "SC_LAST_PCT": pct(cov["last_pct"]), "SC_BAND": band(cov["band"]),
        "SC_BAND_STATES": str(cov["band_states"]), "SC_CUM": f"{abs(cov['cumulative']):.0f}",
        "SC_PRE": num(cov["pre_rmspe"], 2), "SC_POST": num(cov["post_rmspe"]), "SC_RATIO": num(test["ratio"]),
        "SC_RANK": str(test["rank"]), "SC_N": str(test["n"]), "SC_P": f"{test['p']:.3f}",
        "SC_NEXT": num(test["next_highest"]), "SC_NEXT_STATE": test["next_highest_state"],
        "SC_SYNTH_2000": num(study["treated_last"] - cov["last"]),
        "MEDIAN_PLACEBO_PRE": num(cov["median_placebo_pre_rmspe"], 2),
        "N_DONORS_USED": str(cov["n_donors_used"]),
        "GAP_1988_MEAN": num(cov["balance"]["cigsale 1988"]["donor_mean"] - study["treated_last_pre"]),
        "GAP_1988_SYNTH": num(cov["balance"]["cigsale 1988"]["synthetic"] - study["treated_last_pre"]),
        "WEIGHTS": ", ".join(f"{s} {pct(w)}" for s, w in top if w >= 0.01),
        "WEIGHTS_OUT": ", ".join(f"{s} {pct(w)}" for s, w in out["weights"].items() if w >= 0.01),
        "FILTER_SUMMARY": "; ".join(f"within {k}x: {v['kept']} states kept, p = {v['p']:.3f}"
                                    for k, v in filt.items()),
        "TOP_PREDICTOR": f"{PREDICTOR_LABELS[importance[0].split(' ')[0]].lower()} in {importance[0].split(' ')[1]}",
        "TOP_IMPORTANCE": pct(importance[1]["importance"]),
        "HARDEST": ", ".join(f"{s} ({num(v)})" for s, v in hardest),
        "OUT": num(out["avg"]), "OUT_PCT": pct(out["avg_pct"]), "OUT_PRE": num(out["pre_rmspe"], 2),
        "OUT_P": f"{out['ratio_test']['p']:.3f}", "OUT_RANK": str(out["ratio_test"]["rank"]),
        "OUT_FILTER_P": f"{out['filtered']['2']['p']:.3f}", "OUT_FILTER_KEPT": str(out["filtered"]["2"]["kept"]),
        "LOO_MIN": num(loo["max"]), "LOO_MAX": num(loo["min"]), "LOO_N": str(len(loo["effects"])),
        "FAKE_YEAR": str(fake["fake_year"]), "FAKE_GAP": num(fake["avg_gap"]), "FAKE_PCT": pct(fake["avg_gap_pct"], 1),
        "FAKE_RATIO": num(fake["ratio"]), "FAKE_YEARS": f"{fake['years'][0]}-{fake['years'][1]}",
        "FAKE_SHARE": pct(fake["avg_gap"] / cov["avg"]),
        "HOLD_FIT": f"{hold['fit_years'][0]}-{hold['fit_years'][1]}",
        "HOLD_CHECK": f"{hold['check_years'][0]}-{hold['check_years'][1]}",
        "HOLD_SC": num(hold["methods"]["synth_cov"]["mean"]), "HOLD_DID": num(hold["methods"]["did"]["mean"]),
        "HOLD_NAIVE": num(hold["methods"]["last_value"]["mean"]),
        "HOLD_DIFF": num(abs(diff["mean"])), "HOLD_DIFF_CI": band(diff["ci"]),
        "HOLD_SHARE": pct(diff["share_states_better"]),
        "HOLD_WORST": ", ".join(f"{s} ({num(v)})" for s, v in worst),
        "HOLD_CA": num(hold["methods"]["synth_cov"]["treated"]),
        "RUNTIME": f"{sum(m['timings_seconds'].values()):.0f}",
        "ESTIMATOR_TABLE": md_table(["Estimator", "Average effect 1989-2000 (packs per person a year)",
                                     "Share of the no-tax level", "Effect in 2000", "90% placebo band",
                                     "Placebo p-value"], estimator_rows(m)),
        "HOLDOUT_TABLE": md_table(["Method", "Mean RMSPE (packs)", "95% CI", "Median", "California"],
                                  holdout_rows(m)),
        "BALANCE_TABLE": md_table(["Predictor", "California", "Synthetic California",
                                   f"Average of {study['n_donors']} states"], balance_rows(m)),
        "PERIOD_TABLE": md_table(["Period", "Synthetic control (covariates)", "Synthetic control (sales only)",
                                  "Difference-in-differences"], period_rows(m)),
        "CLEANING_TABLE": md_table(["Step", "Rows after", "Rows or values changed"], cleaning_rows(m)),
        "COVERAGE_TABLE": md_table(["Column", "Missing values", "Years with every state"], coverage_rows(m)),
    }


def render_readme(template: str, metrics: dict[str, Any]) -> str:
    """Fill every {{KEY}} in the template. Unknown keys raise, so a typo cannot ship."""
    values = build_values(metrics)

    def fill(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"README.template.md uses unknown placeholder {key}")
        return values[key]

    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", fill, template)


def _inline(text: str) -> str:
    """Bold, code, links and images inside one line of markdown."""
    text = html.escape(text, quote=False)
    text = re.sub(r"!\[([^\]]*)\]\(results/([^)]+)\)",
                  r'<figure><img src="figures/\2" alt="\1"><figcaption>\1</figcaption></figure>', text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def markdown_to_html(markdown: str) -> str:
    """Convert the subset of markdown the README uses: headings, paragraphs, lists, tables, images."""
    out: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{_inline(line.lstrip('# '))}</h{level}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            head, body = rows[0], rows[2:]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            rendered = _inline(line)
            out.append(rendered if rendered.startswith("<figure>") else f"<p>{rendered}</p>")
        i += 1
    return "\n".join(out)


def report_body(readme: str) -> str:
    """The README without the parts that only make sense on the repository page."""
    readme = re.sub(r"^\[!\[CI\].*?\n\n", "", readme, flags=re.S | re.M)
    for heading in ("Reproduce", "Project structure"):
        readme = re.sub(rf"^## {heading}\n.*?(?=^## |\Z)", "", readme, flags=re.S | re.M)
    return readme


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ font: 16px/1.6 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #1c1c1c; margin: 0;
         background: #fafafa; }}
  main {{ max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; background: #fff; }}
  h1 {{ font-size: 1.9em; line-height: 1.2; margin-top: 0; }}
  h2 {{ margin-top: 2em; padding-bottom: 6px; border-bottom: 2px solid #1f4e79; color: #1f4e79; }}
  h3 {{ margin-top: 1.6em; }}
  table {{ border-collapse: collapse; margin: 1em 0; font-size: 0.92em; display: block; overflow-x: auto; }}
  th, td {{ border: 1px solid #d8d8d8; padding: 6px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #eef3f8; }}
  figure {{ margin: 1.4em 0; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #e3e3e3; }}
  figcaption {{ font-size: 0.85em; color: #555; margin-top: 4px; }}
  code {{ background: #f1f1f1; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }}
  a {{ color: #1f4e79; }}
</style>
</head>
<body>
<main>
{body}
<p><a href="{repo}">Code and full instructions on GitHub</a></p>
</main>
</body>
</html>
"""


def render_html(readme: str, repo_url: str) -> str:
    """One self-contained page built from the rendered README."""
    title = readme.splitlines()[0].lstrip("# ").strip()
    return PAGE.format(title=html.escape(title), body=markdown_to_html(report_body(readme)), repo=repo_url)


def render_all(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, Path]:
    """Write README.md and docs/index.html, and copy the figures the page shows into docs/figures."""
    results = resolve(cfg["paths"]["results"], root)
    docs = resolve(cfg["paths"]["docs"], root)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    readme = render_readme((root / "README.template.md").read_text(encoding="utf-8"), metrics)
    (root / "README.md").write_text(readme, encoding="utf-8")
    figures = docs / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name in re.findall(r"\]\(results/([^)]+\.png)\)", readme):
        shutil.copyfile(results / name, figures / name)
    repo_url = re.search(r"https://github\.com/[\w.-]+/[\w.-]+(?=/actions)", readme)
    page = render_html(readme, repo_url.group(0) if repo_url else "#")
    (docs / "index.html").write_text(page, encoding="utf-8")
    return {"readme": root / "README.md", "html": docs / "index.html"}
