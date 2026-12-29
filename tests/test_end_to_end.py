"""One small run of the whole study on a generated panel: estimates, figures, README and report page."""

import json
import shutil

from prop99.config import ROOT
from prop99.data import clean, covariate_coverage
from prop99.figures import make_figures
from prop99.pipeline import run_analysis, write_tables
from prop99.report import markdown_to_html, render_all, render_readme
from prop99.validate import validate_panel


def test_full_run_on_generated_panel(raw, cfg, tmp_path):
    panel, steps = clean(raw, cfg)
    summary = validate_panel(panel, cfg)
    summary.update({"cleaning": steps, "coverage": covariate_coverage(panel)})

    metrics, art = run_analysis(panel, cfg, workers=1)
    metrics["data"] = summary

    cov, out = metrics["synth"]["covariates"], metrics["synth"]["outcomes"]
    assert abs(out["avg"] - (-15.0)) < 1.5
    assert abs(cov["avg"] - (-15.0)) < 4.0
    assert out["ratio_test"]["rank"] == 1
    assert metrics["before_after"] < metrics["did"]["avg"]
    assert set(metrics["holdout"]["methods"]) >= {"last_value", "did", "trend", "synth_cov", "synth_out"}
    assert metrics["holdout"]["check_years"] == [1981, 1988]
    assert abs(metrics["in_time_placebo"]["avg_gap"]) < 5.0
    assert all(abs(v - (-15.0)) < 6.0 for v in metrics["leave_one_out"]["effects"].values())
    json.dumps(metrics)  # everything in metrics must be plain JSON

    results = tmp_path / "results"
    results.mkdir()
    (results / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    write_tables(metrics, art, results)
    figures = make_figures(metrics, art, results)
    assert len(figures) == 6 and all(p.stat().st_size > 5_000 for p in figures)

    shutil.copyfile(ROOT / "README.template.md", tmp_path / "README.template.md")
    written = render_all(cfg, root=tmp_path)
    readme = written["readme"].read_text(encoding="utf-8")
    page = written["html"].read_text(encoding="utf-8")
    assert "{{" not in readme and "metrics.json" in readme
    assert "## Limitations" in readme
    assert page.count("<figure>") == readme.count("](results/")
    assert all((tmp_path / "docs" / "figures" / p.name).exists() for p in figures)
    assert "<table>" in page and "mermaid" not in page and "## " not in page


def test_unknown_placeholder_is_an_error(raw, cfg):
    import pytest

    panel, steps = clean(raw, cfg)
    metrics, _ = run_analysis(panel, cfg, workers=1)
    metrics["data"] = {**validate_panel(panel, cfg), "cleaning": steps, "coverage": covariate_coverage(panel)}
    with pytest.raises(KeyError, match="NOT_A_KEY"):
        render_readme("value: {{NOT_A_KEY}}", metrics)


def test_markdown_subset_converts():
    source = "## Title\n\ntext with **bold** and `code`\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    page = markdown_to_html(source)
    assert "<h2>Title</h2>" in page and "<strong>bold</strong>" in page and "<code>code</code>" in page
    assert page.count("<li>") == 2 and "<td>2</td>" in page
