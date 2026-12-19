"""Tests for LEGO unit discipline linter."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
from binder.cli.checks.lego_units import lint_file, main


def _write_qmd(tmp_path: Path, rel: str, body: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _rules(issues):
    return {issue.rule for issue in issues}


def test_l019_blocks_m_as():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
x = latency.to(millisecond).m_as('ms')
```""",
        )
        issues = lint_file(qmd, root)
        assert "L019" in _rules(issues)
        assert any(i.severity == "error" for i in issues if i.rule == "L019")


def test_l004_carbon_thousand_division():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
carbon_tonnes = energy_kwh * grid_kg_co2_per_kwh / THOUSAND
```""",
        )
        issues = lint_file(qmd, root)
        assert "L004" in _rules(issues)


def test_l006_allowed_unit_label():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
mem_str = fmt_qty(mem, GiB, precision=0, commas=False, unit_label="GB")
```""",
        )
        issues = lint_file(qmd, root)
        assert "L006" not in _rules(issues)


def test_l006_disallowed_unit_label():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
mem_str = fmt_qty(mem, GiB, precision=0, commas=False, unit_label="gigabytes")
```""",
        )
        issues = lint_file(qmd, root)
        assert "L006" in _rules(issues)


def test_baseline_suppresses_known_warning():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rel = "books/vol1/foo/foo.qmd"
        qmd = _write_qmd(
            root,
            rel,
            """```{python}
mem_str = fmt_qty(mem, GiB, precision=0, commas=False, unit_label="gigabytes")
```""",
        )
        baseline = root / "baseline.json"
        baseline.write_text(
            json.dumps(
                [
                    {
                        "rule": "L006",
                        "file": rel,
                        "line": 1,
                        "message": "Prefer domain formatter over unit_label=.",
                        "severity": "warning",
                    }
                ]
            ),
            encoding="utf-8",
        )
        rc = main(
            [
                str(qmd.relative_to(root)),
                "--baseline",
                str(baseline),
                "--fail-on",
                "warning",
            ]
        )
        assert rc == 0


def test_l014_closed_name_uses_fmt():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
class X:
    energy_kwh_str = fmt(1.0, precision=0)
    label_str = fmt(1.0, precision=0)
```""",
        )
        issues = lint_file(qmd, root)
        l014 = [i for i in issues if i.rule == "L014"]
        assert len(l014) == 1
        assert "energy_kwh_str" in l014[0].message
        assert not any("label_str" in i.message for i in l014)


def test_l011_rate_dimension_loss():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
ef_str = fmt_qty((peak.to(TFLOPs/second).magnitude/tdp.to(watt).magnitude) * TFLOP / second, TFLOP / second)
```""",
        )
        issues = lint_file(qmd, root)
        assert "L011" in _rules(issues)


def test_l011_allows_quantity_division():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
ef_str = fmt_qty(peak_flops / tdp, TFLOPs / second / watt, unit_label="TFLOP/s")
```""",
        )
        issues = lint_file(qmd, root)
        assert "L011" not in _rules(issues)


def test_l020_warns_on_domain_unit_in_fmt_qty():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qmd = _write_qmd(
            root,
            "books/vol1/foo/foo.qmd",
            """```{python}
bw_str = fmt_qty(bw, GB / second, precision=0)
f_str = fmt_qty(f, newton, precision=1)
m_str = fmt_qty(m, kilogram, precision=0)
w_str = fmt_qty(w, radian / second, precision=1)
```""",
        )
        issues = lint_file(qmd, root)
        assert "L020" in _rules(issues)
        assert len([i for i in issues if i.rule == "L020"]) == 4
        assert all(i.severity == "warning" for i in issues if i.rule == "L020")


def test_full_book_lint_with_baseline():
    """Production corpus: warnings allowed only via baseline (Phase 8½-A)."""
    from binder.cli.core.project_config import resolve_baseline_path

    baseline = resolve_baseline_path(ROOT, "lego_units_baseline.json")
    assert baseline.exists(), "lego_units_baseline.json required after 8½-A3"
    rc = main(["--fail-on", "warning", "--baseline", str(baseline)])
    assert rc == 0
