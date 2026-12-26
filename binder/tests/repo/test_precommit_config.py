"""The hooks in ``.pre-commit-config.yaml``: which there are, and which files start them."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_which_hooks_there_are_and_the_files_that_start_them() -> None:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks_by_id = {}
    for repo in cfg["repos"]:
        for hook in repo["hooks"]:
            hooks_by_id.setdefault(hook["id"], hook)

    # Consolidated format hook replaces the individual book-format-* hooks
    assert "book-format-all" in hooks_by_id
    fmt = hooks_by_id["book-format-all"]
    assert fmt["entry"] == "./binder/binder format pre-commit"
    assert fmt["pass_filenames"] is True
    assert not fmt.get("require_serial", False)
    for retired_fmt in (
        "book-format-python",
        "book-format-blanks",
        "book-format-lists",
        "book-format-percent-tables",
        "book-format-mitpress-terms",
        "book-format-tables-prettify",
    ):
        assert retired_fmt not in hooks_by_id

    # Consolidated check hook replaces absorbed book-check-* hooks
    assert "book-check-all" in hooks_by_id
    chk = hooks_by_id["book-check-all"]
    assert chk["entry"] == "./binder/binder check pre-commit"
    assert chk["pass_filenames"] is True
    assert chk["require_serial"] is True
    chk_re = re.compile(chk["files"])
    for sample in (
        "books/vol1/01_introduction/01_introduction.qmd",
        "books/vol1/01_introduction/01_introduction_concepts.yml",
        "books/vol1/01_introduction/data/metrics.csv",
        "books/datapackage.json",
        "books/config/binder/binder.yaml",
        "books/config/binder/rules/abbreviations.yaml",
        "books/config/binder/rules/concept_terms.yaml",
        "books/config/binder/rules/heading_rules.yaml",
        "books/config/binder/rules/footnote_allowlist.yaml",
        "books/config/binder/rules/index_allowlist.yaml",
        "books/config/binder/rules/mitpress_terms.yaml",
        "books/config/binder/rules/prose_rules.yaml",
        "books/config/binder/rules/terms.yaml",
        "books/config/binder/rules/unit_allowlist.yaml",
        "books/config/binder/baselines/captions_baseline.json",
        "books/config/binder/baselines/accepted_fps.json",
        "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json",
        "books/_extensions/mlsysbook-ext/figure-explore/figure-registry.json",
        "binder/topics/math/currency.py",
        "binder/topics/datasets/header.py",
        "binder/tools/scripts/compile_figure_explore.py",
    ):
        assert chk_re.search(sample), f"book-check-all files regex missed {sample}"
    assert not chk_re.search("books/config/binder/rules/spelling_allowlist.yaml")
    cli_re = re.compile(hooks_by_id["book-check-cli-contract"]["files"])
    assert cli_re.search("books/config/binder/rules/spelling_allowlist.yaml")
    # Raster & SVG images stay out of book-check-all so --all-files stays in 1 xargs batch
    for img_sample in (
        "books/vol1/01_introduction/images/diagram.svg",
        "books/vol1/01_introduction/images/photo.png",
        "books/vol1/01_introduction/images/photo.jpg",
    ):
        assert not chk_re.search(img_sample), f"book-check-all should not match image {img_sample}"

    # Dedicated book-check-images hook handles formats + svg-xml
    assert "book-check-images" in hooks_by_id
    img_hook = hooks_by_id["book-check-images"]
    assert img_hook["entry"] == "./binder/binder check images --scope formats --scope svg-xml"
    assert img_hook["pass_filenames"] is False
    img_re = re.compile(img_hook["files"])
    for img_sample in (
        "books/vol1/01_introduction/images/diagram.svg",
        "books/vol1/01_introduction/images/photo.png",
        "books/vol1/01_introduction/images/photo.jpg",
        "books/vol1/01_introduction/images/photo.webp",
    ):
        assert img_re.search(img_sample), f"book-check-images missed {img_sample}"

    # Bib baselines trigger book-check-bib
    bib_re = re.compile(hooks_by_id["book-check-bib"]["files"])
    assert bib_re.search("books/config/binder/baselines/bib_lint_baseline.json")
    assert bib_re.search("books/config/binder/baselines/bib_lint_style_baseline.json")

    # No retired hook names left in .pre-commit-config.yaml comments
    raw_cfg_text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "book-check-refs" not in raw_cfg_text
    assert "book-check-sources" not in raw_cfg_text

    # Taxonomy hook updated for standalone taxonomy CLI + --files fast path
    tax = hooks_by_id["taxonomy-check"]
    assert tax["entry"] == "./taxonomy/taxonomy check --files"
    assert tax["pass_filenames"] is True
    assert tax["require_serial"] is True

    # Registry gates narrowed off normal chapter QMDs while keeping appendices/mlsysim/labs/CSVs
    reg = hooks_by_id["mlsysim-check-registry-gates"]
    reg_re = re.compile(reg["files"])
    assert not reg_re.search("books/vol1/01_introduction/01_introduction.qmd")
    assert reg_re.search("books/vol1/backmatter/appendix/assumptions.qmd")
    assert reg_re.search("mlsysim/mlsysim/core/defaults.py")
    assert reg_re.search("labs/example.py")
    assert reg_re.search("books/vol1/01_introduction/data/series.csv")
    assert reg_re.search("books/datapackage.json")

    # The hooks never change the content of a bibliography
    assert "bib-apply-mechanical" not in hooks_by_id
    for hook in (h for repo in cfg["repos"] for h in repo["hooks"] if h["id"] == "bibtex-tidy"):
        assert "--no-escape" in hook["args"] and "--remove-empty-fields" not in hook["args"]

    # 8 specialized hooks remain distinct
    for keep_id in (
        "book-check-bib",
        "book-check-bib-verify",
        "book-check-case-studies",
        "book-check-cli-contract",
        "book-check-images",
        "book-check-figure-print-scale-all",
        "book-check-units-physics",
        "book-check-epub",
        "slides-lecture-lists-current",
        "studysheets-contracts",
        "cross-surface-consistency",
    ):
        assert keep_id in hooks_by_id


def test_book_check_all_matched_files_fit_single_xargs_batch() -> None:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    chk = next(
        h
        for repo in cfg["repos"]
        for h in repo["hooks"]
        if h["id"] == "book-check-all"
    )
    chk_re = re.compile(chk["files"])
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    matched = [f for f in tracked if chk_re.search(f)]
    arg_bytes = sum(len(f.encode("utf-8")) + 1 for f in matched)
    # pre_commit.xargs caps POSIX argument length at 131,072 bytes (2**17)
    assert arg_bytes < 131_072, (
        f"book-check-all matches {len(matched)} files ({arg_bytes} bytes >= 131,072 xargs cap)"
    )
