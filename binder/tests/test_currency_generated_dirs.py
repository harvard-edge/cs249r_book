"""The currency check must not scan render caches left by a local build."""

from pathlib import Path

from binder.cli.checks.currency_style import iter_target_files


def test_render_caches_are_not_scanned(tmp_path: Path) -> None:
    chapter = tmp_path / "vol1" / "01_intro" / "01_intro.qmd"
    chapter.parent.mkdir(parents=True)
    chapter.write_text("Costs are $5.\n", encoding="utf-8")

    cache = tmp_path / ".quarto" / "idx" / "vol1" / "01_intro.qmd.json"
    cache.parent.mkdir(parents=True)
    cache.write_text('{"markdown": "5 USD"}\n', encoding="utf-8")

    figures = tmp_path / "vol1" / "01_intro" / "01_intro_files" / "note.qmd"
    figures.parent.mkdir(parents=True)
    figures.write_text("5 USD\n", encoding="utf-8")

    found = {p.relative_to(tmp_path).as_posix() for p in iter_target_files([tmp_path])}

    assert "vol1/01_intro/01_intro.qmd" in found
    assert not any(part.startswith(".quarto") for part in found)
    assert not any("_files/" in part for part in found)


def test_book_config_and_epoch_manifest_are_not_scanned(tmp_path: Path) -> None:
    books_root = tmp_path / "books"
    chapter = books_root / "vol2" / "15_sustainable_ai" / "15_sustainable_ai.qmd"
    chapter.parent.mkdir(parents=True)
    chapter.write_text("Costs are $5.\n", encoding="utf-8")

    baseline = books_root / "config" / "binder" / "baselines" / "example.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text('{"note": "100 USD"}\n', encoding="utf-8")

    epoch_manifest = (
        books_root / "vol2" / "15_sustainable_ai" / "data" / "epoch_sustainability_manifest.json"
    )
    epoch_manifest.parent.mkdir(parents=True)
    epoch_manifest.write_text('{"currency": "USD"}\n', encoding="utf-8")

    found_from_dir = {
        p.relative_to(books_root).as_posix() for p in iter_target_files([books_root])
    }
    assert "vol2/15_sustainable_ai/15_sustainable_ai.qmd" in found_from_dir
    assert "config/binder/baselines/example.json" not in found_from_dir
    assert "vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json" not in found_from_dir

    # Direct file-level invocation must also skip non-reader metadata JSONs.
    assert iter_target_files([baseline, epoch_manifest]) == []
