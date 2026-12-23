"""Chapter code is run once and again only when the code or its data changes."""

from __future__ import annotations

from pathlib import Path

from binder.cli.core.cell_runner import first_failure


def test_cell_runner_cache_invalidation_and_plt_close(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("BINDER_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)

    marker = tmp_path / "exec_count.txt"
    qmd = tmp_path / "chapter.qmd"
    data_csv = tmp_path / "data" / "vals.csv"
    data_csv.parent.mkdir(parents=True)
    data_csv.write_text("a\n1\n", encoding="utf-8")

    def write_chapter(prose: str, body: str) -> None:
        qmd.write_text(
            f"# Chapter\n\n{prose}\n\n"
            "```{python}\n"
            f"{body}\n"
            "```\n",
            encoding="utf-8",
        )

    plot_body = (
        "import matplotlib.pyplot as plt\n"
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1 if p.exists() else 1))\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2], [3, 4])\n"
    )
    write_chapter("Initial prose.", plot_body)

    # 1. Cold run executes once, closes all matplotlib figures, and caches clean run.
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "1"
    import matplotlib.pyplot as plt
    assert plt.get_fignums() == []
    assert (cache_dir / "code_exec_v1.json").is_file()

    # 2. Prose-only edit hits cache without executing Python cells.
    write_chapter("Edited prose paragraph with extra words.", plot_body)
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "1"

    # 3. Editing chapter data/*.csv invalidates cache and re-executes.
    data_csv.write_text("a\n2\n", encoding="utf-8")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "2"

    # 4. Editing cell code invalidates cache and re-executes.
    write_chapter("Edited prose paragraph with extra words.", plot_body + "\nx = 99")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "3"

    # 5. BINDER_NO_CACHE=1 forces execution even when cached.
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    assert first_failure(qmd, qmd.read_text()) is None
    assert marker.read_text() == "4"
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)

    # 6. Failing chapter is never cached and always re-executes.
    fail_body = (
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1))\n"
        "raise RuntimeError('intentional failure')\n"
    )
    write_chapter("Broken chapter.", fail_body)
    for _ in range(2):
        assert "intentional failure" in first_failure(qmd, qmd.read_text()).message
    assert marker.read_text() == "6"
