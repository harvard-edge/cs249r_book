"""`binder layout collisions`, and choosing the chapters that a scan reads."""

from binder.cli.layout import collisions, source_map


def test_chapter_filter_matches_title_slug_and_substring():
    assert source_map.matches_chapter("Inference at Scale", ["Inference at Scale"])
    assert source_map.matches_chapter("Inference at Scale", ["inference-at-scale"])
    assert source_map.matches_chapter("Distributed Training Systems", ["training"])
    assert not source_map.matches_chapter("Inference at Scale", ["Model Training"])


def test_collision_csv_is_machine_readable(capsys):
    finding = collisions.CollisionFinding(
        sheet=74,
        label="66",
        chapter="Inference at Scale",
        band="footer",
        y=688.4,
        snippet="Bursts starve shared KV cache.",
    )

    collisions.write_csv([finding])

    out = capsys.readouterr().out
    assert "chapter,sheet,label,band,y,snippet" in out
    assert "Inference at Scale,74,66,footer,688.4" in out
