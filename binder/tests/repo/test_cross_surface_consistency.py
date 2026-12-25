"""Cross-surface theme-color parity and canonical chapter-ordering alignment.

Enforces that `books/`, `studysheets/`, `slides/`, `instructors/`, and `shared/`
stay locked to one canonical source of truth:

1. Volume theme tokens (`shared/config/volume-themes.yml`) match print/TeX
   surfaces (`books/volN/tex/theme-colors.tex`, `studysheets/studysheet.cls`,
   `studysheets/build.py`, `slides/assets/beamerthememlsys.sty`,
   `slides/assets/kit/make_kit.py`) and web/EPUB surfaces
   (`shared/styles/_brand.scss`, mirrored `_theme-*.scss` files,
   `books/config/_quarto-html-volN.yml`, `books/volN/styles/epub.css`).
2. `slides/assets/beamerthememlsys.sty` stays standalone-safe for `pdflatex`
   inside `slides/volN/<deck>/` (no `../../../` parent escapes above `slides/`).
3. Canonical chapter ordering and directory slugs (`books/config/_quarto-pdf-volN.yml`)
   align 1:1 across `books/volN/`, `studysheets/volN/`, and `slides/volN/`.
4. Generated cross-surface portals (`slides/volN.qmd`, `instructors/volN-map.qmd`,
   `instructors/overview.qmd`) are up to date with their generators.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
VOLUMES = ("vol1", "vol2", "vol3", "vol4")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


THEMES_CFG = yaml.safe_load((ROOT / "shared/config/volume-themes.yml").read_text(encoding="utf-8"))["volumes"]
studysheet_build = _load_module(ROOT / "studysheets/build.py", "studysheet_build_consistency")
slides_lectures = _load_module(ROOT / "slides/tools/lectures.py", "slides_lectures_consistency")
slides_make_kit = _load_module(ROOT / "slides/assets/kit/make_kit.py", "slides_make_kit_consistency")
instructor_maps = _load_module(ROOT / "instructors/tools/volume_maps.py", "instructor_maps_consistency")
site_studysheets = _load_module(ROOT / "site/scripts/build_studysheets.py", "site_studysheets_consistency")


def _canonical_pdf_chapters(vol: str) -> list[str]:
    cfg = (ROOT / f"books/config/_quarto-pdf-{vol}.yml").read_text(encoding="utf-8")
    return re.findall(rf"^\s*-\s*{vol}/(\d+_[^/\s]+)/\1\.qmd\s*$", cfg, flags=re.M)


def _flatten_epub_chapters(items: list, vol: str) -> list[str]:
    pat = re.compile(rf"^{vol}/(\d+_[^/\s]+)/\1\.qmd$")
    out: list[str] = []
    for item in items or []:
        if isinstance(item, dict) and "chapters" in item:
            out.extend(_flatten_epub_chapters(item["chapters"], vol))
        elif isinstance(item, dict) and "part" in item and isinstance(item["part"], str):
            m = pat.match(item["part"])
            if m:
                out.append(m.group(1))
        elif isinstance(item, str):
            m = pat.match(item)
            if m:
                out.append(m.group(1))
    return out


@pytest.mark.parametrize("vol", VOLUMES)
def test_print_theme_accent_parity(vol: str) -> None:
    meta = THEMES_CFG[vol]
    num = int(meta["number"])
    expected_hex = meta["print_accent"].lstrip("#").upper()
    beamer_color = meta["beamer_color"]

    # 1. books/volN/tex/theme-colors.tex (last accentcolor wins in LaTeX)
    tex_theme = (ROOT / f"books/{vol}/tex/theme-colors.tex").read_text(encoding="utf-8")
    found_tex = re.findall(r"^\s*\\definecolor\{accentcolor\}\{HTML\}\{([0-9A-Fa-f]{6})\}", tex_theme, flags=re.M)
    assert found_tex and found_tex[-1].upper() == expected_hex

    # 2. studysheets/build.py and studysheets/studysheet.cls fallback block
    assert studysheet_build.accent(num) == expected_hex
    cls_text = (ROOT / "studysheets/studysheet.cls").read_text(encoding="utf-8")
    cls_block = re.search(r"% --- VOLUME-ACCENTS:START ---(.*?)% --- VOLUME-ACCENTS:END ---", cls_text, flags=re.S)
    assert cls_block, "studysheets/studysheet.cls missing VOLUME-ACCENTS marker block"
    cls_defaults = re.findall(r"\\def\\SheetAccent\{([0-9A-Fa-f]{6})\}", cls_block.group(1))
    assert len(cls_defaults) >= 4 and cls_defaults[num - 1].upper() == expected_hex

    # 3. slides/assets/beamerthememlsys.sty marker block & volume dispatch
    sty_text = (ROOT / "slides/assets/beamerthememlsys.sty").read_text(encoding="utf-8")
    sty_block = re.search(r"% --- VOLUME-ACCENTS:START ---(.*?)% --- VOLUME-ACCENTS:END ---", sty_text, flags=re.S)
    assert sty_block, "beamerthememlsys.sty missing VOLUME-ACCENTS marker block"
    m_color = re.search(rf"\\definecolor\{{{re.escape(beamer_color)}\}}\{{HTML\}}\{{([0-9A-Fa-f]{{6}})\}}", sty_block.group(1))
    assert m_color and m_color.group(1).upper() == expected_hex
    assert rf"\mlsys@setaccent{{{beamer_color}}}{{{num}}}" in sty_text

    # 4. slides/assets/kit/make_kit.py and committed stack.svg kit figure
    assert slides_make_kit.ACCENT[num].lstrip("#").upper() == expected_hex
    kit_stack = ROOT / f"slides/assets/kit/{vol}/stack.svg"
    assert kit_stack.exists() and f"#{expected_hex}".lower() in kit_stack.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("vol", VOLUMES)
def test_web_and_epub_theme_accent_parity(vol: str) -> None:
    meta = THEMES_CFG[vol]
    web_hex = meta["web_accent"].upper()
    dark_hex = meta["web_accent_dark"].upper()
    brand_var = meta["brand_var"]
    brand_dark_var = meta["brand_dark_var"]
    scss_name = meta["scss_theme"]

    # 1. shared/styles/_brand.scss == books/shared/assets/styles/_brand.scss
    canonical_brand = (ROOT / "shared/styles/_brand.scss").read_text(encoding="utf-8")
    book_brand = (ROOT / "books/shared/assets/styles/_brand.scss").read_text(encoding="utf-8")
    assert canonical_brand == book_brand, "Run bash shared/scripts/sync-mirrors.sh"
    m_light = re.search(rf"^\s*{re.escape(brand_var)}:\s*(#[0-9A-Fa-f]{{6}})\s*;", canonical_brand, flags=re.M)
    m_dark = re.search(rf"^\s*{re.escape(brand_dark_var)}:\s*(#[0-9A-Fa-f]{{6}})\s*;", canonical_brand, flags=re.M)
    assert m_light and m_light.group(1).upper() == web_hex
    assert m_dark and m_dark.group(1).upper() == dark_hex

    # 2. All 4 SCSS theme files exist in shared/styles/themes/, match books mirror, and set Bootstrap $primary/$link-color
    canonical_theme = ROOT / "shared/styles/themes" / scss_name
    book_theme = ROOT / "books/shared/assets/styles/themes" / scss_name
    assert canonical_theme.exists() and book_theme.exists()
    theme_text = canonical_theme.read_text(encoding="utf-8")
    assert theme_text == book_theme.read_text(encoding="utf-8"), f"{scss_name} out of sync with books mirror"
    assert f"$accent: {brand_var};" in theme_text
    assert f"$accent-dark: {brand_dark_var};" in theme_text
    assert "$primary: $accent;" in theme_text
    assert "$link-color: $accent;" in theme_text
    theme_import_stem = scss_name.lstrip("_").removesuffix(".scss")
    for entry_scss in ("style.scss", "dark-mode.scss"):
        entry_text = (ROOT / f"books/{vol}/styles/{entry_scss}").read_text(encoding="utf-8")
        assert f"themes/{theme_import_stem}" in entry_text, f"books/{vol}/styles/{entry_scss} must import {scss_name}"

    # 3. books/config/_quarto-html-volN.yml <meta name="theme-color">
    html_cfg = (ROOT / f"books/config/_quarto-html-{vol}.yml").read_text(encoding="utf-8")
    m_meta = re.search(r'name="theme-color"\s+content="(#[0-9A-Fa-f]{6})"', html_cfg)
    assert m_meta and m_meta.group(1).upper() == web_hex

    # 4. books/volN/styles/epub.css header palette reference
    epub_css = (ROOT / f"books/{vol}/styles/epub.css").read_text(encoding="utf-8")
    assert web_hex.lower() in epub_css.lower(), f"{vol}/styles/epub.css missing {web_hex}"


def test_beamer_theme_preserves_standalone_deck_compilation() -> None:
    sty_text = (ROOT / "slides/assets/beamerthememlsys.sty").read_text(encoding="utf-8")
    non_comment = "\n".join(ln for ln in sty_text.splitlines() if not ln.lstrip().startswith("%"))
    assert "../../../" not in non_comment, "beamerthememlsys.sty must remain self-contained inside slides/"
    for macro, expected_rel in (
        ("mlsyslogopath", "assets/img/logo-mlsysbook.png"),
        ("mlsyskit", "assets/kit/vol1"),
    ):
        m = re.search(rf"\\newcommand\{{\\{macro}\}}\{{\.\./\.\./([^}}]+)\}}", non_comment)
        assert m and m.group(1) == expected_rel, f"\\{macro} must default to ../../{expected_rel}"
        assert (ROOT / "slides" / expected_rel).exists()
    # The released decks carry no institution logo (2026-12-25): they are taught
    # at many schools, and an instructor sets their own with instlogo.
    assert "\\newcommand{\\mlsysinstlogo}{}" in non_comment, "\\mlsysinstlogo must default to empty"


def _tracked_subdirs(rel_dir: str, pattern: str, source_glob: str) -> list[str]:
    prefix = f"{rel_dir.rstrip('/')}/"
    rx = re.compile(pattern)
    res = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT}", "ls-files", prefix],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        return sorted(
            {
                line.removeprefix(prefix).split("/", 1)[0]
                for line in res.stdout.splitlines()
                if "/" in line.removeprefix(prefix)
                and rx.match(line.removeprefix(prefix).split("/", 1)[0])
            }
        )
    base = ROOT / rel_dir
    return sorted(
        p.name
        for p in base.iterdir()
        if p.is_dir() and rx.match(p.name) and any(p.glob(source_glob))
    )


@pytest.mark.parametrize("vol", VOLUMES)
def test_canonical_chapter_order_across_books_studysheets_and_slides(vol: str) -> None:
    canon = _canonical_pdf_chapters(vol)
    assert canon, f"No chapters parsed from _quarto-pdf-{vol}.yml"
    assert [int(ch.split("_", 1)[0]) for ch in canon] == list(range(1, len(canon) + 1))

    # 1. books/volN/ directories, HTML render list, and EPUB chapter list
    book_dirs = _tracked_subdirs(f"books/{vol}", r"^\d+_", "*.qmd")
    assert book_dirs == canon

    html_cfg = yaml.safe_load((ROOT / f"books/config/_quarto-html-{vol}.yml").read_text(encoding="utf-8"))
    pat = re.compile(rf"^{vol}/(\d+_[^/]+)/\1\.qmd$")
    html_chapters = [m.group(1) for q in html_cfg["project"]["render"] if (m := pat.match(str(q)))]
    assert html_chapters == canon

    epub_cfg = yaml.safe_load((ROOT / f"books/config/_quarto-epub-{vol}.yml").read_text(encoding="utf-8"))
    epub_chapters = _flatten_epub_chapters(epub_cfg["book"]["chapters"], vol)
    assert epub_chapters == canon

    # 2. studysheets/volN/ 1:1 chapter directories, book_order(), \sheetvolume, and \sheetchapter
    sheet_dirs = _tracked_subdirs(f"studysheets/{vol}", r"^\d+_", "*_studysheet.tex")
    assert sheet_dirs == canon
    ordered_sheets = studysheet_build.book_order(vol)
    assert [t.parent.name for t in ordered_sheets] == canon
    vol_num = int(vol.removeprefix("vol"))
    for idx, tex in enumerate(ordered_sheets, start=1):
        src = tex.read_text(encoding="utf-8")
        assert studysheet_build.volume_of(tex) == vol_num
        m_ch = re.search(r"\\sheetchapter\{(\d+)\}", src)
        assert m_ch and int(m_ch.group(1)) == idx, f"{tex}: \\sheetchapter must equal {idx}"

    # 3. slides/volN/ alignment (00_course_overview + 1:1 base chapters + optional NNb_* Part-2 splits)
    deck_dirs = _tracked_subdirs(f"slides/{vol}", r"^\d+b?_", "*.tex")
    seen_chapters: list[str] = []
    for d in deck_dirs:
        deck_path = ROOT / "slides" / vol / d
        assert (deck_path / f"{d}.tex").exists(), f"Missing {vol}/{d}/{d}.tex"
        assert (deck_path / "lecture_map.yml").exists(), f"Missing {vol}/{d}/lecture_map.yml"
        if d == "00_course_overview":
            continue
        m = re.match(r"^(\d{2})(b?)_([a-z0-9_]+)$", d)
        assert m, f"Unexpected slide directory name: {vol}/{d}"
        nn, is_part2, slug = int(m.group(1)), bool(m.group(2)), m.group(3)
        base_ch = f"{nn:02d}_{slug}"
        assert 1 <= nn <= len(canon) and canon[nn - 1] == base_ch, (
            f"slides/{vol}/{d} does not match canonical chapter {nn:02d} ({canon[nn - 1] if 1 <= nn <= len(canon) else 'out of range'})"
        )
        if is_part2:
            assert base_ch in deck_dirs, f"Part-2 deck {vol}/{d} missing Part-1 sibling {base_ch}"
        lmap = yaml.safe_load((deck_path / "lecture_map.yml").read_text(encoding="utf-8")) or {}
        assert lmap.get("chapter") == base_ch, f"{vol}/{d}/lecture_map.yml chapter={lmap.get('chapter')!r} != {base_ch!r}"
        if base_ch not in seen_chapters:
            seen_chapters.append(base_ch)
    assert seen_chapters == canon, f"slides/{vol} missing canonical chapters: {set(canon) - set(seen_chapters)}"


def test_generated_slide_and_instructor_pages_are_current() -> None:
    vols = slides_lectures.volumes()
    assert slides_lectures.write_pages(vols, check=True) == 0
    assert site_studysheets.main(["--check"]) == 0
    assert instructor_maps.main.__globals__["lectures"] is not None
    # Verify instructor pages directly in-process via --check
    import sys as _sys
    old_argv = _sys.argv
    try:
        _sys.argv = ["volume_maps.py", "--check"]
        assert instructor_maps.main() == 0
    finally:
        _sys.argv = old_argv
