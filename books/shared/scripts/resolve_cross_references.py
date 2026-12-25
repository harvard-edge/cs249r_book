#!/usr/bin/env python3
"""
Post-render step: resolve cross-chapter cross-references in HTML output.

WHY THIS SCRIPT EXISTS:
-----------------------
vol1 and vol2 build as `project.type: website` (each chapter is its own Pandoc
invocation), so Quarto cannot resolve `@sec-`, `@fig-`, `@tbl-`, `@eq-`, `@lst-`,
`@pri-`, or `@nb-` references that point into a sibling chapter. They ship as
literal `?@xxx-yyy` text in the rendered HTML. Selective builds (only rendering
a few chapters during development) hit this for every cross-chapter ref.

This script is the **resolution step** of the render pipeline — not a "fix" for
a bug. The website-mode build pipeline relies on it to wire cross-chapter
references end-to-end.

WHAT THIS SCRIPT DOES:
----------------------
1. Scans QMD source files to dynamically build a mapping of section/figure/table
   IDs → HTML paths and titles.
2. Scans ALL HTML files and the generated search index in the build directory
   after Quarto finishes.
3. Finds unresolved references that appear as: <strong>?@sec-xxx</strong>
   (and the parallel forms for `<a href="@xxx-yyy">` and quarto-unresolved spans).
4. Converts them to proper HTML links: <strong><a href="../path/to/chapter.html#sec-xxx">Title</a></strong>

The dynamic approach means you never need to update this script when adding
chapters or renaming sections — it reads the source QMDs directly.

WHEN IT RUNS:
-------------
This script runs as a post-render hook in the Quarto configuration:
  post-render:
    - scripts/clean_svgs.py
    - scripts/resolve_cross_references.py  # <-- Runs after all HTML is generated

HOW TO USE:
-----------
1. Automatic: Runs automatically during `quarto render` as a post-render hook
2. Manual: python3 scripts/resolve_cross_references.py [specific-file.html]
3. Test all: python3 scripts/resolve_cross_references.py  # processes all HTML files
"""

from html import escape
from html.parser import HTMLParser
import json
import os
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Crossref prefixes that we resolve at post-render time.
#
# Quarto book projects resolve cross-chapter refs natively, but vol1/vol2 build
# as `project.type: website` (see config/_quarto-html-vol*.yml), so any ref
# pointing into a sibling chapter ships as a literal `?@xxx-yyy` in the HTML.
# This script patches those refs by maintaining its own label registry.
#
# Prefixes covered: Quarto's built-ins (sec/fig/tbl/eq/lst/thm-family) plus the
# book's custom prefixes (pri for callout-principle, nb for notebook callouts).
# When adding a new prefix elsewhere in the codebase, add it here too.
# ---------------------------------------------------------------------------

CROSSREF_PREFIXES_LIST = [
    "sec", "pri", "fig", "tbl", "eq", "lst", "nb",
    "thm", "lem", "cor", "prp", "cnj", "def", "exm", "exr", "rem", "sol",
]
CROSSREF_PREFIXES = "(?:" + "|".join(CROSSREF_PREFIXES_LIST) + ")"


# ---------------------------------------------------------------------------
# Dynamic mapping: built by scanning QMD sources at runtime
# ---------------------------------------------------------------------------

def _extract_heading_text(line: str) -> str:
    """Strip Markdown heading markers and Quarto heading attribute blocks from a line."""
    # Remove leading # chars and space
    text = re.sub(r'^#+\s*', '', line)
    # Remove ONLY trailing Quarto heading attribute blocks ({#id ...} or {.unnumbered ...}),
    # never braces inside inline math such as C$^{3}$ or \text{...}.
    text = re.sub(r'\s*\{(?:#|\.|[a-zA-Z0-9_-]+=)[^}]*\}\s*$', '', text)
    return _to_visible_title_text(text.strip())


# Pull the **Bold Title** slice out of a caption line, fig-cap, or tbl-cap.
# Captions in this book follow the convention `**Bold Title**: Explanation.`
# (book-prose.md §6 Figure Captions & Alt-Text). The bold title is the
# reader-facing name of the figure/table — exactly the right link text for a
# cross-chapter reference.
_BOLD_TITLE_RE = re.compile(r'\*\*([^*]+?)\*\*')
_TITLE_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|mathsf|operatorname)\{([^{}]*)\}")
_TITLE_SPACING_RE = re.compile(r"\\[,;:! ]|\\quad|\\qquad")
_TITLE_GLYPHS = (
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\approx", "≈"),
    (r"\leq", "≤"),
    (r"\geq", "≥"),
    (r"\neq", "≠"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\pm", "±"),
    (r"\sim", "~"),
    (r"\rightarrow", "→"),
    (r"\to", "→"),
    (r"\leftarrow", "←"),
    (r"\infty", "∞"),
    (r"\varepsilon", "ε"),
    (r"\epsilon", "ε"),
    (r"\delta", "δ"),
    (r"\gamma", "γ"),
    (r"\sigma", "σ"),
    (r"\lambda", "λ"),
    (r"\theta", "θ"),
    (r"\tau", "τ"),
    (r"\omega", "ω"),
    (r"\pi", "π"),
    (r"\varphi", "φ"),
    (r"\phi", "φ"),
    (r"\mu", "μ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\rho", "ρ"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"),
    (r"\Pi", "Π"),
)
_SUPERSCRIPT_MAP = str.maketrans("0123456789+-ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱ")
_SUBSCRIPT_MAP = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$]+?)\$(?!\$)")
_MATH_SUP_BRACED_RE = re.compile(r"\^\{([0-9+\-ni]+)\}")
_MATH_SUP_SINGLE_RE = re.compile(r"\^([0-9+\-ni])")
_MATH_SUB_BRACED_RE = re.compile(r"_\{([0-9+\-]+)\}")
_MATH_SUB_SINGLE_RE = re.compile(r"_([0-9])")
_MACRO_CMD_RE = re.compile(r"\\([A-Za-z]+)(?![A-Za-z])")
_TITLE_CURRENCY_SENTINEL = "\x00USD\x00"
_NOTATION_MACROS: dict[str, str] | None = None


def _get_notation_macros() -> dict[str, str]:
    """Load zero-argument macro -> latex expansions from the notation YAML registry.

    Reads `mlsysim/mlsysim/notation/data/*.yaml` directly without importing
    mlsysim or numpy (safe inside Quarto's Python environment).
    """
    global _NOTATION_MACROS
    if _NOTATION_MACROS is not None:
        return _NOTATION_MACROS

    macros: dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[3]
    data_dir = repo_root / "mlsysim" / "mlsysim" / "notation" / "data"
    if not data_dir.is_dir():
        _NOTATION_MACROS = macros
        return macros

    try:
        import yaml  # type: ignore
    except Exception:
        yaml = None

    for yaml_file in sorted(data_dir.glob("*.yaml")):
        try:
            raw = yaml_file.read_text(encoding="utf-8")
        except OSError:
            continue
        if yaml is not None:
            try:
                parsed = yaml.safe_load(raw)
            except Exception:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("symbols"), list):
                for entry in parsed["symbols"]:
                    if not isinstance(entry, dict):
                        continue
                    macro = entry.get("macro")
                    latex = entry.get("latex")
                    args = entry.get("args", 0)
                    if (
                        isinstance(macro, str)
                        and macro.startswith("\\")
                        and isinstance(latex, str)
                        and not args
                        and "#1" not in latex
                    ):
                        macros[macro] = latex
                continue
        # Stdlib fallback if PyYAML is unavailable
        cur_macro: str | None = None
        for line in raw.splitlines():
            m_mac = re.match(r"^\s*-\s*macro:\s*(\\[A-Za-z]+)\s*$", line)
            if m_mac:
                cur_macro = m_mac.group(1)
                continue
            if cur_macro:
                m_tex = re.match(r"^\s*latex:\s*(.+?)\s*$", line)
                if m_tex:
                    val = m_tex.group(1).strip().strip("\"'")
                    if "#1" not in val:
                        macros[cur_macro] = val
                    cur_macro = None

    _NOTATION_MACROS = macros
    return macros


def _normalize_math_segment(math_body: str) -> str:
    """Normalize one inline math span ($...$) to readable plain Unicode text."""
    seg = math_body
    macros = _get_notation_macros()
    if macros and "\\" in seg:
        for _ in range(4):
            def _sub_macro(m: re.Match) -> str:
                cmd = "\\" + m.group(1)
                return macros.get(cmd, cmd)
            new_seg = _MACRO_CMD_RE.sub(_sub_macro, seg)
            if new_seg == seg:
                break
            seg = new_seg

    for _ in range(3):
        seg, changed = _TITLE_TEXT_WRAP_RE.subn(r"\1", seg)
        if not changed:
            break

    seg = seg.replace(r"\%", "%")
    for command, glyph in _TITLE_GLYPHS:
        seg = re.sub(re.escape(command) + r"(?![A-Za-z])", glyph, seg)
    seg = _TITLE_SPACING_RE.sub("", seg)

    seg = _MATH_SUP_BRACED_RE.sub(lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), seg)
    seg = _MATH_SUP_SINGLE_RE.sub(lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), seg)
    seg = _MATH_SUB_BRACED_RE.sub(lambda m: m.group(1).translate(_SUBSCRIPT_MAP), seg)
    seg = _MATH_SUB_SINGLE_RE.sub(lambda m: m.group(1).translate(_SUBSCRIPT_MAP), seg)
    # Remove any leftover empty grouping braces around normalized tokens
    seg = re.sub(r"\{([^{}]*)\}", r"\1", seg)
    return seg


def _to_visible_title_text(text: str) -> str:
    """Convert inline math and registered macros in source-extracted titles to clean visible text.

    Cross-chapter xrefs are patched after rendering, so titles pulled from QMD
    source do not pass through Pandoc's math parser. This expands registered
    notation macros (e.g. ``\\DifferentiabilityClass^2`` -> ``C²``,
    ``\\PrivacyBudget`` -> ``ε``), converts numeric superscripts (``C$^3$`` -> ``C³``),
    and converts common math glyphs (``$\\times$`` -> ``×``).
    """
    text = text.replace(r"\$", _TITLE_CURRENCY_SENTINEL)
    # Normalize delimited inline math segments first so non-math carets/underscores stay untouched.
    text = _INLINE_MATH_RE.sub(lambda m: _normalize_math_segment(m.group(1)), text)
    for _ in range(3):
        text, changed = _TITLE_TEXT_WRAP_RE.subn(r"\1", text)
        if not changed:
            break
    text = text.replace(r"\%", "%")
    for command, glyph in _TITLE_GLYPHS:
        text = re.sub(re.escape(command) + r"(?![A-Za-z])", glyph, text)
    text = _TITLE_SPACING_RE.sub("", text)
    text = text.replace("$$", "").replace("$", "")
    text = text.replace(_TITLE_CURRENCY_SENTINEL, "$")
    cleaned = re.sub(r"\s+", " ", text).strip()
    leftover = _MACRO_CMD_RE.findall(cleaned)
    if leftover:
        print(
            f"⚠️  Unexpanded TeX command(s) in extracted title {cleaned!r}: "
            f"{', '.join('\\' + c for c in leftover)}",
            file=sys.stderr,
        )
    return cleaned


def _extract_bold_title(text: str) -> str | None:
    m = _BOLD_TITLE_RE.search(text)
    if not m:
        return None
    title = m.group(1)
    if '`{python}' in title:  # source text, so the value is unknown here
        return None
    # Defensive: strip any \index{...} that might have slipped inside the bold span.
    title = re.sub(r'\\index\{[^}]*\}', '', title).strip()
    title = _to_visible_title_text(title)
    return title or None


def _fallback_label(ref_id: str) -> str:
    """Human-readable fallback when a label has no caption or title attribute."""
    prefix = ref_id.split("-", 1)[0]
    return {
        "eq": "equation",
        "lst": "listing",
        "fig": "figure",
        "tbl": "table",
        "nb": "Notebook",
        "thm": "Theorem",
        "lem": "Lemma",
        "cor": "Corollary",
        "prp": "Proposition",
        "cnj": "Conjecture",
        "def": "Definition",
        "exm": "Example",
        "exr": "Exercise",
        "rem": "Remark",
        "sol": "Solution",
    }.get(prefix, ref_id)


_INCLUDE_DIRECTIVE_RE = re.compile(r"^\s*\{\{<\s*include\s+([^\s>]+)\s*>\}\}\s*$")


def _read_qmd_with_includes(qmd_file: Path, _seen: set[Path] | None = None) -> list[str]:
    """Read QMD lines, recursively expanding Quarto {{< include ... >}} partials inline.

    Ensures labels defined inside included fragments (e.g. `_conventions.qmd`)
    register against the including page's HTML output path rather than a
    non-existent partial `.html` file.
    """
    resolved = qmd_file.resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        return []
    seen.add(resolved)
    try:
        raw_lines = qmd_file.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []

    out: list[str] = []
    in_code = False
    for line in raw_lines:
        if line.startswith("```"):
            in_code = not in_code
        if not in_code:
            m = _INCLUDE_DIRECTIVE_RE.match(line)
            if m:
                inc_target = (qmd_file.parent / m.group(1)).resolve()
                if inc_target.is_file():
                    out.extend(_read_qmd_with_includes(inc_target, seen))
                    continue
        out.append(line)
    return out


def build_qmd_mapping(qmd_roots: list) -> tuple[dict, dict]:
    """
    Scan QMD source trees (or explicit QMD files) to build section ID → (html_path, title) mappings.

    For each QMD file we:
      - Find heading-level IDs:  ## Heading Text {#sec-foo}
      - Find div-level IDs:      :::: {#pri-foo .callout-principle title="The Title"}
    The HTML output path is derived by replacing .qmd → .html, keeping the same
    relative path from the project root (which mirrors the build output layout).

    Each qmd_root is a (scan_target, path_prefix) pair — scan_target may be either
    a directory (recursed, skipping `_*.qmd` partials) or a single `.qmd` file, and
    path_prefix is the Quarto project root for relative HTML path derivation.

    Args:
        qmd_roots: list of (scan_target, path_prefix) tuples, or plain Path objects

    Returns:
        (chapter_mapping, chapter_titles) — same shape as the old hardcoded dicts
    """
    chapter_mapping: dict[str, str] = {}
    chapter_titles: dict[str, str] = {}

    # Regex patterns to find IDs in QMD source
    # Heading: # Title {#sec-foo} or # Title {#sec-foo .class}
    heading_id_re = re.compile(r'^(#+)\s+(.+?)\s*\{#([\w-]+)[^}]*\}')
    # Div / callout — match any attribute block containing #id, regardless of position
    # Handles both:
    #   :::: {#pri-foo .callout-principle title="..."}
    #   :::: {.callout-principle #pri-foo title="..."}
    # Attributes run to the line's last brace: a caption may hold `{python} ...` or math.
    div_id_re = re.compile(r'^\s*:{2,}\s*\{(.*)\}\s*$')
    id_attr_re = re.compile(r'#([\w-]+)')
    title_attr_re = re.compile(r'title="([^"]*)"')
    # fig-cap / tbl-cap / lst-cap on figure/table/listing divs.
    cap_attr_re = re.compile(r'(?:fig|tbl|lst)-cap="([^"]*)"')

    # Caption-attribute label syntax (Quarto table & listing captions).
    # Example:  : **Bold Title**: explanation. {#tbl-foo tbl-colwidths="..."}
    caption_id_re = re.compile(r'^:\s+(.+?)\s*\{[^}]*#([\w-]+)[^}]*\}')

    # Equation label syntax:  $$ ... $$ {#eq-foo}
    equation_id_re = re.compile(r'\{[^}]*#(eq-[\w-]+)[^}]*\}')

    # Normalise qmd_roots: accept plain Path (scan from project root)
    normalised: list[tuple[Path, Path]] = []
    for entry in qmd_roots:
        if isinstance(entry, tuple):
            normalised.append(entry)
        else:
            normalised.append((entry, entry.parent))

    seen_files: set[Path] = set()
    for scan_target, path_root in normalised:
        if not scan_target.exists():
            continue

        if scan_target.is_file():
            qmd_files = [scan_target]
        else:
            # Skip `_*.qmd` partials and `_build`/`_book` outputs during directory walks;
            # partials are pulled into their including chapter via _read_qmd_with_includes.
            qmd_files = [
                f
                for f in sorted(scan_target.rglob("*.qmd"))
                if not f.name.startswith("_")
                and not any(part.startswith("_") for part in f.relative_to(path_root).parts[:-1])
            ]

        for qmd_file in qmd_files:
            resolved_qmd = qmd_file.resolve()
            if resolved_qmd in seen_files:
                continue
            seen_files.add(resolved_qmd)

            # Derive the relative HTML path from the project root
            rel_qmd = qmd_file.relative_to(path_root)
            rel_html = rel_qmd.with_suffix(".html")
            html_path_str = str(rel_html).replace("\\", "/")

            lines = _read_qmd_with_includes(qmd_file)
            if not lines:
                continue

            # Equations are numbered per page in the HTML edition, in label order.
            # Cross-chapter links get "equation N.k" (N from the NN_ chapter folder,
            # matching the PDF), instead of a bare unnumbered "equation" (2026-10-01:
            # 212 such links across the four web editions).
            chap_m = re.match(r"(\d\d)_", qmd_file.parent.name)
            chap_no = str(int(chap_m.group(1))) if chap_m else None
            eq_counter = 0
            in_code = False

            for line in lines:
                if line.startswith("```"):
                    in_code = not in_code
                if in_code:
                    continue
                # Try heading pattern first
                m = heading_id_re.match(line)
                if m:
                    hashes, raw_title, sec_id = m.group(1), m.group(2), m.group(3)
                    title = _extract_heading_text(raw_title)
                    depth = len(hashes)
                    # Only add if not already registered (first occurrence wins)
                    if sec_id not in chapter_mapping:
                        chapter_mapping[sec_id] = f"{html_path_str}#{sec_id}"
                        chapter_titles[sec_id] = title
                    continue

                # Try div/callout pattern (handles any attribute order inside { })
                m = div_id_re.match(line)
                if m:
                    attrs = m.group(1)
                    im = id_attr_re.search(attrs)
                    if not im:
                        continue
                    sec_id = im.group(1)
                    # Prefer explicit title=, then bold-title from fig-cap/tbl-cap/lst-cap,
                    # then a human fallback ("Figure", "Equation", ...), then the bare ID.
                    tm = title_attr_re.search(attrs)
                    if tm:
                        title = tm.group(1)
                    else:
                        title = None
                        cm = cap_attr_re.search(attrs)
                        if cm:
                            title = _extract_bold_title(cm.group(1))
                        if not title:
                            title = _fallback_label(sec_id)
                    if sec_id not in chapter_mapping:
                        chapter_mapping[sec_id] = f"{html_path_str}#{sec_id}"
                        chapter_titles[sec_id] = title
                    continue

                # Caption-attribute label syntax (table & listing captions).
                # Form: `: **Bold Title**: explanation. {#tbl-foo ...}`
                m = caption_id_re.match(line)
                if m:
                    caption_text, sec_id = m.group(1), m.group(2)
                    if sec_id not in chapter_mapping:
                        title = _extract_bold_title(caption_text) or _fallback_label(sec_id)
                        chapter_mapping[sec_id] = f"{html_path_str}#{sec_id}"
                        chapter_titles[sec_id] = title
                    continue

                # Equation label syntax: $$ ... $$ {#eq-foo}.
                # We match the {#eq-id} fragment anywhere on the line so both the
                # single-line and trailing-attribute multi-line forms register.
                # Skip lines starting with `:` (already handled above as caption)
                # or `#` (already handled as heading) to avoid double-registration.
                if not line.lstrip().startswith((":", "#")):
                    m = equation_id_re.search(line)
                    if m:
                        sec_id = m.group(1)
                        eq_counter += 1
                        if sec_id not in chapter_mapping:
                            chapter_mapping[sec_id] = f"{html_path_str}#{sec_id}"
                            number = f"{chap_no}.{eq_counter}" if chap_no else str(eq_counter)
                            chapter_titles[sec_id] = f"equation {number}"

    return chapter_mapping, chapter_titles


_VOLUME_TOKEN_RE = re.compile(r"(?:^|[/\\_-])(vol\d+)(?:$|[/\\._-])")


def _extract_volume_token(value: str | Path | None) -> str | None:
    """Extract a volume identifier (e.g. 'vol2') from a build dir or file path."""
    if value is None:
        return None
    m = _VOLUME_TOKEN_RE.search(str(value))
    return m.group(1) if m else None


def _find_project_root() -> Path | None:
    """Locate the Quarto books/ project root from common run locations."""
    candidates = [
        Path("."),                 # run from the project root (most common)
        Path("..") / "..",         # run from books/shared/scripts/
        Path("books"),             # run from the repo root
    ]
    for c in candidates:
        if (c / "vol1").exists() or (c / "_quarto.yml").exists():
            return c
    return None


def _active_render_extra_qmds(project_root: Path, active_volume: str) -> list[tuple[Path, Path]]:
    """Return non-sibling QMD files explicitly listed in _quarto.yml's project.render.

    Keeps shared pages (e.g. `shared/frontmatter/socratiq/socratiq.qmd`) and
    `index.qmd` mapped during a volume build while never pulling in sibling volumes.
    """
    cfg = project_root / "_quarto.yml"
    if not cfg.exists():
        return []
    try:
        raw = cfg.read_text(encoding="utf-8")
    except OSError:
        return []
    # Only honor _quarto.yml's render list when its output-dir agrees with active_volume
    m_out = re.search(r"^\s*output-dir:\s*(\S+)\s*$", raw, re.M)
    if m_out:
        cfg_vol = _extract_volume_token(m_out.group(1).strip().strip("\"'"))
        if cfg_vol and cfg_vol != active_volume:
            return []

    render_paths: list[str] = []
    try:
        import yaml  # type: ignore
        parsed = yaml.safe_load(raw)
        if isinstance(parsed, dict):
            proj = parsed.get("project")
            if isinstance(proj, dict) and isinstance(proj.get("render"), list):
                render_paths = [str(p) for p in proj["render"] if isinstance(p, str)]
    except Exception:
        in_render = False
        for line in raw.splitlines():
            if re.match(r"^\s*render:\s*$", line):
                in_render = True
                continue
            if in_render:
                m_item = re.match(r"^\s*-\s*([^\s#]+)\s*", line)
                if m_item:
                    render_paths.append(m_item.group(1).strip("\"'"))
                elif line.strip() and not line.strip().startswith("#"):
                    in_render = False

    extras: list[tuple[Path, Path]] = []
    for rel in render_paths:
        if not rel.endswith(".qmd"):
            continue
        first_part = Path(rel).parts[0] if Path(rel).parts else ""
        if re.fullmatch(r"vol\d+", first_part):
            continue  # active volume dir is scanned whole; sibling volumes are excluded
        cand = project_root / rel
        if cand.is_file():
            extras.append((cand, project_root))
    return extras


def _detect_active_volume(project_root: Path | None = None) -> str | None:
    """Infer the active volume ('vol1'..'vol4') from explicit state, _quarto.yml, or env."""
    if _ACTIVE_VOLUME is not None:
        return _ACTIVE_VOLUME
    if project_root is not None:
        cfg = project_root / "_quarto.yml"
        if cfg.exists():
            try:
                m = re.search(r"^\s*output-dir:\s*(\S+)\s*$", cfg.read_text(encoding="utf-8"), re.M)
                if m:
                    vol = _extract_volume_token(m.group(1).strip().strip("\"'"))
                    if vol:
                        return vol
            except OSError:
                pass
    env_vol = _extract_volume_token(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR"))
    if env_vol:
        return env_vol
    return None


def _find_qmd_roots(volume: str | None = None) -> list[tuple[Path, Path]]:
    """
    Locate the Quarto project source tree scoped to the active volume when known.

    Scoping prevents cross-volume ID collisions (e.g. vol1's `#sec-appdx-dam-taxonomy`
    or `#sec-conclusion` hijacking links inside vol2's HTML build).
    """
    project_root = _find_project_root()
    if project_root is None:
        return []

    active_vol = volume or _detect_active_volume(project_root)
    if active_vol and (project_root / active_vol).is_dir():
        roots: list[tuple[Path, Path]] = [(project_root / active_vol, project_root)]
        roots.extend(_active_render_extra_qmds(project_root, active_vol))
        return roots

    if (project_root / "vol1").exists():
        return [(project_root, project_root)]
    return []


# Build the mapping lazily, keyed by (project_root, active_volume) so successive
# volumes in one process never inherit a stale sibling-volume cache.
_ACTIVE_VOLUME: str | None = None
_MAPPING_CACHE: dict[tuple[Path | None, str | None], tuple[dict, dict]] = {}
_PRINCIPLE_CACHE: dict[tuple[Path | None, str | None], dict[str, str]] = {}


def set_active_volume(volume: str | None) -> None:
    """Explicitly set the active volume scope (e.g. 'vol2') for mapping lookups."""
    global _ACTIVE_VOLUME
    _ACTIVE_VOLUME = volume


def get_mappings() -> tuple[dict, dict]:
    project_root = _find_project_root()
    active_vol = _detect_active_volume(project_root)
    key = (project_root.resolve() if project_root else None, active_vol)
    if key not in _MAPPING_CACHE:
        roots = _find_qmd_roots(volume=active_vol)
        if roots:
            _MAPPING_CACHE[key] = build_qmd_mapping(roots)
        else:
            _MAPPING_CACHE[key] = ({}, {})
    return _MAPPING_CACHE[key]


# ---------------------------------------------------------------------------
# Principle numbering
#
# Principle callouts use a per-volume global counter that increments across the
# four parts/*_principles.qmd files in declared order. The Lua filter does this
# at render time, but the count is only available within the Pandoc invocation
# that's currently rendering a parts file — sibling chapters that reference
# principles via `Principle \ref{pri-X}` never see the number.
#
# We replay the count here so cross-chapter references in HTML can substitute
# the resolved `Principle N` text. The parts file render order must match what
# Quarto + Lua see during a full build (the order in config/_quarto-html-vol*.yml).
# ---------------------------------------------------------------------------

# Stable parts-file order per volume. Matches the declared order in
# config/_quarto-html-vol*.yml and config/_quarto-pdf-vol*-copyedit.yml.
PRINCIPLE_PARTS_ORDER: dict[str, list[str]] = {
    "vol1": [
        "vol1/parts/foundations_principles.qmd",
        "vol1/parts/build_principles.qmd",
        "vol1/parts/optimize_principles.qmd",
        "vol1/parts/deploy_principles.qmd",
    ],
    "vol2": [
        "vol2/parts/fleet_principles.qmd",
        "vol2/parts/distributed_ml_principles.qmd",
        "vol2/parts/deployment_principles.qmd",
        "vol2/parts/responsible_fleet_principles.qmd",
    ],
    "vol3": [
        "vol3/01_introduction/01_introduction.qmd",
        "vol3/parts/model_principles.qmd",
        "vol3/02_foundation_model/02_foundation_model.qmd",
        "vol3/parts/memory_principles.qmd",
        "vol3/parts/tool_use_principles.qmd",
        "vol3/parts/runtime_principles.qmd",
        "vol3/parts/learning_principles.qmd",
        "vol3/parts/scale_principles.qmd",
        "vol3/parts/synthesis_principles.qmd",
    ],
    # Added 2026-10-01: vol4 was missing, so every vol4 `principle \ref{pri-vol4-...}`
    # shipped as raw math in the HTML edition (26 leaks).
    "vol4": [
        "vol4/parts/anatomy_principles.qmd",
        "vol4/parts/teaching_principles.qmd",
        "vol4/parts/running_principles.qmd",
        "vol4/parts/governing_principles.qmd",
    ],
}


def build_principle_numbers(
    roots: list[tuple[Path, Path]], volume: str | None = None
) -> dict[str, str]:
    """
    Walk the parts/*_principles.qmd files in declared order and count
    `.callout-principle` divs to compute each principle's assigned number.

    Returns {pri_id: number_str}. Per-volume independent numbering; when
    `volume` is specified, only that volume's parts are counted.
    """
    # Match a div opener that carries BOTH `.callout-principle` and `#pri-X`.
    # Attributes can appear in any order inside the {...} block.
    div_opener_re = re.compile(r'^\s*:{2,}\s*\{([^}]*)\}')
    pri_id_re = re.compile(r'#(pri-[\w-]+)')
    has_callout_principle = re.compile(r'\.callout-principle\b')

    vol_items = (
        [(volume, PRINCIPLE_PARTS_ORDER[volume])]
        if volume and volume in PRINCIPLE_PARTS_ORDER
        else list(PRINCIPLE_PARTS_ORDER.items())
    )

    result: dict[str, str] = {}
    for _, path_root in roots:
        if not isinstance(path_root, Path):
            continue
        for _, parts_paths in vol_items:
            counter = 0
            for rel in parts_paths:
                qmd = path_root / rel
                if not qmd.exists():
                    continue
                try:
                    lines = qmd.read_text(encoding="utf-8").splitlines()
                except Exception:
                    continue
                for line in lines:
                    m_open = div_opener_re.match(line)
                    if not m_open:
                        continue
                    attrs = m_open.group(1)
                    if not has_callout_principle.search(attrs):
                        continue
                    m_id = pri_id_re.search(attrs)
                    if not m_id:
                        continue
                    counter += 1
                    pri_id = m_id.group(1)
                    if pri_id not in result:
                        result[pri_id] = str(counter)
        break  # roots[0] is the project root we want
    return result


def get_principle_numbers() -> dict:
    project_root = _find_project_root()
    active_vol = _detect_active_volume(project_root)
    key = (project_root.resolve() if project_root else None, active_vol)
    if key not in _PRINCIPLE_CACHE:
        roots = _find_qmd_roots(volume=active_vol)
        if roots:
            _PRINCIPLE_CACHE[key] = build_principle_numbers(roots, volume=active_vol)
        else:
            _PRINCIPLE_CACHE[key] = {}
    return _PRINCIPLE_CACHE[key]


# ---------------------------------------------------------------------------
# Principle box titles (the target side of a `\ref{pri-X}`)
#
# The box's own rendered title — "Principle 1: The Iron Law of ML Systems" — is
# produced by the custom-numbered-blocks Lua filter. That filter honours the
# `scope: global` declared for the principle group in
# config/shared/base/custom-numbered-blocks.yml by seeding its counter from
# `book.render` (see seed_global_counters in custom-numbered-blocks.lua, which
# returns early when `book.render` is absent). `book.render` only exists for a
# `project.type: book` render — the PDF. The HTML build is a website, so the
# seed no-ops and every parts file restarts the counter at 1.
#
# The consequence is a target/reference mismatch that exists only on the web:
# the conclusion's `\ref{pri-iron-law}` resolves correctly to 3 (Pattern 4
# below, which replays the same global count), but the box it links to is
# titled "Principle 1". Verified against the built Vol 1 PDF, print is correct
# and must not be touched — so this is fixed on the HTML side only, here,
# rather than by renumbering the part openers or rewording the conclusion.
# ---------------------------------------------------------------------------

# A principle box renders as:
#   <div id="pri-iron-law" class="callout callout-principle" title="...">
#   <p></p><details ...><summary><strong>Principle 1: The Iron Law…</strong></summary>
# The title sits a short, bounded distance after the div's opening tag; the
# window keeps a rewrite from ever reaching into the next box.
_PRINCIPLE_DIV_RE = re.compile(r'<div id="(pri-[a-zA-Z0-9-]+)"')
_PRINCIPLE_TITLE_RE = re.compile(r'(<strong>Principle\s+)(\d+)(\s*:)')
_PRINCIPLE_TITLE_WINDOW = 600


def renumber_principle_boxes(html_content: str) -> tuple[str, int, list[str]]:
    """
    Rewrite each principle callout's own title to its book-wide global number.

    Idempotent: a box already carrying the right number is left untouched, so
    this is safe to run over an already-processed tree. A box whose title does
    not match the expected shape — an `.unnumbered` chapter-local principle, for
    instance — is skipped rather than guessed at.
    """
    numbers = get_principle_numbers()
    if not numbers:
        return html_content, 0, []

    unmapped: list[str] = []
    pieces: list[str] = []
    pos = 0
    fixed = 0

    for div in _PRINCIPLE_DIV_RE.finditer(html_content):
        window_start = div.end()
        window = html_content[window_start:window_start + _PRINCIPLE_TITLE_WINDOW]
        title = _PRINCIPLE_TITLE_RE.search(window)
        if not title:
            # Unnumbered principle, or a shape we do not recognise. Leave it.
            continue

        number = numbers.get(div.group(1))
        if not number:
            unmapped.append(div.group(1))
            continue
        if title.group(2) == number:
            continue  # already correct

        pieces.append(html_content[pos:window_start + title.start(2)])
        pieces.append(number)
        pos = window_start + title.end(2)
        fixed += 1

    if not fixed:
        return html_content, 0, unmapped

    pieces.append(html_content[pos:])
    return "".join(pieces), fixed, unmapped


# ---------------------------------------------------------------------------
# EPUB support
# ---------------------------------------------------------------------------

def build_epub_section_mapping(epub_dir: Path) -> dict:
    """
    Build mapping from section IDs to EPUB chapter files by scanning actual chapters.

    Args:
        epub_dir: Path to EPUB build directory (_build/epub or extracted EPUB root)

    Returns:
        Dictionary mapping section IDs to chapter filenames (e.g., {"sec-xxx": "ch004.xhtml"})
    """
    mapping: dict[str, str] = {}

    possible_text_dirs = [
        epub_dir / "text",
        epub_dir / "EPUB" / "text",
    ]

    text_dir = None
    for dir_path in possible_text_dirs:
        if dir_path.exists():
            text_dir = dir_path
            break

    if not text_dir:
        return mapping

    for xhtml_file in sorted(text_dir.glob("ch*.xhtml")):
        try:
            content = xhtml_file.read_text(encoding="utf-8")
            for sec_id in re.findall(r'id="(sec-[^"]+)"', content):
                mapping[sec_id] = xhtml_file.name
        except Exception:
            continue

    return mapping


# ---------------------------------------------------------------------------
# Path calculation
# ---------------------------------------------------------------------------

def calculate_relative_path(
    from_file: Path,
    to_path: str,
    build_dir: Path,
    epub_mapping: dict | None = None,
) -> str:
    """
    Calculate relative path from one file to another.

    Args:
        from_file: Path object of the source file
        to_path: String path from build root (e.g., "vol1/chapter/file.html#anchor")
        build_dir: Path object of the build directory root
        epub_mapping: Optional dict mapping section IDs to EPUB chapter files

    Returns:
        Relative path string from from_file to to_path
    """
    if epub_mapping is not None:
        if "#" in to_path:
            _, sec_id = to_path.split("#", 1)
            target_chapter = epub_mapping.get(sec_id)
            if target_chapter:
                return f"{target_chapter}#{sec_id}"
        return to_path

    if "#" in to_path:
        target_path_str, anchor = to_path.split("#", 1)
        anchor = f"#{anchor}"
    else:
        target_path_str = to_path
        anchor = ""

    target_abs = build_dir / target_path_str
    source_abs = from_file

    try:
        rel_path = Path(target_abs).relative_to(source_abs.parent)
        result = str(rel_path).replace("\\", "/")
    except ValueError:
        source_parts = source_abs.parent.parts
        target_parts = target_abs.parts

        common_length = 0
        for s, t in zip(source_parts, target_parts):
            if s == t:
                common_length += 1
            else:
                break

        up_levels = len(source_parts) - common_length
        down_parts = target_parts[common_length:]
        rel_parts = [".."] * up_levels + list(down_parts)
        result = "/".join(rel_parts)

    return result + anchor


# ---------------------------------------------------------------------------
# Cross-reference fixing
# ---------------------------------------------------------------------------

def fix_cross_reference_link(match, from_file, build_dir, epub_mapping=None):
    """Replace a single cross-reference link with proper HTML link."""
    full_match = match.group(0)
    sec_ref = match.group(1)

    chapter_mapping, chapter_titles = get_mappings()
    abs_path = chapter_mapping.get(sec_ref)
    title = chapter_titles.get(sec_ref)

    if abs_path and title:
        rel_path = calculate_relative_path(from_file, abs_path, build_dir, epub_mapping)
        return f'<a href="{rel_path}">{escape(title, quote=False)}</a>'
    else:
        print(f"   ⚠️  No mapping found for: {sec_ref}")
        return full_match


_CALLOUT_NUMBER_CACHE: dict[str, str | None] = {}
_CALLOUT_TITLE_NUMBER_RE = re.compile(r'<strong>[^<:]*?\s([0-9IVXA-Z]+\.[0-9]+)\s*:')


def _callout_display_number(build_dir: Path, abs_path: str, ref_id: str) -> str | None:
    """Return the number a callout box displays in its rendered page (e.g. "1.2").

    `abs_path` is the mapping entry `vol3/01_introduction/01_introduction.html#id`.
    The box title renders as `<summary><strong>Lighthouse 1.2: Title</strong>`.
    """
    if ref_id in _CALLOUT_NUMBER_CACHE:
        return _CALLOUT_NUMBER_CACHE[ref_id]
    number = None
    page = Path(build_dir) / abs_path.split("#", 1)[0]
    try:
        text = page.read_text(encoding="utf-8")
    except OSError:
        text = ""
    anchor = text.find(f'id="{ref_id}"')
    if anchor >= 0:
        m = _CALLOUT_TITLE_NUMBER_RE.search(text, anchor, anchor + 1500)
        if m:
            number = m.group(1)
    _CALLOUT_NUMBER_CACHE[ref_id] = number
    return number


class _BareReferenceLocations(HTMLParser):
    """Locate Quarto's bare reference tokens without reserializing the page."""

    def __init__(self, source: str):
        super().__init__(convert_charrefs=False)
        self.line_starts = [0, *(m.end() for m in re.finditer("\n", source))]
        self.in_attributes: set[int] = set()
        self.in_text: set[int] = set()
        self.feed(source)
        self.close()

    def _collect(self, raw: str, locations: set[int]) -> None:
        if "?@" in raw:
            line, column = self.getpos()
            start = self.line_starts[line - 1] + column
            locations.update(start + m.start() for m in re.finditer(r"\?@", raw))

    def handle_starttag(self, tag, attrs):
        self._collect(self.get_starttag_text(), self.in_attributes)

    def handle_data(self, data):
        if self.cdata_elem is None:
            self._collect(data, self.in_text)


def resolve_cross_references(
    html_content: str,
    from_file: Path,
    build_dir: Path,
    epub_mapping: dict | None = None,
) -> tuple[str, int, list]:
    """
    Resolve all cross-reference links in HTML/XHTML content.

    Quarto generates three types of unresolved references when chapters aren't built:
    1. Full unresolved links: <a href="#sec-xxx" class="quarto-xref"><span class="quarto-unresolved-ref">...</span></a>
    2. Simple unresolved refs: <strong>?@sec-xxx</strong> (common in selective builds)
    3. EPUB unresolved refs: <a href="@sec-xxx">Link Text</a>
    """
    chapter_mapping, chapter_titles = get_mappings()

    # All three patterns cover the full set of crossref prefixes (CROSSREF_PREFIXES)
    # — sec, pri, fig, tbl, eq, lst, nb, plus Quarto's theorem family. Quarto emits
    # unresolved refs in three shapes:
    #   1. Full xref link with a quarto-unresolved-ref span (rare in our build).
    #   2. Bare `?@xxx-yyy` wrapped in <strong> (common — every cross-chapter ref
    #      ships as this when the project is `type: website`).
    #   3. EPUB-specific `<a href="@xxx-yyy">…</a>`.
    pattern1 = rf'<a href="#({CROSSREF_PREFIXES}-[a-zA-Z0-9-]+)" class="quarto-xref"><span class="quarto-unresolved-ref">[^<]*</span></a>'
    pattern2 = rf'\?@({CROSSREF_PREFIXES}-[a-zA-Z0-9-]+)'
    pattern3 = rf'<a href="@({CROSSREF_PREFIXES}-[a-zA-Z0-9-]+)"([^>]*)>([^<]*)</a>'
    # Pattern 4 — `Principle \ref{pri-X}` leaks as an inline-math span.
    # Source prose says: `Principle \ref{pri-data-as-code}`. Pandoc parses the
    # `\ref{...}` as inline math, so it ships to HTML as:
    #     <span class="math inline">\(\ref{pri-data-as-code}\)</span>
    # MathJax then renders the undefined `\ref` as `???`. We replace the whole
    # math span with a link to the principles page using the resolved number.
    pattern4 = r'<span class="math inline">\\\(\\ref\{(pri-[a-zA-Z0-9-]+)\}\\\)</span>'

    # Pattern 4b — Principle `<a href="#pri-X">N</a>` already turned into a
    # same-page link by custom-numbered-blocks.lua during a `type: website`
    # build. Because the Lua filter lacks `book.render`, it can emit a stale
    # per-file number (e.g., `3` instead of `5`) and drop the target filename
    # for cross-part principle citations (`fleet_principles.html#pri-alpha-beta-model`).
    # Rewrite every `#pri-...` anchor against the authoritative global map.
    pattern4b = r'<a href="#(pri-[a-zA-Z0-9-]+)">(\d+)</a>'

    matches1 = re.findall(pattern1, html_content)
    matches2 = re.findall(pattern2, html_content)
    matches3 = re.findall(pattern3, html_content)
    matches4 = re.findall(pattern4, html_content)
    total_matches = len(matches1) + len(matches2) + len(matches3) + len(matches4)

    # Fix Pattern 1
    fixed_content = re.sub(
        pattern1,
        lambda m: fix_cross_reference_link(m, from_file, build_dir, epub_mapping),
        html_content,
    )

    # Fix Pattern 2
    unmapped_refs = []

    def fix_simple_reference(match):
        sec_ref = match.group(1)
        in_attribute = match.start() in locations.in_attributes
        if not in_attribute and match.start() not in locations.in_text:
            return match.group(0)
        abs_path = chapter_mapping.get(sec_ref)
        title = chapter_titles.get(sec_ref)
        if abs_path and title:
            # A lightbox title or image description can repeat the caption.
            # Only page text can hold a link; attributes hold the visible name.
            if in_attribute:
                return escape(title)
            rel_path = calculate_relative_path(from_file, abs_path, build_dir, epub_mapping)
            return f'<a href="{rel_path}">{escape(title, quote=False)}</a>'
        else:
            unmapped_refs.append(sec_ref)
            return match.group(0)

    if "?@" in fixed_content:
        locations = _BareReferenceLocations(fixed_content)
        fixed_content = re.sub(pattern2, fix_simple_reference, fixed_content)

    # Fix Pattern 3 (EPUB)
    def fix_epub_reference(match):
        sec_ref = match.group(1)
        attrs = match.group(2)
        link_text = match.group(3)

        if epub_mapping:
            target_chapter = epub_mapping.get(sec_ref)
            if target_chapter:
                return f'<a href="{target_chapter}#{sec_ref}"{attrs}>{link_text}</a>'
            else:
                unmapped_refs.append(sec_ref)
                return match.group(0)
        else:
            abs_path = chapter_mapping.get(sec_ref)
            if abs_path:
                rel_path = calculate_relative_path(from_file, abs_path, build_dir, None)
                return f'<a href="{rel_path}"{attrs}>{link_text}</a>'
            else:
                unmapped_refs.append(sec_ref)
                return match.group(0)

    fixed_content = re.sub(pattern3, fix_epub_reference, fixed_content)

    # Fix Pattern 4 — Principle \ref{pri-X} math-span leak
    principle_numbers = get_principle_numbers()

    def fix_principle_reference(match):
        pri_ref = match.group(1)
        number = principle_numbers.get(pri_ref)
        abs_path = chapter_mapping.get(pri_ref)
        if number and abs_path:
            rel_path = calculate_relative_path(from_file, abs_path, build_dir, epub_mapping)
            return f'<a href="{rel_path}">{number}</a>'
        elif number:
            # Have the number but no link target — emit number as plain text.
            return number
        else:
            unmapped_refs.append(pri_ref)
            return match.group(0)

    fixed_content = re.sub(pattern4, fix_principle_reference, fixed_content)

    # Fix Pattern 4b — Same-page `#pri-X` links emitted by Lua with missing
    # cross-part target filenames or per-file numbers instead of global numbers.
    fixed_4b = 0

    def fix_principle_anchor(match):
        nonlocal fixed_4b
        pri_ref = match.group(1)
        old_num = match.group(2)
        number = principle_numbers.get(pri_ref)
        abs_path = chapter_mapping.get(pri_ref)
        if not number or not abs_path:
            return match.group(0)
        rel_path = calculate_relative_path(from_file, abs_path, build_dir, epub_mapping)
        # If target is this same file, keep a pure fragment `#pri-X`.
        target_file_str = abs_path.split("#", 1)[0]
        try:
            same_page = (build_dir / target_file_str).resolve() == from_file.resolve()
        except Exception:
            same_page = False
        new_href = f"#{pri_ref}" if same_page else rel_path
        if new_href == f"#{pri_ref}" and old_num == number:
            return match.group(0)
        fixed_4b += 1
        return f'<a href="{new_href}">{number}</a>'

    fixed_content = re.sub(pattern4b, fix_principle_anchor, fixed_content)
    total_matches += fixed_4b

    # Pattern 5 — the target side of Pattern 4: the principle box's own title.
    # HTML-only defect; see renumber_principle_boxes for why.
    fixed_content, principle_box_fixes, principle_box_unmapped = renumber_principle_boxes(
        fixed_content
    )
    total_matches += principle_box_fixes
    unmapped_refs.extend(principle_box_unmapped)

    # Pattern 6 — the same math-span leak for every other numbered callout
    # (lhs-, dfn-, nbk-, exmp-, psp-, thrm-, ws-, ...). The Lua filter resolves
    # `\ref{id}` only when the target is in the same page, so a reference into a
    # sibling chapter ships as raw math. The link text is the number the target
    # box itself displays, read from its rendered page, so link and box agree.
    # Volume III first relied on this (lighthouses cited from every chapter). 2026-09-29
    pattern6 = r'<span class="math inline">\\\(\\ref\{((?!pri-)[a-z]+-[a-zA-Z0-9-]+)\}\\\)</span>'
    matches6 = re.findall(pattern6, fixed_content)
    total_matches += len(matches6)

    def fix_callout_reference(match):
        ref_id = match.group(1)
        abs_path = chapter_mapping.get(ref_id)
        number = _callout_display_number(build_dir, abs_path, ref_id) if abs_path else None
        if number and abs_path:
            rel_path = calculate_relative_path(from_file, abs_path, build_dir, epub_mapping)
            return f'<a href="{rel_path}">{number}</a>'
        unmapped_refs.append(ref_id)
        return match.group(0)

    fixed_content = re.sub(pattern6, fix_callout_reference, fixed_content)

    remaining1 = re.findall(pattern1, fixed_content)
    remaining2 = re.findall(pattern2, fixed_content)
    remaining3 = re.findall(pattern3, fixed_content)
    remaining4 = re.findall(pattern4, fixed_content)
    remaining6 = re.findall(pattern6, fixed_content)
    fixed_count = (total_matches - len(remaining1) - len(remaining2) - len(remaining3)
                   - len(remaining4) - len(remaining6))

    return fixed_content, fixed_count, unmapped_refs


def resolve_search_text(text: str) -> tuple[str, int, list[str]]:
    """Resolve bare `?@label` tokens in Quarto's generated search index text."""
    chapter_mapping, chapter_titles = get_mappings()
    unmapped_refs: list[str] = []

    pattern = rf'\?\@({CROSSREF_PREFIXES}-[a-zA-Z0-9-]+)'

    def fix_search_reference(match):
        ref = match.group(1)
        title = chapter_titles.get(ref)
        if ref in chapter_mapping and title:
            return title
        unmapped_refs.append(ref)
        return match.group(0)

    fixed_text, fixed_count = re.subn(pattern, fix_search_reference, text)
    return fixed_text, fixed_count, unmapped_refs


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

def process_html_file(html_file: Path, base_dir: Path, epub_mapping: dict | None = None):
    """Process a single HTML/XHTML file to fix cross-references."""
    try:
        html_content = html_file.read_text(encoding="utf-8")
    except Exception:
        return None, 0, []

    fixed_content, fixed_count, unmapped = resolve_cross_references(
        html_content, html_file, base_dir, epub_mapping
    )

    if fixed_count > 0:
        try:
            html_file.write_text(fixed_content, encoding="utf-8")
            return html_file.relative_to(base_dir), fixed_count, unmapped
        except Exception:
            return None, 0, []

    return None, 0, []


def _map_json_strings(value, mapper):
    """Return JSON value with mapper applied to every nested string."""
    if isinstance(value, str):
        return mapper(value)
    if isinstance(value, list):
        return [_map_json_strings(item, mapper) for item in value]
    if isinstance(value, dict):
        return {key: _map_json_strings(item, mapper) for key, item in value.items()}
    return value


def process_search_json_file(search_file: Path, base_dir: Path):
    """Process Quarto's search.json to remove stale `?@label` text."""
    try:
        data = json.loads(search_file.read_text(encoding="utf-8"))
    except Exception:
        return None, 0, []

    total_fixed = 0
    all_unmapped: list[str] = []

    def mapper(text: str) -> str:
        nonlocal total_fixed, all_unmapped
        fixed_text, fixed_count, unmapped = resolve_search_text(text)
        total_fixed += fixed_count
        all_unmapped.extend(unmapped)
        return fixed_text

    fixed_data = _map_json_strings(data, mapper)

    if total_fixed > 0:
        try:
            search_file.write_text(
                json.dumps(fixed_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return search_file.relative_to(base_dir), total_fixed, all_unmapped
        except Exception:
            return None, 0, []

    return None, 0, []


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _active_output_dir() -> Path | None:
    """Return the output-dir of the currently active _quarto.yml, if resolvable.

    The build scripts symlink _quarto.yml to config/_quarto-<fmt>-<vol>.yml before
    invoking quarto, so this identifies exactly which volume is being rendered.
    Returns None when the file or key is absent, in which case callers fall back
    to the mtime heuristic.
    """
    cfg = Path("_quarto.yml")
    if not cfg.exists():
        return None
    try:
        text = cfg.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^\s*output-dir:\s*(\S+)\s*$", text, re.M)
    if not m:
        return None
    out = Path(m.group(1).strip().strip("\"'"))
    return out if out.exists() else None


def main():
    """
    Main entry point. Runs in three modes:
    1. Post-render hook (no args): Processes HTML or EPUB builds from _build/
    2. Manual mode (file arg, optional --volume volN): Processes a specific file
    """
    args = sys.argv[1:]
    explicit_volume: str | None = None
    if "--volume" in args:
        idx = args.index("--volume")
        if idx + 1 >= len(args):
            print("Usage: python3 resolve_cross_references.py [--volume volN] [<html-or-xhtml-file>]")
            sys.exit(1)
        explicit_volume = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    # Matched against the file NAME, never as a substring of the whole path.
    # A substring test silently skipped any chapter whose slug ends in one of
    # these names: "test_time_search.html" contains "search.html", so vol3's
    # test-time-search chapter was never patched and shipped literal
    # `?@sec-...` refs that the build then failed on. (Fixed 2026-09-07.)
    skip_filenames = {
        "search.html", "404.html",
        "nav.xhtml", "cover.xhtml", "title_page.xhtml",
    }
    skip_dirs = {"site_libs"}

    if len(args) == 0:
        # MODE 1: Running as Quarto post-render hook
        build_root = Path("_build")

        # Prefer the output-dir declared by the *active* _quarto.yml.
        active_out = _active_output_dir()
        if active_out is None and os.environ.get("QUARTO_PROJECT_OUTPUT_DIR"):
            p = Path(os.environ["QUARTO_PROJECT_OUTPUT_DIR"])
            if p.is_dir():
                active_out = p

        epub_mapping = None
        if active_out is not None and active_out.is_dir():
            build_dir = active_out
            if list(build_dir.rglob("*.xhtml")):
                file_pattern = "*.xhtml"
                file_type = "XHTML (EPUB)"
                epub_base = build_dir / "EPUB" if (build_dir / "EPUB").exists() else build_dir
                epub_mapping = build_epub_section_mapping(epub_base)
            else:
                file_pattern = "*.html"
                file_type = "HTML"
        else:
            def _rank(paths: list[Path]) -> list[Path]:
                return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)

            html_candidates = _rank([p for p in build_root.glob("html*") if p.is_dir()])
            epub_candidates = _rank([p for p in build_root.glob("epub*") if p.is_dir()])

            if html_candidates:
                build_dir = html_candidates[0]
                file_pattern = "*.html"
                file_type = "HTML"
            elif epub_candidates and list(epub_candidates[0].glob("*.xhtml")):
                build_dir = epub_candidates[0]
                file_pattern = "*.xhtml"
                file_type = "XHTML (EPUB)"
                print("📚 Building EPUB section mapping...")
                epub_mapping = build_epub_section_mapping(build_dir)
                print(f"   Found {len(epub_mapping)} section IDs across chapters")
            elif Path("EPUB").exists() and list(Path("EPUB").rglob("*.xhtml")):
                build_dir = Path(".")
                file_pattern = "*.xhtml"
                file_type = "XHTML (EPUB - extracted)"
                print("📚 Building EPUB section mapping...")
                epub_mapping = build_epub_section_mapping(Path("."))
                print(f"   Found {len(epub_mapping)} section IDs across chapters")
            else:
                print("⚠️  No HTML or EPUB build directory found — skipping")
                sys.exit(0)

        # Select active volume scope BEFORE loading mappings so duplicate section IDs
        # across sibling volumes (e.g. vol1 vs vol2) can never hijack links.
        active_vol = explicit_volume or _extract_volume_token(build_dir)
        set_active_volume(active_vol)
        _CALLOUT_NUMBER_CACHE.clear()
        chapter_mapping, _ = get_mappings()
        if chapter_mapping:
            scope_note = f" ({active_vol})" if active_vol else ""
            print(f"📖 Loaded {len(chapter_mapping)} section IDs from QMD sources{scope_note}")
        else:
            print("⚠️  No QMD sources found — cross-reference mapping will be empty")

        files = list(build_dir.rglob(file_pattern))
        search_files = [build_dir / "search.json"] if (build_dir / "search.json").exists() else []
        print(
            f"🔗 [Cross-Reference Fix] Scanning {len(files)} {file_type} files"
            f" and {len(search_files)} search index file(s)..."
        )

        files_fixed = []
        total_refs_fixed = 0
        all_unmapped: set[str] = set()

        for file in files:
            if file.name in skip_filenames or skip_dirs & set(file.parts):
                continue

            rel_path, fixed_count, unmapped = process_html_file(file, build_dir, epub_mapping)
            if fixed_count > 0:
                files_fixed.append((rel_path, fixed_count))
                total_refs_fixed += fixed_count
            all_unmapped.update(unmapped)

        for file in search_files:
            rel_path, fixed_count, unmapped = process_search_json_file(file, build_dir)
            if fixed_count > 0:
                files_fixed.append((rel_path, fixed_count))
                total_refs_fixed += fixed_count
            all_unmapped.update(unmapped)

        if files_fixed:
            print(f"✅ Fixed {total_refs_fixed} cross-references in {len(files_fixed)} files:")
            for path, count in files_fixed:
                print(f"   📄 {path}: {count} refs")
        else:
            print("✅ No unresolved cross-references found")

        if all_unmapped:
            print(f"⚠️  Unmapped references: {', '.join(sorted(all_unmapped))}")

    elif len(args) == 1:
        # MODE 2: Running with explicit file argument
        html_file = Path(args[0])
        if not html_file.exists():
            print(f"❌ File not found: {html_file}")
            sys.exit(1)

        active_vol = explicit_volume or _extract_volume_token(html_file)
        set_active_volume(active_vol)
        _CALLOUT_NUMBER_CACHE.clear()
        chapter_mapping, _ = get_mappings()
        if chapter_mapping:
            scope_note = f" ({active_vol})" if active_vol else ""
            print(f"📖 Loaded {len(chapter_mapping)} section IDs from QMD sources{scope_note}")

        epub_mapping = None
        if "text" in html_file.parts and html_file.suffix == ".xhtml":
            epub_base = html_file.parent.parent
            print("📚 Building EPUB section mapping...")
            epub_mapping = build_epub_section_mapping(epub_base)
            print(f"   Found {len(epub_mapping)} section IDs across chapters")

        print(f"🔗 Fixing cross-reference links in: {html_file}")
        if html_file.name == "search.json":
            rel_path, fixed_count, unmapped = process_search_json_file(
                html_file, html_file.parent
            )
        else:
            rel_path, fixed_count, unmapped = process_html_file(
                html_file, html_file.parent, epub_mapping
            )
        if fixed_count > 0:
            print(f"✅ Fixed {fixed_count} cross-references")
            if unmapped:
                print(f"⚠️  Unmapped references: {', '.join(sorted(unmapped))}")
        else:
            print("✅ No cross-reference fixes needed")

    else:
        print("Usage: python3 resolve_cross_references.py [--volume volN] [<html-or-xhtml-file>]")
        sys.exit(1)


if __name__ == "__main__":
    main()
