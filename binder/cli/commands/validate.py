"""
Native validation commands for MLSysBook Binder CLI.

Every `book-*` pre-commit hook dispatches through `./binder/binder check <group>`
so there is one entry point, one error format, and one place to add new
checks. See the `ValidateCommand` class docstring below for the contract:

    1. Add a `_run_<scope>` method that returns a ValidationRunResult.
    2. Add a `Scope("<name>", "_run_<scope>", default=...)` to the relevant
       group in GROUPS. Use `default=False` if the scope still fails on dev
       or is intentionally opt-in (slow / heavy / manual stage).
    3. Surface any new flags on the argparse block in `run()`.

Pre-commit picks the new scope up automatically once `default=True` —
no YAML edit needed. Ad-hoc audits use `--all-scopes` or `--scope <name>`.

Check logic lives in cli/checks/ (and the _*_checks.py modules beside this
file); a few scopes still import from the audit package under binder/tools/
via _import_audit_module. Put new logic in cli/checks/ with normal imports;
see binder/cli/README.md "Check implementation layout".
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.panel import Panel
from rich.table import Table

from . import reference_check
from ._validation_targets import (
    BATCH_GROUPS,
    VOLUME_FLAGS,
    check_roots,
    expand_qmd_roots,
    is_chapter_qmd,
)

try:
    from ..core.discovery import VOLUME_DIRS
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.discovery import VOLUME_DIRS
    except ImportError:
        from binder.cli.core.discovery import VOLUME_DIRS
try:
    from ..core.project_config import (
        default_repo_root,
        resolve_baseline_path,
        resolve_rule_path,
    )
except ImportError:
    try:
        from core.project_config import (
            default_repo_root,
            resolve_baseline_path,
            resolve_rule_path,
        )
    except ImportError:
        from binder.cli.core.project_config import (
            default_repo_root,
            resolve_baseline_path,
            resolve_rule_path,
        )
try:
    from ..core.validation_types import (
        ASSIGN_PATTERN as ASSIGN_PATTERN,
        CANONICAL_INLINE_SUFFIXES as CANONICAL_INLINE_SUFFIXES,
        CELL_END_PATTERN as CELL_END_PATTERN,
        CELL_START_PATTERN as CELL_START_PATTERN,
        CITATION_BRACKET_PATTERN as CITATION_BRACKET_PATTERN,
        CITATION_REF_PATTERN as CITATION_REF_PATTERN,
        CLASS_DEF_PATTERN as CLASS_DEF_PATTERN,
        EXCLUDED_CITATION_PREFIXES as EXCLUDED_CITATION_PREFIXES,
        GRID_TABLE_SEP_PATTERN as GRID_TABLE_SEP_PATTERN,
        INLINE_EXPR_PATTERN as INLINE_EXPR_PATTERN,
        INLINE_REF_PATTERN as INLINE_REF_PATTERN,
        LATEX_OPERATOR_AFTER_PATTERN as LATEX_OPERATOR_AFTER_PATTERN,
        TUPLE_ASSIGN_PATTERN as TUPLE_ASSIGN_PATTERN,
        ValidationIssue as ValidationIssue,
        ValidationRunResult as ValidationRunResult,
        _check_catalog as _check_catalog,
        _inline_math_spans as _inline_math_spans,
        _inline_python_latex_operator_warnings as _inline_python_latex_operator_warnings,
        _inline_python_math_spans as _inline_python_math_spans,
        _is_escaped as _is_escaped,
    )
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.validation_types import (
            ASSIGN_PATTERN as ASSIGN_PATTERN,
            CANONICAL_INLINE_SUFFIXES as CANONICAL_INLINE_SUFFIXES,
            CELL_END_PATTERN as CELL_END_PATTERN,
            CELL_START_PATTERN as CELL_START_PATTERN,
            CITATION_BRACKET_PATTERN as CITATION_BRACKET_PATTERN,
            CITATION_REF_PATTERN as CITATION_REF_PATTERN,
            CLASS_DEF_PATTERN as CLASS_DEF_PATTERN,
            EXCLUDED_CITATION_PREFIXES as EXCLUDED_CITATION_PREFIXES,
            GRID_TABLE_SEP_PATTERN as GRID_TABLE_SEP_PATTERN,
            INLINE_EXPR_PATTERN as INLINE_EXPR_PATTERN,
            INLINE_REF_PATTERN as INLINE_REF_PATTERN,
            LATEX_OPERATOR_AFTER_PATTERN as LATEX_OPERATOR_AFTER_PATTERN,
            TUPLE_ASSIGN_PATTERN as TUPLE_ASSIGN_PATTERN,
            ValidationIssue as ValidationIssue,
            ValidationRunResult as ValidationRunResult,
            _check_catalog as _check_catalog,
            _inline_math_spans as _inline_math_spans,
            _inline_python_latex_operator_warnings as _inline_python_latex_operator_warnings,
            _inline_python_math_spans as _inline_python_math_spans,
            _is_escaped as _is_escaped,
        )
    except ImportError:
        try:
            from cli.core.validation_types import (
                ASSIGN_PATTERN as ASSIGN_PATTERN,
                CANONICAL_INLINE_SUFFIXES as CANONICAL_INLINE_SUFFIXES,
                CELL_END_PATTERN as CELL_END_PATTERN,
                CELL_START_PATTERN as CELL_START_PATTERN,
                CITATION_BRACKET_PATTERN as CITATION_BRACKET_PATTERN,
                CITATION_REF_PATTERN as CITATION_REF_PATTERN,
                CLASS_DEF_PATTERN as CLASS_DEF_PATTERN,
                EXCLUDED_CITATION_PREFIXES as EXCLUDED_CITATION_PREFIXES,
                GRID_TABLE_SEP_PATTERN as GRID_TABLE_SEP_PATTERN,
                INLINE_EXPR_PATTERN as INLINE_EXPR_PATTERN,
                INLINE_REF_PATTERN as INLINE_REF_PATTERN,
                LATEX_OPERATOR_AFTER_PATTERN as LATEX_OPERATOR_AFTER_PATTERN,
                TUPLE_ASSIGN_PATTERN as TUPLE_ASSIGN_PATTERN,
                ValidationIssue as ValidationIssue,
                ValidationRunResult as ValidationRunResult,
                _check_catalog as _check_catalog,
                _inline_math_spans as _inline_math_spans,
                _inline_python_latex_operator_warnings as _inline_python_latex_operator_warnings,
                _inline_python_math_spans as _inline_python_math_spans,
                _is_escaped as _is_escaped,
            )
        except ImportError:
            from binder.cli.core.validation_types import (
                ASSIGN_PATTERN as ASSIGN_PATTERN,
                CANONICAL_INLINE_SUFFIXES as CANONICAL_INLINE_SUFFIXES,
                CELL_END_PATTERN as CELL_END_PATTERN,
                CELL_START_PATTERN as CELL_START_PATTERN,
                CITATION_BRACKET_PATTERN as CITATION_BRACKET_PATTERN,
                CITATION_REF_PATTERN as CITATION_REF_PATTERN,
                CLASS_DEF_PATTERN as CLASS_DEF_PATTERN,
                EXCLUDED_CITATION_PREFIXES as EXCLUDED_CITATION_PREFIXES,
                GRID_TABLE_SEP_PATTERN as GRID_TABLE_SEP_PATTERN,
                INLINE_EXPR_PATTERN as INLINE_EXPR_PATTERN,
                INLINE_REF_PATTERN as INLINE_REF_PATTERN,
                LATEX_OPERATOR_AFTER_PATTERN as LATEX_OPERATOR_AFTER_PATTERN,
                TUPLE_ASSIGN_PATTERN as TUPLE_ASSIGN_PATTERN,
                ValidationIssue as ValidationIssue,
                ValidationRunResult as ValidationRunResult,
                _check_catalog as _check_catalog,
                _inline_math_spans as _inline_math_spans,
                _inline_python_latex_operator_warnings as _inline_python_latex_operator_warnings,
                _inline_python_math_spans as _inline_python_math_spans,
                _is_escaped as _is_escaped,
            )

console = Console()


SELF_XREF_SPAN_RE = re.compile(
    r"@[Ss]ec(-[a-zA-Z0-9_-]+)\s+(?:through|to)\s+@[Ss]ec(-[a-zA-Z0-9_-]+)"
)

# Strict notation (2026-10-08). Volumes whose conversion to registry macros is
# finished. For them, notation rows must be used by a chapter (not only by the
# notation chapter's own notes), and no chapter may use two different symbols
# that render alike. Add a volume here when its conversion lands.
STRICT_CONVERTED_VOLUMES: set = {"vol1", "vol2", "vol3", "vol4"}
# Volumes whose chapters are held to one letter, one meaning (check notation
# --scope collisions). Separate from conversion: resolving a collision changes
# what readers see, so each volume joins after an editorial pass.
COLLISION_CHECKED_VOLUMES: set = {"vol1", "vol2", "vol3", "vol4"}
# Iron-law rows every volume's notation chapter must carry, used or not.
CORE_REQUIRED_ROWS = {r"\Bandwidth", r"\DataVolume", r"\EfficiencyHw", r"\Latency", r"\Operations", r"\PeakRate"}


def _import_audit_module(module_path: str):
    """Import a module from the ``audit`` package under ``binder/tools``.

    That package imports itself as top-level ``audit``, so ``binder/tools``
    must be on sys.path first.
    """
    import importlib

    tools_root = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_root not in sys.path:
        sys.path.insert(0, tools_root)
    return importlib.import_module(module_path)


def _import_check_module(name: str):
    """Import ``cli/checks/<name>.py`` under the active package layout."""
    import importlib

    pkg = __package__ or ""
    candidates: List[str] = []
    if pkg.endswith(".commands"):
        candidates.append(f"{pkg[:-len('.commands')]}.checks.{name}")
    elif pkg == "commands":
        candidates.append(f"checks.{name}")
    for prefix in ("binder.cli.checks", "cli.checks", "checks"):
        mod_path = f"{prefix}.{name}"
        if mod_path not in candidates:
            candidates.append(mod_path)
    last_exc: Optional[ImportError] = None
    for mod_path in candidates:
        try:
            return importlib.import_module(mod_path)
        except ImportError as exc:
            last_exc = exc
    raise last_exc  # pragma: no cover


# LATEX_ADJACENT_PATTERN checks were retired from validate_inline_refs.py along
# with mlsysim.fmt's MarkdownStr migration. They had been guarding against
# Quarto's auto-escape silently corrupting commas and decimals inside $..$ math
# mode — a bug class that no longer exists now that fmt() returns a Markdown-
# rendering string that bypasses the escape. See mlsysim/mlsysim/fmt.py and
# the project math rules.

LABEL_DEF_PATTERNS = {
    "Figure": [
        re.compile(r"\{#(fig-[\w-]+)"),              # {#fig-xyz ...}
        re.compile(r"#\|\s*label:\s*(fig-[\w-]+)"),  # #| label: fig-xyz
        re.compile(r"%%\|\s*label:\s*(fig-[\w-]+)"), # %%| label: fig-xyz (Jupyter)
    ],
    "Table": [
        re.compile(r"\{#(tbl-[\w-]+)"),              # {#tbl-xyz}
        re.compile(r"#\|\s*label:\s*(tbl-[\w-]+)"),  # #| label: tbl-xyz
    ],
    "Section": [
        re.compile(r"\{#(sec-[\w-]+)"),              # {#sec-xyz}
        re.compile(r"^id:\s*(sec-[\w-]+)"),          # YAML id: sec-xyz
    ],
    "Equation": [re.compile(r"\{#(eq-[\w-]+)")],     # {#eq-xyz}
    "Listing": [
        re.compile(r"\{#(lst-[\w-]+)"),              # {#lst-xyz ...}
        re.compile(r"#\|\s*label:\s*(lst-[\w-]+)"),  # #| label: lst-xyz
    ],
    # `alg-` is Quarto's native algorithm float; `algo-` is the
    # mlsysbook-ext/pseudocode extension's prefix (native @alg- collides with
    # Quarto's algorithm theorem env and FATALs the build, so the book uses
    # @algo-). Accept both, including the pseudocode chunk-option label form.
    "Algorithm": [
        re.compile(r"\{#(algo?-[\w-]+)"),              # {#alg-xyz} / {#algo-xyz}
        re.compile(r"#\|\s*label:\s*(algo?-[\w-]+)"),  # #| label: algo-xyz (pseudocode ext)
    ],
}
LABEL_REF_PATTERN = re.compile(r"@((?:[Ff]ig|[Tt]bl|[Ss]ec|[Ee]q|[Ll]st|[Aa]lgo|[Aa]lg)-[\w-]+)")
# Pseudocode algorithm label declared as a chunk option inside a ```pseudocode
# fence (`#| label: algo-xyz`). Harvested even inside code fences so @algo-
# references resolve (see _run_unreferenced_labels). Accepts alg-/algo-.
PSEUDOCODE_LABEL_PATTERN = re.compile(r"#\|\s*label:\s*(algo?-[\w-]+)")

# Captionless float baseline: per-file counts of pre-existing violations
# grandfathered when the caption-required / label-required scopes landed.
# A commit that increases any per-file count fails the check; a commit that
# *decreases* a count is fine (debt going down). Regenerate with:
#   ./binder/binder check tables --scope caption-required --update-baseline
CAPTIONS_BASELINE_PATH = resolve_baseline_path(
    default_repo_root(), "captions_baseline.json"
)

# Existing bibliography citations inside scaffolding blocks. New citations in
# Purpose, learning objectives, or takeaways fail `refs.scaffold-citations`.
SCAFFOLD_CITATION_BASELINE_PATH = resolve_baseline_path(
    default_repo_root(), "scaffold_citation_baseline.json"
)


@dataclass(frozen=True)
class Scope:
    """One scope inside a binder check group.

    A "scope" is a single check that lives inside a group (e.g.
    `refs.citations`, `prose.contractions`). Scopes are the unit of dispatch:
    `./binder/binder check refs --scope citations` runs one. `./binder/binder check refs`
    runs every scope flagged `default=True`. Pre-commit consumes the
    `default=True` set; ad-hoc audits opt into everything via
    `./binder/binder check refs --all-scopes`.

    Why this matters: as the corpus matures, new scopes get added in a
    "warning-only / not-yet-clean" state. Marking them `default=False`
    lets them ship without blocking commits, while still being runnable
    on demand. Flip to `default=True` once dev is clean for that scope.
    """

    name: str
    runner: str
    default: bool = True
    note: str = ""


class ValidateCommand:
    """Native `binder check` command group (also available as `binder validate`).

    The hierarchy is:
        binder check <group>                  # all default=True scopes
        binder check <group> --scope <name>   # one specific scope
        binder check <group> --all-scopes     # every scope (incl. default=False)

    The `default` flag on each Scope encodes "is this scope curated for the
    pre-commit/CI baseline today." That is the *only* concept the YAML and CI
    need to know about. Adding a new check is therefore three things:

        1. Add a `_run_<scope>` method below that returns a ValidationRunResult.
        2. Add a `Scope("<name>", "_run_<scope>", default=...)` entry to the
           appropriate group below. Use `default=False` when the scope still
           fails on dev or is intentionally opt-in (slow, heavy, manual).
        3. If the scope needs new flags, add them to the argparse block in
           `run()` and dispatch them in `_run_group`.

    Structured fix output (REQUIRED for every ValidationIssue). The check
    output is consumed by automated fixers via `binder check <group> --json`,
    so each issue must be machine-fixable on its own:
        - `file` + `line`  — exact location.
        - `code`           — a stable snake_case identifier (never reword it;
                             tools key on it).
        - `suggestion`     — the EXACT fix as `"<wrong> → <right>"`. Always set
                             it when the fix is deterministic. When it needs
                             human judgment (e.g. a prose range), still give the
                             best concrete form and say so in `message`; never
                             leave callers with only "fix this".
        - `context`        — the surrounding text so a fixer can locate the
                             span within the line.
    The human-readable text and `--json` both render from the same
    ValidationIssue, so populating `suggestion` serves both.

    No new pre-commit hook needed. Pre-commit runs `./binder/binder check <group>`
    and picks up the new scope automatically once it is `default=True`.

    Group catalogue:
        cli        — public Binder command contract (help/error shape)
        refs       — refs / citations / cross-refs hygiene
        labels     — duplicate labels, orphaned/unreferenced labels
        headers    — section header IDs and headline-case policy
        bib        — bibliography (.bib) hygiene + canonical forms
        footnotes  — definition-shape, placement, integrity, cross-chapter, capitalization
        figures    — captions/alt-text, float flow, image files
        markup     — low-level markup (patterns, div fences, dropcaps)
        prose      — prose style (contractions, dup words, ASCII, ...)
        punctuation — em-dash, slash, vs., e.g./i.e., en-dash ranges
        numbers    — units / percent / binary units / currency notation
        math       — \\times spacing, attr-leaks, render-audit (manual)
        structure  — heading levels, H2 landings, parts, Purpose-unnumbered
        code       — python-echo, _str/_math LaTeX leak, LEGO dead code
        tables     — grid → pipe, table content
        listings   — code listings carry lst-cap when labeled
        index      — \\index{} placement, anti-patterns, tag-placement, xrefs
        images     — file formats, externals, SVG well-formedness
        json       — JSON syntax
        units      — physics-engine unit conversion tests
        notation   — iron-law symbol consistency (BW, R_peak, L_lat, D_vol)
        spelling   — prose + TikZ spell checks (requires aspell)
        epub       — source hygiene, smoke checks, epubcheck (built)
        pdf        — post-build PDF cross-ref / leak scan (built artifact)
        registry   — constants → registry migration gates
        sources    — source citation patterns
        references — bibliography vs. academic DBs (hallucinator; slow)
        content    — content tree (shared/, frontmatter/ required)
        all        — every group above
    """

    # Single source of truth for the group → scopes hierarchy.
    # Order within each group: cheaper / earlier checks first, since later
    # scopes typically build on earlier ones (e.g. labels.duplicates before
    # labels.orphans). default=False scopes are listed alongside their kin
    # so the file reads as a complete map of what *could* run.
    GROUPS: Dict[str, List[Scope]] = {
        "cli": [
            Scope("contract", "_run_cli_contract",
                  note="public Binder command contract"),
            Scope("volume-entrypoints", "_run_volume_entrypoints", default=True,
                  note="canonical entry-point copies preserve includes, provenance, and selective-build state"),
            Scope("binder-canonical", "_run_binder_canonical",
                  note="book-content pre-commit hooks must dispatch through ./binder/binder",
                  default=True),
            Scope("boundary", "_run_binder_boundary", default=True,
                  note="verify binder/ contains no book data, legacy paths, or repo2docker collisions"),
        ],
        "refs": [
            # All Volume IV Python cells are syntax-checked in the curated refs gate.
            Scope("python-syntax", "_run_python_syntax", default=True),
            # inline-python + self-ref currently fail on dev (corpus debt).
            # Runnable on demand via --scope or --all-scopes.
            Scope("inline-python", "_run_inline_python", default=False),
            Scope("cross-refs", "_run_refs"),
            Scope("citations", "_run_citations"),
            Scope("scaffold-citations", "_run_scaffold_citations",
                  note="no bibliography citations in Purpose, learning objectives, or takeaways; current debt baseline-ratcheted"),
            Scope("duplicate-year", "_run_duplicate_citation_year",
                  note='"[@foo1964] (1964)" — redundant year after citation'),
            Scope("duplicate-key", "_run_duplicate_citation_key",
                  note='"[@k; @k]" or "[@k] [@k]" — same-key citeproc dup'),
            Scope("manual-bracket", "_run_manual_bracket_citation",
                  note='*et al.*(…) — manual attribution next to [@k]'),
            Scope("principles", "_run_principle_refs",
                  note="principles use #pri-* IDs and Principle \\ref{pri-*}"),
            # inline scope is run with --check-patterns OFF in the curated set
            # (matches former pre-commit hook). Pattern hazards still live in
            # the corpus; opt in with --check-patterns when cleaning them up.
            Scope("inline", "_run_inline_refs"),
            Scope("self-ref", "_run_self_referential", default=False),
            Scope("capitalized", "_run_mitpress_capitalized_refs",
                  note='"chapter 12" lowercase in prose (§10.3.2)'),
            Scope("xref-case", "_run_xref_sentence_start_case",
                  note="@-prefix casing must match sentence position: @Fig- at a sentence start, @fig- mid-sentence (both directions; sec/fig/tbl/eq/lst/alg)"),
            Scope("callout-ref-noun", "_run_callout_ref_noun",
                  note="\\ref{} to a custom callout prints a bare number; a noun (notebook, principle, lighthouse, ...) must precede it"),
            Scope("margin-pointers", "_run_margin_pointers",
                  note="margin pointers cite exactly one same-volume @sec- label; arrow matches direction (↩ earlier chapter, ↪ later chapter or appendix) and wording; one pointer per target per chapter"),
            Scope("callout-ref-form", "_run_callout_ref_form",
                  note="custom numbered callouts (dfn/exmp/nbk/pri/... from custom-numbered-blocks.yml) are referenced with \\ref{id}, never @id"),
            Scope("redundant-xref-prefix", "_run_redundant_xref_prefix",
                  note="no redundant section/chapter/table/figure nouns before @-crossrefs"),
            Scope("unlinked-prose-refs", "_run_unlinked_prose_refs",
                  note="hardcoded Appendix A / Section 3.1 / Chapter 2 in prose must use @sec- cross-references"),
            Scope("cross-volume-epub-refs", "_run_cross_volume_epub_refs",
                  note="cross-volume targets defined in another volume but missing from this volume's TOC break EPUB builds"),
        ],
        "labels": [
            # duplicates and orphans are both curated. Without type flags,
            # duplicates checks figures, tables, listings, and equations
            # (sections have legitimate dup-key collisions in WIP chapters);
            # orphans checks every label type in every volume. fig-labels
            # currently fails (corpus debt) so it stays default=False.
            Scope("duplicates", "_run_duplicate_labels"),
            Scope("orphans", "_run_unreferenced_labels"),
            Scope("fig-labels", "_run_fig_label_underscores", default=False),
            # Added 2026-11-20: an HTML comment between a {#fig-} div opener and
            # its image makes Quarto put the image inside \caption{}, which
            # fails the PDF ("Missing number, treated as zero"); Vol III
            # 06_long_term_memory hit it. Put such comments above the div.
            Scope("fig-div-comment", "_run_fig_div_comment",
                  note="no HTML comment between a {#fig-} div opener and its image"),
        ],
        "headers": [
            # ids: vol1 complete; opt-in scope for vol2/3/4 as sections are finalized.
            Scope("ids", "_run_headers", default=False),
            Scope("case", "_run_mitpress_heading_case",
                  note="MIT Press headline-case (§10.3.1)"),
            Scope("blank-before", "_run_heading_blank_before",
                  note="a heading or fenced div needs a blank line before it, or Pandoc folds it into the paragraph and its {#sec-}/{#fig-} anchor is lost"),
            Scope("unnumbered-target", "_run_unnumbered_sec_targets",
                  note="@sec- refs to a section of an .unnumbered page render as ?@sec in the PDF; name the page in words instead"),
        ],
        "bib": [
            Scope("hygiene", "_run_bib_hygiene"),
            Scope("style", "_run_bib_style",
                  note="baseline-ratcheted metadata style: title case, author initials, venues, publishers"),
            Scope("integrity", "_run_bib_integrity",
                  note="volume-scoped citation resolution: no missing keys or cross-volume leaks"),
            Scope("orphans", "_run_bib_orphans", default=False,
                  note="unused entries in volume BibTeX files; opt-in because current bibs retain legacy/canonical background"),
            # key-content fails on dev (legacy keys grandfathered).
            # Was never wired to pre-commit; default=False preserves status quo.
            Scope("key-content", "_run_bib_key_content", default=False),
            # key-year: ERRORS-ONLY subset of key-content (key year vs entry year,
            # >1yr gap = silent citation corruption). Gated at pre-commit; the
            # surname WARNINGS (intentional project-name keys) stay opt-in above.
            Scope("key-year", "_run_bib_key_year",
                  note="key year must match entry year (errors-only; pre-commit gate)"),
            # duplicate-keys: two entries sharing a citekey -> ambiguous citation.
            Scope("duplicate-keys", "_run_bib_duplicate_keys",
                  note="every citekey must be unique across the bibliography"),
            # links: every doi/url field must resolve (MIT Press "confirm all
            # URLs"). Network-bound -> opt-in, not a pre-commit gate.
            Scope("links", "_run_bib_links", default=False,
                  note="DOI/URL liveness: every locator resolves (network; opt-in)"),
            # verify: cryptographic ledger & primary database verification.
            # Network-bound and opt-in.
            Scope("verify", "_run_bib_verify", default=False,
                  note="cryptographic ledger & primary database verification (opt-in)"),
        ],
        "footnotes": [
            Scope(
                "definition-shape",
                "_run_footnote_definition_shape",
                note="bold head + colon per book-prose §5 (shapes S1–S5)",
                default=False,
            ),
            Scope("placement", "_run_footnote_placement"),
            Scope("integrity", "_run_footnote_refs"),
            Scope("cross-chapter", "_run_footnote_cross_chapter", default=False),
            Scope("capitalization", "_run_footnote_capitalization"),
            Scope("slug-taxonomy", "_run_footnote_slug_taxonomy",
                  note="canonical 3-token / 2-hyphen fn-topic-slug format"),
            Scope("silence-rule", "_run_footnote_silence_rule",
                  note="no elementary SI or CS 101 gloss definitions"),
            Scope("physical-units", "_run_footnote_physical_units",
                  note="physical unit capitalization (e.g. pJ/bit vs PJ/bit)"),
            Scope("sentence-count", "_run_footnote_sentence_count",
                  note="enforce <= 3 sentences per footnote definition (Litmus Gate 4)"),
            Scope("lead-in-capitalization", "_run_footnote_lead_in_colon_capitalization",
                  note="CMOS §6.63 / §14.19 bold lead-in colon capitalization"),
        ],
        "figures": [
            Scope("captions", "_run_figures"),
            Scope("explore-bindings", "_run_explore_bindings", default=False,
                  note="check Explore enrollments and player digests before rendering"),
            Scope("caption-heads", "_run_mitpress_caption_head_style",
                  note="fig-cap/tbl-cap/lst-cap use **Bold Title**: Explanation"),
            Scope("div-syntax", "_run_figure_div_syntax"),
            Scope("label-required", "_run_figure_label_required",
                  note="![](...) markdown images in body prose need {#fig-X}"),
            Scope("margin-caption-required", "_run_margin_caption_required",
                  note=".column-margin figures need a one-line italic *caption*"),
            # flow: deferred to copyeditor's PDF layout pass (2026-05-03).
            # The "near first reference" heuristic conflicts with the
            # repositioning the copyeditor does to balance pages in print.
            # Re-enable when we own figure placement again.
            Scope("flow", "_run_float_flow", default=False),
            Scope("files", "_run_images"),
            Scope("alt-text-style", "_run_mitpress_alt_text_style",
                  note="alt-text follows body-prose rules (§10.12)"),
            # Added 2026-10-13: matplotlib figures are scaled to the text block,
            # so printed text = font size x (text width / cropped image width).
            # vol2 canvases drifted from 0.62x to 1.04x with no check failing.
            # Default=False because it executes every chapter's python cells.
            # Enforced instead by two pre-commit hooks (2026-10-13, all four
            # volumes at 0): book-check-figure-print-scale on changed chapters,
            # and book-check-figure-print-scale-all when the style changes.
            Scope("print-scale", "_run_figure_print_scale", default=False,
                  note="matplotlib body figures print at 0.80-1.05x, text >= 9 pt, styled"),
            Scope("data-provenance", "_run_figure_data_provenance",
                  note="Tier-2 data/*.csv, load_series() consumers, and Frictionless manifest seal"),
            Scope("cell-provenance", "_run_figure_cell_provenance",
                  note="matplotlib #fig-* cell header Provenance: lineage and measured-receipt guard"),
        ],
        # ------------------------------------------------------------------
        # Semantic check groups: classify checks by WHAT is validated
        # (markup patterns, prose style, punctuation, numbers, math, etc.),
        # not by where-the-rule-came-from. A rule's provenance belongs in
        # a comment, not a command name — hence no `mitpress-` prefix on
        # scopes. See the project prose style guide for style provenance.
        # ------------------------------------------------------------------
        "markup": [
            Scope("patterns", "_run_rendering",
                  note="low-level markup (backticks, dollar signs, asterisks)"),
            Scope("prose-leaks", "_run_prose_tex_leaks",
                  note="LaTeX ties (0.85~million) and a math closer glued to a digit (128$\\times$32) in Markdown prose"),
            Scope("list-spacing", "_run_markdown_list_spacing",
                  note="blank line required between bold lead-in paragraphs and lists"),
            Scope("div-fences", "_run_div_fences",
                  note=":::/ :::: balance and form"),
            Scope("callouts", "_run_callout_structure",
                  note="supported callout types, titles, and attributes"),
            Scope("callout-title-hygiene", "_run_callout_title_hygiene",
                  note="callout title presence, generic titles, trailing periods, and @-ref leaks"),
            Scope("callout-title-case", "_run_callout_title_case",
                  note="callout title attribute sentence-case compliance"),
            Scope("unclosed-html-comments", "_run_unclosed_html_comments",
                  note="unclosed <!-- HTML comment tags that silently swallow prose"),
            # Added 2026-10-11 (vol1 streamline): `\mbox{`{python} x`}` in
            # prose is raw LaTeX, so the HTML build drops the computed value
            # entirely (ch2, ch4, ch16 each lost a number this way).
            # Added 2026-10-11: \\ref{nbk-...} to a callout defined in another
            # chapter renders as raw LaTeX in the per-chapter HTML build.
            Scope("cross-chapter-callout-ref", "_run_cross_chapter_callout_ref",
                  note="\\ref{} to a notebook/war-story/checkpoint defined in another file renders raw in HTML; point to its section instead"),
            Scope("raw-tex-inline-value", "_run_raw_tex_inline_value",
                  note="raw LaTeX box (\\mbox/\\hbox/\\makebox) around an inline {python} value hides it from HTML"),
            # default=False until vol2 narrative callouts are normalized to the
            # same schema vol1 uses; flip to True once `--scope callout-schema`
            # is clean on dev for both volumes.
            Scope("callout-schema", "_run_callout_schema", default=False,
                  note="per-type bold-label structure (war-story = Context/Mechanism/Impact/Fix/Systems lesson, per callouts.md)"),
            Scope("dropcaps", "_run_dropcaps"),
        ],
        "prose": [
            # Added 2026-08-14. A tone-audit pass left two sentences starting
            # with a lowercase word and introduced nine banned meta-openers;
            # nothing in the gate set noticed. See cli/checks/prose_integrity.
            Scope("sentence-start", "_run_sentence_start",
                  note="a sentence must not start with a lowercase word"),
            Scope("manual-et-al", "_run_manual_et_al",
                  note="hand-typed 'Author et al.' — use narrative @key"),
            Scope("underscore-italics", "_run_underscore_italics",
                  note="underscores are reserved for the Purpose hook"),
            Scope("standalone-prose", "_run_standalone_prose",
                  note="no series-dependent volume naming ('this volume', 'Volume I-IV')"),
            Scope("contractions", "_run_mitpress_contractions",
                  note='no "can\'t", "it\'s" in body prose'),
            Scope("spelling-dict", "_run_mitpress_spelling_dict",
                  note="canonical spellings (§10.7): trade-off, dataset, data center, Wi-Fi, …"),
            Scope("duplicate-words", "_run_duplicate_words"),
            # Added 2026-10-13 after "ledger" was removed from all four books.
            Scope("coined-nouns", "_run_coined_nouns",
                  note='no "ledger": name the record plainly (list, log, table, record)'),
            Scope("unblended-prose", "_run_unblended_prose",
                  note="space after period"),
            Scope("above-below", "_run_mitpress_above_below",
                  note='no "above"/"below" spatial refs'),
            Scope("self-referential-xref", "_run_mitpress_self_referential_xref",
                  note="no self-referential @sec- cross-references within their own section"),
            # ascii: corpus has many legitimate non-ASCII chars (em-dashes,
            # smart quotes from imports). Default=False until corpus-wide
            # ASCII pass lands.
            Scope("ascii", "_run_ascii", default=False),
            Scope("acknowledgements", "_run_mitpress_acknowledgements",
                  note="American spelling: Acknowledgments"),
            Scope("compound-prefix", "_run_mitpress_compound_prefix",
                  note="pre-/non- close-up (§10.8)"),
            Scope("concept-caps", "_run_mitpress_concept_term_capitalization",
                  note="iron law, memory wall lowercase (§10.3)"),
            Scope("abbreviation-first-use", "_run_mitpress_abbreviation_first_use",
                  note="expand abbreviations on first use (§10.5)"),
            Scope("latin-abbrevs", "_run_mitpress_latin_running_text",
                  note="viz./e.g./etc. in running text (§10.6)"),
        ],
        "punctuation": [
            Scope("emdash", "_run_mitpress_spaced_emdash",
                  note="word—word, no spaces", default=False),
            Scope("slash", "_run_mitpress_spaced_slash",
                  note="training/inference, no spaces", default=False),
            Scope("vs-period", "_run_mitpress_vs_period",
                  note="vs. not vs (§10.5)", default=True),
            Scope("eg-ie-comma", "_run_mitpress_eg_ie_comma",
                  note="comma after e.g./i.e. (§10.10)", default=True),
            Scope("hyphen-range", "_run_mitpress_hyphen_range",
                  note="en-dash for number ranges (§6.78)", default=True),
            Scope("quotes", "_run_mitpress_quote_punctuation",
                  note='periods and commas inside quotation marks per CMOS §6.9 (," and .")', default=True),
        ],
        "numbers": [
            Scope("unit-spacing", "_run_unit_spacing",
                  note="100 ms, not 100ms"),
            Scope("binary-units", "_run_binary_units",
                  note="GB/TB not GiB/TiB"),
            Scope("percent-spacing", "_run_percent_spacing",
                  note="no space before %"),
            Scope("percent-word-before", "_run_percent_word_before",
                  note="digits before 'percent', not spelled-out words (5 percent not five percent)"),
            Scope("percent-in-captions", "_run_mitpress_percent_in_captions",
                  note="spell out 'percent' in captions"),
            Scope("percent-in-tables", "_run_mitpress_percent_in_tables",
                  note="use % symbol inside tables, not the word 'percent'"),
            Scope("percent-in-prose", "_run_mitpress_percent_in_prose",
                  note="spell out 'percent' in body prose, not the % symbol"),
            Scope("currency", "_run_currency_style",
                  note="use $ in content; USD defined once in notation"),
            Scope("rendered-currency", "_run_rendered_currency_style",
                  note="post-render USD/$$/raw-LaTeX currency artifacts",
                  default=False),
        ],
        "math": [
            Scope("times-spacing", "_run_times_spacing",
                  note="space after $\\times$"),
            Scope("times-product-spacing", "_run_times_product_spacing",
                  note="space before $\\times$ after inline code"),
            Scope("attr-leaks", "_run_attr_latex_leaks",
                  note="LaTeX in title=/fig-cap/tbl-cap/fig-alt/tbl-alt"),
            Scope("canonical", "_run_math_canonical",
                  note="fmt-family + _str/_math/_eq/_frac suffix discipline (LEGO)"),
            Scope("prose-contract", "_run_fmt_prose_contract",
                  note="formatter-owned glyphs/units are not duplicated in prose"),
            # Added 2026-05-26: blocklist for banned suffix= values in fmt()
            # calls (wrong unit conventions like TFLOPS, Gbps, etc.).
            Scope("suffix-consistency", "_run_suffix_consistency",
                  note='banned suffix= values (TFLOPS, Gbps, etc.)'),
            Scope("multiplier-style", "_run_math_multiplier_style",
                  note="body-prose multiplier suffixes, Unicode ×, product spacing",
                  default=False),
            # Typed-formatter migration gate: value-kind (percent/multiplier/
            # percentage-points/count-scale) must be a typed formatter, not a
            # free-text suffix= on fmt()/fmt_int(). default=False until the
            # corpus migration completes; flip to gate on pre-commit.
            Scope("suffix-semantics", "_run_fmt_semantic_suffix",
                  note="value-kind in suffix= must be a typed formatter",
                  default=False),
            # Added 2026-08-13: catches math that cannot compile (bare
            # \left}/\right}, unbalanced escaped braces, odd `$` counts). A
            # cleanup script corrupted 38 sites across both volumes and every
            # existing gate passed; see _run_latex_balance.
            Scope("latex-balance", "_run_latex_balance",
                  note="unbalanced $, bare \\left}/\\right}, unclosed \\{, $ split around {python}"),
            # render-audit builds every chapter (~10 min). Manual stage only;
            # default=False ensures `binder check math` stays under 1s.
            Scope("render-audit", "_run_math_render_audit", default=False),
        ],
        "structure": [
            Scope("concept-maps", "_run_concept_maps",
                  note="validate concept-map YAML files and frontmatter wiring"),
            # 2026-10-12: forward touches (a concept used before its owning
            # chapter) are a sculpting worklist, so they stay out of the gate.
            Scope("concept-order", "_run_concept_order", default=False,
                  note="concepts used before their owning chapter (schema v2 maps)"),
            Scope("heading-levels", "_run_heading_levels",
                  note="H1→H2→H3 hierarchy"),
            Scope("h2-landings", "_run_h2_landings",
                  note="## sections need prose before ### subsections"),
            # 2026-10-13: two chapter renumberings (vol2 swap, vol3 split) left
            # number-offset stale, so chapters printed the wrong number and no
            # check noticed. The offset must equal the NN_ folder prefix minus one.
            Scope("number-offset", "_run_number_offset",
                  note="chapter number-offset matches its NN_ folder"),
            # 2026-10-13: a top-level `number-sections: false` added to the
            # volume entry files for the HTML landing page became book-wide
            # metadata in the PDF, so every chapter went unnumbered and every
            # figure printed as 0.x. Entry files may only switch it off for HTML.
            Scope("pdf-entry-numbering", "_run_pdf_entry_numbering",
                  note="volume PDF entry files must not turn number-sections off book-wide"),
            Scope("parts", "_run_parts",
                  note="part keys valid"),
            Scope("purpose-unnumbered", "_run_purpose_unnumbered",
                  note="Purpose sections unnumbered"),
            Scope("purpose-stack", "_run_purpose_stack",
                  note="every chapter opens with Purpose section, architecture stack SVG, and hook question"),
            # Added 2026-08-17. purpose.md anti-pattern 8a: an appendix opens
            # with one unheaded orientation paragraph, never a chapter-style
            # Purpose heading or italic hook question. A sweep that reshaped the
            # openings finished vol1 but left three vol2 appendices behind.
            Scope("appendix-opening", "_run_appendix_opening_shape",
                  note="appendices open with an unheaded orientation paragraph, "
                       "not a Purpose heading or hook question"),
        ],
        "code": [
            Scope("exec", "_run_code_exec",
                  note="execute all {python} cells to verify zero runtime errors", default=True),
            Scope("inline-order", "_run_inline_ref_order",
                  note="inline {python} references must not appear before their defining cell"),
            Scope("python-echo", "_run_python_echo",
                  note="echo: false on python blocks"),
            Scope("str-latex-leak", "_run_str_latex_leak",
                  note="*_str exports must not contain raw LaTeX"),
            Scope("lego-dead-code", "_run_lego_dead_code",
                  note="LEGO variables defined but never referenced"),
            Scope("lego-prose-literals", "_run_lego_prose_literals",
                  note="hardcoded numbers in callout walkthroughs that share {python} refs"),
            Scope("lego-prose-units", "_run_lego_prose_units",
                  note="unit/currency tokens after {python} *_str refs", default=False),
            Scope("rendered-doubled-words", "_run_rendered_doubled_words",
                  note="doubled words visible only after {python} substitution "
                       "(executes cells; no Quarto build)", default=False),
            Scope("lego-load-pint", "_run_lego_load_pint",
                  note="physical *_value assignments must use ureg/registry", default=False),
            Scope("lego-equations", "_run_lego_equations",
                  note="A/B=C prose lines must match computed values", default=False),
            Scope("lego-units", "_run_lego_units",
                  note="LEGO unit discipline (fail on new findings above baseline)", default=True),
            # Added 2026-08-17 after a pass that hand-tightened stage-3 guards
            # across ~15 chapters (46f6f80d, and the fix(...) run that followed).
            # lego.md forbids a guard that only proves a value exists or is
            # positive: it passes even when a registry change invalidates the
            # prose claim it is supposed to protect. Opt-in until the existing
            # occurrences are retired, then flip to default=True.
            Scope("lego-guard-strength", "_run_lego_guard_strength",
                  note="stage-3 check() guards must bound the prose claim, "
                       "not merely assert existence or positivity", default=False),
            Scope("lego-cell-architecture", "_run_lego_cell_architecture",
                  note="single-class and class-first placement invariants", default=False),
            Scope("lego-stage4-purity", "_run_lego_stage4_purity",
                  note="Stage 4 (OUTPUT) contains strictly display string assignments", default=False),
            # Added 2026-05-26: \\${python} collision — escaped dollar before
            # {python} silently fails to render; correct form is \\$\\`{python}.
            Scope("python-dollar-collision", "_run_python_dollar_collision",
                  note="\\${python} collision — escaped dollar silently kills inline expr"),
            # Added 2026-05-26: scan built HTML for literal {python} text that
            # leaked through Quarto (expression failed to evaluate). Requires
            # a prior html-audit build. Default=False (opt-in audit).
            Scope("rendered-python-leak", "_run_rendered_python_leak",
                  note="literal {python} leaked into rendered HTML", default=False),
        ],
        "tables": [
            Scope("grid-tables", "_run_grid_tables",
                  note="prefer pipe tables"),
            Scope("content", "_run_table_content",
                  note="bare pipes, fracs, HTML entities"),
            Scope("caption-required", "_run_table_caption_required",
                  note="body-prose pipe tables need : caption {#tbl-X}"),
            Scope("caption-position", "_run_table_caption_position",
                  note="pipe-table captions belong below the table"),
            Scope("caption-orphan", "_run_table_caption_orphan",
                  note="caption between two `:::` closes breaks EPUB"),
            Scope("caption-detached", "_run_table_caption_detached",
                  note="prose between pipe table and its `: caption {#tbl-}` breaks xref"),
            # Added 2026-08-17. auto-tblwidth.md and layout.md both require the
            # width vector to sum to 100. Restoring a copyeditor's PR wholesale
            # reintroduced four vectors summing to 110, which had previously been
            # normalized; nothing caught it because nothing was looking.
            Scope("colwidths-sum", "_run_table_colwidths_sum",
                  note="tbl-colwidths vectors must sum to 100"),
        ],
        "listings": [
            # Listings in this book always use ::: {#lst-X lst-cap="..."} divs.
            # caption-required enforces that any #lst- label carries an
            # lst-cap (matching the figure/table caption-head convention).
            Scope("caption-required", "_run_listing_caption_required",
                  note="any #lst- listing must carry lst-cap=..."),
        ],
        "index": [
            Scope("placement", "_run_indexes",
                  note='\\index{} not inline with headings/callouts'),
            # Migrated 2026-05-06: was binder/tools/audit/index/check_anti_patterns.py
            Scope("anti-patterns", "_run_index_anti_patterns",
                  note="anti-patterns from the project index rules §9"),
            # Migrated 2026-05-06: was binder/tools/audit/index/check_tag_placement.py
            Scope("tag-placement", "_run_index_tag_placement",
                  note='\\index{} not inside **bold**, *italic*, `code`, or headings'),
            # Migrated 2026-05-06: was binder/tools/audit/index/check_xref_resolves.py
            Scope("xref-resolves", "_run_index_xref_resolves",
                  note="every |see / |seealso target resolves to a real main entry"),
            # Added 2026-05-17: catches \index{} inside Python code fences,
            # $..$ / $$..$$ math, and fig-cap/fig-alt/tbl-cap/lst-cap/title=
            # attribute strings. Complements `placement` (which checks
            # heading/div/footnote adjacency).
            Scope("forbidden-contexts", "_run_index_placement_contexts",
                  note='\\index{} not inside code / math / attribute strings'),
            Scope("encap-conflicts", "_run_index_encap_conflicts",
                  note="no direct \\index{X} and \\index{X|see{Y}} on same term"),
            Scope("bold-definitions", "_run_index_bold_definitions",
                  note="body-prose bold ⟺ \\index{!definition} co-location and uniqueness per emphasis-bold.md",
                  default=False),
        ],

        "images": [
            Scope("formats", "_run_image_formats"),
            Scope("external", "_run_external_images"),
            Scope("svg-xml", "_run_svg_wellformedness"),
            Scope("missing", "_run_missing_image_files",
                  note="every local image referenced in QMD must exist on disk"),
        ],
        "json": [
            Scope("syntax", "_run_json_syntax"),
        ],
        "units": [
            # Physics-engine unit tests. Heavyweight for pre-commit; runs in
            # under 5s today but is fundamentally a test suite, not a static
            # check. TODO: consider moving to CI.
            Scope("physics", "_run_unit_tests"),
            Scope("binary-in-output", "_run_binary_units_in_output",
                  note="only fmt_memory_capacity may take a binary unit; every other fmt_* leaks GiB/MiB/KiB/TiB into rendered prose"),
            Scope("hardware-version-form", "_run_hardware_version_form", default=False,
                  note="accelerator version naming must use one form book-wide (canonical: spaced, 'TPU v4'); default=False until the corpus is normalized"),
        ],
        "notation": [
            Scope("consistency", "_run_notation_consistency",
                  note="iron-law symbols (BW, R_peak, L_lat, D_vol)"),
            Scope("registry", "_run_notation_registry",
                  note="the notation files themselves: no extension redefines a core symbol, no file defines a symbol two ways"),
            Scope("coverage", "_run_notation_coverage",
                  note="bidirectional volume coverage: every macro used in a volume is defined in its notation.qmd, and every notation.qmd row is used in that volume"),
            Scope("forms", "_run_notation_forms",
                  note="banned notation forms inside math (\\mathrm subscripts, P(.) probability, bare O(.) big-O, per-volume transpose, raw thousands commas); default since 2026-10-01, when vol1-4 reached zero"),
            Scope("strict", "_run_notation_strict",
                  note="every symbol in math is a registered macro; ratchet: no new raw symbol beyond the baseline (books/config/binder/baselines/notation_strict_baseline.json)"),
            Scope("collisions", "_run_notation_collisions",
                  note="no top-level section of a chapter in COLLISION_CHECKED_VOLUMES uses two different symbols that render alike"),
            Scope("conventions", "_run_notation_conventions",
                  note="every registry entry follows the naming and field conventions (mlsysim/mlsysim/notation/data/README.md)"),
        ],
        "spelling": [
            # Both scopes require aspell. Heavy and not part of pre-commit
            # today. Default=False until aspell is on every contributor box.
            Scope("prose", "_run_spelling_prose", default=False),
            Scope("tikz", "_run_spelling_tikz", default=False),
        ],
        "epub": [
            # Fast source-level invariants (<1s across SVGs + .bib).
            # Suitable for pre-commit.
            Scope("hygiene", "_run_epub_hygiene"),
            # Reader-compatibility smoke checks against the built EPUB.
            # Requires a prior epub build under _build/epub-vol*/.
            # Default=False because it presupposes a build step.
            Scope("smoke", "_run_epub_smoke", default=False),
            # Full W3C epubcheck validation. Requires epubcheck + JRE,
            # slow (~30s per volume). CI-only.
            Scope("epubcheck", "_run_epubcheck", default=False),
        ],
        "pdf": [
            Scope("compression-contract", "_run_pdf_compression_contract", default=False,
                  note="lossless compression preserves rendered pages and document navigation; requires PyMuPDF and pytest"),
            # Scans the built _build/pdf-volN/ artifact. Volumes come from
            # --volN (or the --path volume); with neither, vol1 and vol2.
            Scope("verify", "_run_pdf_verify"),
            # Narrow rendered-PDF counter regression gate. Useful after
            # chapter-only builds, where full cross-reference verification can
            # be noisy because other chapters are intentionally absent.
            Scope("numbering", "_run_pdf_numbering"),
            # Narrow rendered-layout gate for table/prose crowding. Useful
            # after chapter-only builds where `verify` can be noisy.
            Scope("table-spacing", "_run_pdf_table_spacing"),
            Scope("purpose-overflow", "_run_pdf_purpose_overflow", default=False,
                  note="chapter Purpose must fit on its opener page in rendered PDF"),
            # Added 2026-05-26: scan PDF text for "UserWarning" strings that
            # may indicate a Python warning leaked into the rendered output.
            # Default=False — post-build audit, not a pre-commit gate.
            Scope("pdf-warnings", "_run_pdf_warnings", default=False),
            # Added 2026-10-01: figure text measured in the PRINTED PDF. The palette
            # rules' "8 px" SVG floor prints at 3-5 pt once a 680-1060 px canvas is
            # scaled to the text block; most vol2-4 SVGs and many matplotlib figures
            # print below 6 pt. Default=False until the figures are resized.
            Scope("figure-font-floor", "_run_pdf_figure_font_floor", default=False,
                  note="text on figure pages printing below 6 pt (excludes math fonts)"),
        ],
        "registry": [
            Scope("sources", "_run_registry_sources",
                  note="QMD LEGO cells: banned legacy constant/registry imports"),
            Scope("tests", "_run_registry_tests",
                  note="mlsysim pytest registry gate tests"),
            Scope("appendix", "_run_registry_appendix",
                  note="appendix LEGO cells exec against live registry"),
            Scope("anchors", "_run_registry_anchors",
                  note="paper anchor validation"),
        ],
        "sources": [
            Scope("citations", "_run_sources"),
            # Case studies must cite a source that resolves in their volume
            # bibliography. Errors block; the missing-Provenance warning is
            # opt-in so it never blocks, matching the original script.
            Scope("case-studies", "_run_case_study_sources",
                  note="case studies cite a source that resolves"),
            Scope("case-study-provenance", "_run_case_study_provenance_lines", default=False,
                  note="warning: a case study has no Provenance line"),
        ],
        "references": [
            # Hits external academic DBs (slow, network-dependent).
            # Manual / CI-only by design.
            Scope("hallucinator", "_run_check_references", default=False),
        ],
        "content": [
            # Release-only structure check for the canonical two-volume tree.
            Scope("tree", "_run_content_tree", default=False),
        ],
    }

    def __init__(self, config_manager, chapter_discovery):
        """Store the config manager and chapter discovery helper used by the scopes."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery
        self._qmd_files_cache: Optional[Dict[Path, List[Path]]] = None
        self._text_cache: Optional[Dict[Path, str]] = None
        self._bib_lint_cache: Optional[Dict[Path, Tuple[Optional[List[Tuple[Any, List[Any]]]], Optional[str]]]] = None
        self._bib_scopes_cache: Optional[List[ValidateCommand._BibScope]] = None
        self._batch_qmd_files: Optional[List[Path]] = None
        self._target_files: Optional[List[Path]] = None
        self._corpus_cache: Optional[Any] = None
        self._concept_maps_validate_taxonomy: bool = True

    def _reset_run_caches(self, *, active: bool) -> None:
        """Clear and toggle per-run memoization caches."""
        if active:
            self._qmd_files_cache = {}
            self._text_cache = {}
            self._bib_lint_cache = {}
            self._bib_scopes_cache = None
            self._batch_qmd_files = None
            self._target_files = None
            self._concept_maps_validate_taxonomy = True
        else:
            self._qmd_files_cache = None
            self._text_cache = None
            self._bib_lint_cache = None
            self._bib_scopes_cache = None
            self._batch_qmd_files = None
            self._target_files = None
            self._corpus_cache = None
            self._concept_maps_validate_taxonomy = True

    def run(self, args: List[str]) -> bool:
        """Parse ``binder check`` arguments, run the selected checks, and report results.

        ``help`` alone or ``<group> help`` prints a help panel. A group runs its default scopes,
        every scope with ``--all-scopes``, or one scope with ``--scope``; ``all`` runs every group.
        Results print as JSON with ``--json``, otherwise as a rich or plain summary. Returns True
        when every run passed or help was shown, and False on any reported issue, an unknown scope,
        a missing path, or an argument error.
        """
        if args == ["help"]:
            self._print_check_help()
            return True

        # Per-group help: `./binder/binder check <group> help` prints a
        # dedicated help panel for that group, including concrete
        # error codes. This lives above argparse because `help` is
        # not a valid scope in the GROUPS dict; intercepting it here
        # keeps the argparse surface narrow while still giving each
        # group room for bespoke guidance.
        if len(args) == 2 and args[1] == "help":
            group = args[0]
            if group in self.GROUPS:
                self._print_group_help(group)
                return True

        all_group_names = list(self.GROUPS.keys()) + ["all", "pre-commit"]
        parser = argparse.ArgumentParser(
            prog="binder check",
            description="Run quality checks on book content",
            add_help=True,
        )
        parser.add_argument(
            "subcommand",
            nargs="?",
            choices=all_group_names,
            help="Check group to run; use `binder check` to see the live catalogue",
        )
        parser.add_argument(
            "files",
            nargs="*",
            help="Optional file(s) or directories to check; used by pre-commit",
        )
        parser.add_argument("--scope", action="append", default=None, help="Narrow to specific check(s) within a group (repeatable)")
        parser.add_argument(
            "--group",
            action="append",
            default=None,
            help="pre-commit: restrict execution to specific check group(s) (repeatable)",
        )
        parser.add_argument(
            "--all-files",
            action="store_true",
            default=False,
            help="pre-commit: force full-corpus scan across all consolidated scopes",
        )
        parser.add_argument(
            "--all-scopes", action="store_true", default=False,
            help="Include scopes marked default=False (heavy / not-yet-clean / opt-in). "
                 "Without this flag, `binder check <group>` runs only the curated set.",
        )
        parser.add_argument(
            "--timing", action="store_true", default=False,
            help="Print a per-scope timing table sorted slowest-first even when all checks pass",
        )
        parser.add_argument("--path", default=None, help="File or directory path to check")
        parser.add_argument("--vol1", action="store_true", help="Scope to Volume I")
        parser.add_argument("--vol2", action="store_true", help="Scope to Volume II")
        parser.add_argument("--vol3", action="store_true", help="Scope to Volume III")
        parser.add_argument("--vol4", action="store_true", help="Scope to Volume IV")
        parser.add_argument("--tinytorch", action="store_true", help="Scope to TinyTorch")
        parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
        parser.add_argument("--plain", action="store_true", help="Emit unstyled, machine-parseable single-line diagnostics")
        parser.add_argument("--verbose", "-v", action="store_true", default=True, help="Show context for each issue (default)")
        parser.add_argument("--quiet", "-q", action="store_true", dest="quiet", help="Suppress verbose output")
        parser.add_argument("--citations-in-code", action="store_true", help="refs: check citations in code fences")
        parser.add_argument("--citations-in-raw", action="store_true", help="refs: check citations in raw blocks")
        # Default OFF: the inline scope ships in the curated set without
        # pattern checks (matches pre-2026-05 hook behavior; the pattern
        # corpus has known noise that needs cleanup before flipping default).
        parser.add_argument("--check-patterns", action="store_true", default=False, help="refs --scope inline: include pattern hazard checks (opt-in; noisy on dev)")
        parser.add_argument("--no-check-patterns", action="store_false", dest="check_patterns", help="refs --scope inline: skip pattern hazard checks (default)")
        parser.add_argument("--check-scope", action="store_true", default=False, help="refs --scope inline: retired (its analysis was removed); reports an error if passed")
        parser.add_argument("--no-check-scope", action="store_false", dest="check_scope", help="refs --scope inline: skip scope analysis")
        parser.add_argument("--include-lightbox", action="store_true", default=False, help="math --scope attr-leaks: also surface fig-cap/tbl-cap math that leaks into HTML lightbox tooltips (warning, opt-in; ~70 pre-existing instances on dev)")
        parser.add_argument("--figures", action="store_true", help="labels: filter to figures")
        parser.add_argument("--tables", action="store_true", help="labels: filter to tables")
        parser.add_argument("--sections", action="store_true", help="labels: filter to sections")
        parser.add_argument("--equations", action="store_true", help="labels: filter to equations")
        parser.add_argument("--listings", action="store_true", help="labels: filter to listings")
        parser.add_argument("--all-types", action="store_true", help="labels: all label types")
        parser.add_argument("-f", "--file", dest="refs_file", action="append", metavar="BIB", help="references: .bib file(s) to check")
        parser.add_argument("-o", "--output", dest="refs_output", metavar="FILE", help="references: write report to FILE")
        parser.add_argument("--limit", type=int, dest="refs_limit", metavar="N", help="references: check only first N refs (quick test)")
        parser.add_argument("--skip-verified", dest="refs_skip_verified", action="store_true", help="references: skip refs already verified in cache")
        parser.add_argument("--thorough", dest="refs_thorough", action="store_true", help="references: revalidate all refs (ignore cache)")
        parser.add_argument("--refs-cache", dest="refs_cache", metavar="FILE", help="references: cache file (default: .references_verified.json in repo root)")
        parser.add_argument("--only-from-report", dest="refs_only_from_report", metavar="FILE", help="references: validate only keys that had issues in this report file")
        parser.add_argument("--only-keys", dest="refs_only_keys_file", metavar="FILE", help="references: validate only keys listed in FILE (one key per line)")
        # epub --scope hygiene: auto-repair source files in-place.
        parser.add_argument(
            "--fix", action="store_true",
            help="epub --scope hygiene: auto-repair SVG / BibTeX source invariants in place",
        )
        # epub --scope epubcheck: thresholds for FATAL and ERROR counts.
        # Defaults: MAX_FATAL=0 (any FATAL fails the check — Kindle /
        # ClearView reject), MAX_ERRORS=unlimited (grandfathered while the
        # RSC-005/RSC-012 baselines stabilize). Tighten with --max-errors 0
        # once the baseline is clean.
        parser.add_argument(
            "--max-fatal", type=int, default=0,
            help="epub --scope epubcheck: max FATAL issues allowed before failure (default: 0)",
        )
        parser.add_argument(
            "--max-errors", type=int, default=None,
            help="epub --scope epubcheck: max ERROR issues allowed before failure (default: unlimited)",
        )
        # Ratchet: fail only when counts *increase* over a recorded baseline.
        # Lets CI block regression without cliff-failing during incremental
        # cleanup. Pairs with --update-baseline to re-record after a fix.
        parser.add_argument(
            "--baseline",
            metavar="PATH",
            default=None,
            help="epub --scope epubcheck: JSON baseline of per-volume counts; fail only if current counts exceed baseline",
        )
        parser.add_argument(
            "--update-baseline",
            action="store_true",
            help="epub --scope epubcheck: rewrite --baseline file with current counts (requires --baseline)",
        )
        parser.add_argument(
            "--log", dest="pdf_log", type=str, default=None,
            help="pdf --scope verify: optional Quarto render log to scan for crossref warnings",
        )
        parser.add_argument(
            "--offline", action="store_true", default=False,
            help="bib --scope verify: skip live network calls (ledger-only check)",
        )

        try:
            ns = parser.parse_intermixed_args(args)
        except SystemExit:
            # argparse uses SystemExit(0) for --help and non-zero for parse errors.
            return ("-h" in args) or ("--help" in args)

        self._offline = getattr(ns, "offline", False)

        if not ns.subcommand:
            self._print_check_help()
            return True

        try:
            roots = self._check_roots(ns)
        except ValueError as exc:
            self._emit(ns.json, {"status": "error", "message": str(exc)}, failed=True)
            return False

        runs: List[ValidationRunResult] = []
        if ns.subcommand == "pre-commit":
            try:
                from ._precommit_runner import PreCommitRunner
            except ImportError:  # pragma: no cover - alternate import layouts
                try:
                    from commands._precommit_runner import PreCommitRunner
                except ImportError:
                    try:
                        from cli.commands._precommit_runner import PreCommitRunner
                    except ImportError:
                        from binder.cli.commands._precommit_runner import PreCommitRunner

            volumes_selected = [flag for flag in VOLUME_FLAGS if getattr(ns, flag, False)]
            if getattr(ns, "all_files", False):
                raw_inputs: List[Union[str, Path]] = []
                force_full = True
            elif ns.files:
                raw_inputs = list(ns.files)
                force_full = False
            elif ns.path:
                raw_inputs = [ns.path]
                force_full = False
            elif volumes_selected:
                raw_inputs = [self.config_manager.book_dir / volumes_selected[0]]
                force_full = False
            else:
                raw_inputs = []
                force_full = True

            try:
                runs = PreCommitRunner(self).run(
                    ns,
                    raw_inputs,
                    force_full=force_full,
                    selected_groups=getattr(ns, "group", None),
                    selected_scopes=ns.scope,
                )
            except ValueError as exc:
                self._emit(ns.json, {"status": "error", "message": str(exc)}, failed=True)
                return False
        else:
            groups = self.GROUPS if ns.subcommand == "all" else (ns.subcommand,)
            self._reset_run_caches(active=True)
            try:
                if len(roots) > 1 and ns.subcommand in BATCH_GROUPS:
                    self._batch_qmd_files = expand_qmd_roots(roots)
                    batch_root = self.config_manager.book_dir
                    try:
                        for group in groups:
                            runs.extend(self._run_group(group, ns.scope, batch_root, ns))
                    finally:
                        self._batch_qmd_files = None
                else:
                    for root in roots:
                        for group in groups:
                            runs.extend(self._run_group(group, ns.scope, root, ns))
            finally:
                self._reset_run_caches(active=False)
        if not runs and ns.subcommand != "pre-commit":
            options = ", ".join(sc.name for sc in self.GROUPS.get(ns.subcommand, []))
            message = (f"Nothing ran. Group '{ns.subcommand}' has no default scopes. "
                       f"Use --all-scopes or --scope <name> (scopes: {options}).")
            self._emit(ns.json, {"status": "error", "message": message, "runs": []}, failed=True)
            return False

        self._fill_catalog_suggestions(runs)
        any_failed = any(not run.passed for run in runs)
        total_elapsed_ms = sum(run.elapsed_ms for run in runs)
        summary = {
            "status": "failed" if any_failed else "passed",
            "command": ns.subcommand,
            "path": str(roots[0]) if len(roots) == 1 else None,
            "runs": [run.to_dict() for run in runs],
            "total_issues": sum(len(run.issues) for run in runs),
            "total_elapsed_ms": total_elapsed_ms,
        }

        if len(roots) > 1:
            summary["paths"] = [str(path) for path in roots]
        if ns.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            verbose = not getattr(ns, "quiet", False)
            plain = getattr(ns, "plain", False)
            timing = getattr(ns, "timing", False)
            self._print_human_summary(summary, verbose=verbose, plain=plain, timing=timing)
            if any_failed and not plain:
                self._print_rerun_hints(runs, ns)

        return not any_failed

    @staticmethod
    def _fill_catalog_suggestions(runs: List[ValidationRunResult]) -> None:
        """Give issues that carry no suggestion the catalog's fix for their code."""
        if not any(not i.suggestion for run in runs for i in run.issues):
            return
        fixes = {
            err.code: err.fix
            for group in _check_catalog().groups.values()
            for err in group.error_codes
            if err.fix
        }
        for run in runs:
            for issue in run.issues:
                if not issue.suggestion and issue.code in fixes:
                    issue.suggestion = fixes[issue.code]

    @staticmethod
    def _print_rerun_hints(runs: List[ValidationRunResult], ns: argparse.Namespace) -> None:
        """Print the command that reruns each failing scope on its own."""
        target = ""
        if ns.path:
            target = f" --path {ns.path}"
        else:
            target = "".join(f" --{flag}" for flag in ("vol1", "vol2", "vol3", "vol4", "tinytorch")
                             if getattr(ns, flag, False))
        failing = [run for run in runs if not run.passed and run.group and run.scope]
        if not failing:
            return
        console.print("[dim]Rerun one check (add --json for every issue with its suggested fix):[/dim]")
        for run in failing:
            console.print(f"  [cyan]./binder/binder check {run.group} --scope {run.scope}{target}[/cyan]")

    # ------------------------------------------------------------------
    # Group dispatch
    # ------------------------------------------------------------------

    def _run_group(
        self,
        group: str,
        scope: Optional[Union[str, List[str]]],
        root: Path,
        ns: argparse.Namespace,
    ) -> List[ValidationRunResult]:
        """Run checks in *group*.

        Selection rules (in order):
          1. If `scope` is set: run those scope(s) (regardless of their `default` flag).
          2. Otherwise, run every scope in the group whose `default=True`.
          3. If `--all-scopes` is set: also include `default=False` scopes.

        This three-way distinction is what lets pre-commit run a curated
        set without flag soup, while ad-hoc audits (`--all-scopes`) and
        targeted runs (`--scope`) still reach every scope on demand.
        """
        all_scopes = getattr(ns, "all_scopes", False)
        selected_scopes: Optional[Set[str]] = None
        if scope:
            selected_scopes = {scope} if isinstance(scope, str) else set(scope)
        results: List[ValidationRunResult] = []
        for scope_obj in self.GROUPS[group]:
            scope_name = scope_obj.name
            method_name = scope_obj.runner
            if selected_scopes is not None:
                if scope_name not in selected_scopes:
                    continue
            elif not all_scopes and not scope_obj.default:
                # Default group invocation skips scopes flagged default=False.
                # Run them via `--scope <name>` or `--all-scopes`.
                continue
            method = getattr(self, method_name)
            first_new = len(results)
            # Some runners need extra kwargs
            if method_name == "_run_refs":
                checks_code = ns.citations_in_code or (not ns.citations_in_code and not ns.citations_in_raw)
                checks_raw = ns.citations_in_raw or (not ns.citations_in_code and not ns.citations_in_raw)
                results.append(method(root, citations_in_code=checks_code, citations_in_raw=checks_raw))
            elif method_name == "_run_inline_refs":
                results.append(method(root, check_patterns=ns.check_patterns,
                                      check_scope=getattr(ns, 'check_scope', False)))
            elif method_name == "_run_attr_latex_leaks":
                results.append(method(root, include_lightbox=getattr(ns, 'include_lightbox', False)))
            elif method_name == "_run_duplicate_labels":
                # Curated default for duplicates: figures, tables, listings, and
                # equations. Section dup-keys are legitimately ambiguous in WIP
                # chapters and would block every commit. Explicit type flags
                # override this default.
                explicit = (ns.figures or ns.tables or ns.sections or
                            ns.equations or ns.listings or ns.all_types)
                if explicit:
                    label_types = self._selected_label_types(ns)
                else:
                    label_types = {
                        k: v for k, v in LABEL_DEF_PATTERNS.items()
                        if k in ("Figure", "Table", "Listing", "Equation")
                    }
                results.append(method(root, label_types))
            elif method_name == "_run_unreferenced_labels":
                # Curated default for orphans: all label types, in whatever
                # path --volN / --path selects.
                results.append(method(root, self._selected_label_types(ns)))
            elif method_name == "_run_check_references":
                results.append(method(root, ns))
            elif method_name in (
                "_run_sources",
                "_run_case_study_sources",
                "_run_case_study_provenance_lines",
            ):
                results.append(method(root, ns))
            elif method_name in (
                "_run_figure_print_scale",
                "_run_figure_data_provenance",
                "_run_figure_cell_provenance",
            ):
                results.append(method(root, ns))
            elif method_name == "_run_epubcheck":
                # Thresholds come from --max-fatal / --max-errors; when not
                # supplied on the CLI we keep max_errors=None (unlimited).
                # The ratchet takes over when --baseline is supplied.
                results.append(method(
                    root,
                    max_fatal=ns.max_fatal,
                    max_errors=ns.max_errors,
                    baseline_path=ns.baseline,
                    update_baseline=ns.update_baseline,
                ))
            elif method_name == "_run_epub_hygiene":
                results.append(method(root, fix=getattr(ns, 'fix', False)))
            elif group == "pdf":
                flags = {flag: getattr(ns, flag, False) for flag in VOLUME_FLAGS}
                if method_name == "_run_pdf_verify":
                    flags["log_path"] = getattr(ns, "pdf_log", None)
                results.append(method(root, **flags))
            else:
                results.append(method(root))
            for result in results[first_new:]:
                result.group, result.scope = group, scope_name
        return results

    def _print_check_help(self) -> None:
        """Print a nicely formatted help for the check command."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Group", style="cyan", width=14)
        table.add_column("Scopes", style="yellow", width=38)
        table.add_column("Description", style="white", width=32)

        descriptions = {
            "refs": "References, citations, inline Python, self-ref",
            "cli": "Public Binder command contract (help, reset, removed aliases)",
            "labels": "Duplicate labels, orphans, fig-label underscores",
            "headers": "Section header IDs ({#sec-...}), H1-H5 case policy (MIT Press §10.3.1)",
            "bib": "Bibliography hygiene — schema + canonical forms (§5)",
            "footnotes": "Placement, integrity, cross-chapter duplicates, sentence-case first letter",
            "figures": "Captions, float flow, image files",
            "markup": "Low-level markup (patterns, div-fences, dropcaps)",
            "prose": "Prose style (contractions, dup words, ASCII, above/below, Acknowledgments)",
            "punctuation": "Em-dash, slash, vs. period, e.g./i.e. comma, en-dash ranges",
            "numbers": "Units + percent spacing, binary units, percent-in-captions, currency",
            "math": "\\times spacing, attr-leaks, fmt/suffix discipline (LEGO), multiplier prose, optional render audit",
            "structure": "Heading levels, H2 landings, parts, Purpose-unnumbered",
            "code": "Python code blocks (echo: false, _str/_math export hygiene)",
            "tables": "Grid tables → pipe, table content hygiene, caption-required",
            "listings": "Code listings carry lst-cap when labeled",
            "index": "Index placement (\\index{} outside headings/callouts)",
            "images": "Image file formats, external URLs",
            "json": "JSON file syntax validation",
            "units": "Physics engine unit conversion tests",
            "notation": "Iron-law symbol consistency, registry, coverage, macros, collisions",
            "spelling": "Prose and TikZ spell checking (requires aspell)",
            "epub": "EPUB hygiene (source), smoke (built reader compat), epubcheck (built)",
            "pdf": "Built PDF cross-ref / LaTeX undefined-ref / traceback scan",
            "registry": "Constants → registry migration gates (sources, tests, appendix)",
            "sources": "Source citation analysis and validation",
            "references": "Bibliography vs academic DBs (hallucinator)",
            "content": "Content tree (shared/, frontmatter/ required)",
        }
        for group_name, checks in self.GROUPS.items():
            # Show curated scopes plain; mark default=False ones with a dim asterisk
            # so the user knows they exist but require --all-scopes / --scope opt-in.
            parts = []
            for sc in checks:
                parts.append(sc.name if sc.default else f"{sc.name}*")
            table.add_row(group_name, ", ".join(parts), descriptions.get(group_name, ""))
        table.add_row("all", "(every group)", "Run every group's curated set; add --all-scopes for opt-in too")
        table.add_row("pre-commit", "(batched hooks)", "Single-process pre-commit runner with file-local scoping")

        console.print(Panel(table, title="binder check <group> [--scope <name>]", border_style="cyan"))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder check refs[/cyan]                [dim]# curated default scopes for refs[/dim]")
        console.print("  [cyan]./binder/binder check refs --scope citations[/cyan]  [dim]# one specific scope[/dim]")
        console.print("  [cyan]./binder/binder check refs --all-scopes[/cyan]   [dim]# every scope including opt-in (* in table)[/dim]")
        console.print("  [cyan]./binder/binder check figures --vol1[/cyan]      [dim]# default figure scopes, Vol I only[/dim]")
        console.print("  [cyan]./binder/binder check all[/cyan]                 [dim]# every group, default scopes[/dim]")
        console.print("  [cyan]./binder/binder check all --path <file> --json[/cyan] [dim]# machine-readable one-shot audit for LLMs[/dim]")
        console.print("  [cyan]./binder/binder check all --path <file> --plain[/cyan] [dim]# single-line compiler diagnostics (file:line:code)[/dim]")
        console.print("  [cyan]./binder/binder check <group> help[/cyan]        [dim]# per-group error codes + guidance[/dim]")
        console.print("[dim]An asterisk (*) marks a scope that is default=False — runnable via --scope or --all-scopes.[/dim]")
        console.print()

    # ------------------------------------------------------------------

    def _print_group_help(self, group: str) -> None:
        """Dispatch to per-group help using the central CheckCatalog."""
        catalog = _check_catalog()
        group_doc = catalog.get_group(group)
        if group_doc:
            self._print_catalog_group_help(group_doc)
            return

        # Generic fallback: list scopes, default flag, runner method, and the
        # short note (if any). The Default column is the contract pre-commit /
        # CI rely on.
        scopes = self.GROUPS.get(group, [])
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Scope", style="yellow")
        table.add_column("Default", style="green", width=8)
        table.add_column("Note", style="white")
        table.add_column("Runner", style="dim")
        for sc in scopes:
            table.add_row(
                sc.name,
                "yes" if sc.default else "opt-in",
                _rich_escape(sc.note) if sc.note else "",
                sc.runner,
            )
        console.print(Panel(table, title=f"binder check {group}", border_style="cyan"))
        console.print(f"[dim]Run [cyan]./binder/binder check {group}[/cyan] for the curated set "
                      f"(Default = yes), [cyan]--scope <name>[/cyan] for one specific scope, "
                      f"or [cyan]--all-scopes[/cyan] to include opt-in scopes.[/dim]")
        console.print()

    def _print_catalog_group_help(self, group_doc: Any) -> None:
        """Render a standardized, rich-formatted help panel from a CheckGroupDoc catalog entry.

        Merges live Scope entries from ``self.GROUPS[group_doc.group]`` so scopes
        not yet added to ``check_catalog.yaml`` are still listed with their
        ``default`` vs ``opt-in`` status.
        """
        live_scopes = self.GROUPS.get(group_doc.group, [])
        catalog_by_name = {sc.name: sc for sc in group_doc.scopes}
        live_names = {sc.name for sc in live_scopes}

        if live_scopes or group_doc.scopes:
            scope_table = Table(show_header=True, header_style="bold cyan", box=None)
            scope_table.add_column("Scope", style="yellow", no_wrap=True)
            scope_table.add_column("Default", style="green", no_wrap=True)
            scope_table.add_column("When to run", style="white")
            scope_table.add_column("Cost", style="dim", no_wrap=True)
            scope_table.add_column("Key Invariant", style="dim")
            for live_sc in live_scopes:
                cat_sc = catalog_by_name.get(live_sc.name)
                default_label = "default" if live_sc.default else "opt-in"
                if cat_sc is not None:
                    when = cat_sc.when
                    cost = cat_sc.cost
                    invariant = cat_sc.invariant
                else:
                    when = "Every commit (pre-commit)" if live_sc.default else "Opt-in (--scope / --all-scopes)"
                    cost = "—"
                    invariant = live_sc.note or live_sc.runner
                scope_table.add_row(
                    _rich_escape(live_sc.name),
                    default_label,
                    _rich_escape(when),
                    _rich_escape(cost),
                    _rich_escape(invariant),
                )
            for cat_sc in group_doc.scopes:
                if cat_sc.name not in live_names:
                    scope_table.add_row(
                        _rich_escape(cat_sc.name),
                        "—",
                        _rich_escape(cat_sc.when),
                        _rich_escape(cat_sc.cost),
                        _rich_escape(cat_sc.invariant),
                    )
            console.print(Panel(scope_table, title=f"./binder/binder check {group_doc.group} — scopes", border_style="cyan"))

        if group_doc.error_codes:
            code_table = Table(show_header=True, header_style="bold cyan", box=None)
            code_table.add_column("Code", style="red", width=30)
            code_table.add_column("Trigger", style="white", width=30)
            code_table.add_column("Fix at source", style="green", width=34)
            for err in group_doc.error_codes:
                code_table.add_row(
                    _rich_escape(err.code),
                    _rich_escape(err.trigger),
                    _rich_escape(err.fix),
                )
            console.print(Panel(code_table, title="Error codes", border_style="red"))

        if group_doc.common_invocations:
            console.print("[bold]Common invocations:[/bold]")
            for cmd_str, desc in group_doc.common_invocations:
                if desc:
                    console.print(f"  [cyan]{cmd_str:<50}[/cyan] [dim]{desc}[/dim]")
                else:
                    console.print(f"  [cyan]{cmd_str}[/cyan]")

        if group_doc.deep_dive:
            console.print()
            console.print(f"[dim]Deep dive: {group_doc.deep_dive}[/dim]")
        console.print()

    # ------------------------------------------------------------------

    def _check_roots(self, ns: argparse.Namespace) -> List[Path]:
        """Reject unknown check scopes before resolving the manuscript selection."""
        if ns.scope:
            if ns.subcommand == "all":
                raise ValueError("Select a check group when using --scope")
            if ns.subcommand == "pre-commit":
                selected_groups = getattr(ns, "group", None) or list(self.GROUPS.keys())
                valid_set = {
                    entry.name
                    for g in selected_groups
                    for entry in self.GROUPS.get(g, [])
                }
                requested = [ns.scope] if isinstance(ns.scope, str) else list(ns.scope)
                for scope_name in requested:
                    if scope_name not in valid_set:
                        raise ValueError(f"Unknown scope '{scope_name}' for 'pre-commit'")
            else:
                valid = [entry.name for entry in self.GROUPS[ns.subcommand]]
                requested = [ns.scope] if isinstance(ns.scope, str) else list(ns.scope)
                for scope_name in requested:
                    if scope_name not in valid:
                        raise ValueError(f"Unknown scope '{scope_name}' for '{ns.subcommand}'. Valid scopes: {', '.join(valid)}")

        return check_roots(self.config_manager.book_dir, ns)

    def _selected_label_types(self, ns: argparse.Namespace) -> Dict[str, List[re.Pattern[str]]]:
        """Return the label-definition patterns selected by the label-type flags.

        ``--all-types`` or no type flag selects every type; otherwise only flagged types are
        included.
        """
        explicit = ns.figures or ns.tables or ns.sections or ns.equations or ns.listings
        if ns.all_types:
            return LABEL_DEF_PATTERNS
        if explicit:
            selected: Dict[str, List[re.Pattern[str]]] = {}
            if ns.figures:
                selected["Figure"] = LABEL_DEF_PATTERNS["Figure"]
            if ns.tables:
                selected["Table"] = LABEL_DEF_PATTERNS["Table"]
            if ns.sections:
                selected["Section"] = LABEL_DEF_PATTERNS["Section"]
            if ns.equations:
                selected["Equation"] = LABEL_DEF_PATTERNS["Equation"]
            if ns.listings:
                selected["Listing"] = LABEL_DEF_PATTERNS["Listing"]
            return selected
        # default: all label types
        return LABEL_DEF_PATTERNS

    def _qmd_files(self, root: Path) -> List[Path]:
        """Return the QMD file itself, or the sorted chapter QMD files under a directory.

        A non-QMD file yields an empty list, and scaffolding pages are excluded.
        Honors per-run multi-file batches and memoizes directory scans per ``run()``.
        """
        batch = getattr(self, "_batch_qmd_files", None)
        if batch is not None:
            return list(batch)
        cache = getattr(self, "_qmd_files_cache", None)
        if cache is not None:
            try:
                key = root.resolve()
            except OSError:
                key = root
            cached = cache.get(key)
            if cached is not None:
                return list(cached)
        if root.is_file():
            result = [root] if root.suffix == ".qmd" else []
        else:
            result = sorted(
                p for p in root.rglob("*.qmd") if is_chapter_qmd(p)
            )
        if cache is not None:
            cache[key] = list(result)
        return result

    def _bib_files(self, root: Path) -> List[Path]:
        """Return the ``.bib`` file itself, those under a directory, or its scoped bibliographies.

        The scoped bibliographies are used only when a directory holds no ``.bib`` files.
        """
        if root.is_file():
            return [root] if root.suffix == ".bib" else []
        bibs = sorted(root.rglob("*.bib"))
        if bibs:
            unique_bibs = []
            seen_targets = set()
            for b in bibs:
                if "_build" in b.parts or b.name.endswith("inbox.bib") or "inbox" in b.stem:
                    continue
                try:
                    resolved = b.resolve()
                except OSError:
                    resolved = b
                if resolved in seen_targets:
                    continue
                seen_targets.add(resolved)
                unique_bibs.append(b)
            if unique_bibs:
                return unique_bibs
        return self._book_bib_files_for_root(root)

    def _read_text_cached(self, path: Path) -> str:
        """Read UTF-8 text from *path*, memoized for the duration of one ``run()``."""
        cache = getattr(self, "_text_cache", None)
        if cache is not None:
            try:
                key = path.resolve()
            except OSError:
                key = path
            cached = cache.get(key)
            if cached is not None:
                return cached
            text = path.read_text(encoding="utf-8")
            cache[key] = text
            return text
        return path.read_text(encoding="utf-8")

    def _read_text(self, path: Path) -> str:
        """Read a file as UTF-8, dropping undecodable bytes instead of failing."""
        try:
            return self._read_text_cached(path)
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
            cache = getattr(self, "_text_cache", None)
            if cache is not None:
                try:
                    key = path.resolve()
                except OSError:
                    key = path
                cache[key] = text
            return text

    def _relative_file(self, path: Path) -> str:
        """Return a path relative to the book directory, or unchanged when outside it."""
        try:
            return str(path.relative_to(self.config_manager.book_dir))
        except ValueError:
            try:
                return str(path.relative_to(self.config_manager.root_dir))
            except ValueError:
                return str(path)

    def _display_path(self, raw: str, root: Path) -> str:
        """Map a path a check module reported relative to ``root`` onto the book-relative form.

        Pseudo-files such as ``(corpus)`` pass through unchanged. Without this, a
        ``--vol1`` or ``--path <file>`` run reports paths that drop the volume
        prefix (or everything but the file name) and cannot be opened.
        """
        if not raw or raw.startswith("("):
            return raw
        path = Path(raw)
        if not path.is_absolute():
            path = (root.parent if root.is_file() else root) / path
        return self._relative_file(path)

    @staticmethod
    def _issues_from_records(records: Any, *, file_map=None) -> List[ValidationIssue]:
        """Convert check-module findings into ValidationIssues.

        A record needs ``file``, ``line``, ``code`` and ``message``; ``severity``
        (default ``error``), ``context`` and ``suggestion`` are copied when present.
        ``file_map`` rewrites each record's file for display.
        """
        return [
            ValidationIssue(
                file=file_map(r.file) if file_map else r.file,
                line=r.line,
                code=r.code,
                message=r.message,
                severity=getattr(r, "severity", "error") or "error",
                context=getattr(r, "context", "") or "",
                suggestion=getattr(r, "suggestion", "") or "",
            )
            for r in records
        ]

    @staticmethod
    def _result(name: str, description: str, files_checked: int,
                issues: List[ValidationIssue], started: float) -> ValidationRunResult:
        """Build a ValidationRunResult, timing it from ``started`` (a ``time.time()`` value)."""
        return ValidationRunResult(
            name=name,
            description=description,
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=int((time.time() - started) * 1000),
        )

    def _issues_from_violations(self, violations: Any) -> List[ValidationIssue]:
        """Convert ``cli.checks`` violations (file/line/code/message[/context/suggestion]) to errors."""
        return self._issues_from_records(
            violations, file_map=lambda f: self._relative_file(Path(f).resolve()))

    @staticmethod
    def _checker_error(file: str, line: int, scope: str, exc: BaseException) -> ValidationIssue:
        """Report a check that crashed on one input instead of silently skipping it."""
        return ValidationIssue(
            file=file,
            line=line,
            code="checker_error",
            message=(
                f"The {scope} check could not process this file "
                f"({type(exc).__name__}: {exc}); nothing in it was checked."
            ),
            severity="error",
            suggestion=(
                f"Fix the file if it is malformed, otherwise fix the checker; "
                f"reproduce with ./binder/binder check <group> --scope {scope} --path <file>."
            ),
        )

    def _run_cli_contract(self, root: Path) -> ValidationRunResult:
        """Run read-only command-surface contract checks for Binder itself."""
        start = time.time()
        from cli.checks import cli_contract

        repo_root = Path(__file__).resolve().parents[3]
        issues = self._issues_from_records(cli_contract.run_contract(repo_root))
        return self._result("cli-contract", "Public Binder CLI command contract",
                            len(cli_contract.CASES), issues, start)

    def _run_volume_entrypoints(self, root: Path) -> ValidationRunResult:
        """Run the shared Linux/Windows entry-point and source-preservation contracts."""
        start = time.time()
        from cli.checks import volume_entrypoints

        repo_root = Path(__file__).resolve().parents[3]
        issues = self._issues_from_records(volume_entrypoints.run_contract(repo_root))
        return self._result("volume-entrypoints", "Canonical volume entry points and relative includes",
                            len(volume_entrypoints.TEST_FILES), issues, start)

    def _run_pdf_compression_contract(self, root: Path, **flags: bool) -> ValidationRunResult:
        """Exercise the compressor through Binder's canonical check surface."""
        start = time.time()
        from cli.checks import pdf_compression

        repo_root = Path(__file__).resolve().parents[3]
        issues = self._issues_from_records(pdf_compression.run_contract(repo_root))
        return self._result("pdf-compression-contract", "Lossless PDF preservation regression contract",
                            len(pdf_compression.TEST_FILES), issues, start)

    def _run_binder_canonical(self, root: Path) -> ValidationRunResult:
        """Assert book-content pre-commit hooks dispatch through ./binder/binder."""
        start = time.time()
        from cli.checks import binder_canonical

        repo_root = Path(__file__).resolve().parents[3]
        issues = self._issues_from_records(binder_canonical.run_canonical(repo_root))
        return self._result("binder-canonical", "Book-content hooks must route through Binder",
                            1, issues, start)

    def _run_binder_boundary(self, root: Path) -> ValidationRunResult:
        """Verify binder/ contains no book data, legacy paths, or repo2docker collisions."""
        start = time.time()
        try:
            from ..checks import binder_boundary
        except ImportError:
            try:
                from checks import binder_boundary
            except ImportError:
                try:
                    from cli.checks import binder_boundary
                except ImportError:
                    from binder.cli.checks import binder_boundary

        repo_root = (
            Path(self.config_manager.root_dir).resolve()
            if getattr(self.config_manager, "root_dir", None)
            else Path(__file__).resolve().parents[3]
        )
        violations, checked = binder_boundary.run_boundary_with_count(repo_root)
        issues = self._issues_from_records(violations)
        return self._result(
            "binder-boundary",
            "Verify binder/ contains no book data, legacy paths, or repo2docker collisions",
            checked,
            issues,
            start,
        )

    _CALLOUT_OPEN_RE = re.compile(r"^:{3,}\s*\{([^}]*)\}")
    _ATTR_CLASS_RE = re.compile(r"\.([A-Za-z0-9_-]+)")

    def _run_python_syntax(self, root: Path) -> ValidationRunResult:
        """Compile every ```{python} code block to catch syntax errors."""
        return _import_check_module("refs_checks").run_python_syntax(self, root)

    def _run_inline_python(self, root: Path) -> ValidationRunResult:
        """refs --scope inline-python: flag inline Python syntax and placement hazards."""
        return _import_check_module("refs_checks").run_inline_python(self, root)

    def _run_refs(self, root: Path, citations_in_code: bool, citations_in_raw: bool) -> ValidationRunResult:
        """refs --scope cross-refs: flag citations that Pandoc will not process."""
        return _import_check_module("refs_checks").run_refs(self, root, citations_in_code, citations_in_raw)

    def _run_principle_refs(self, root: Path) -> ValidationRunResult:
        """Validate semantic principle IDs and references."""
        return _import_check_module("refs_checks").run_principle_refs(self, root)

    def _bibliography_for_qmd(self, file: Path) -> Optional[Path]:
        """Resolve the bibliography a .qmd renders against, or None for non-book files."""
        return _import_check_module("refs_checks").bibliography_for_qmd(self, file)

    def _run_citations(self, root: Path) -> ValidationRunResult:
        """refs --scope citations: flag citation keys missing from the file's bibliography."""
        return _import_check_module("refs_checks").run_citations(self, root)

    def _run_scaffold_citations(self, root: Path) -> ValidationRunResult:
        """Block new bibliography citations in pedagogical scaffolding."""
        baseline_path = getattr(
            self, "SCAFFOLD_CITATION_BASELINE_PATH", SCAFFOLD_CITATION_BASELINE_PATH
        )
        return _import_check_module("refs_checks").run_scaffold_citations(
            self, root, baseline_path=baseline_path
        )

    def _run_duplicate_citation_year(self, root: Path) -> ValidationRunResult:
        """Flag ``[@citekey] (YEAR)`` patterns — the citation already renders the year."""
        return _import_check_module("refs_checks").run_duplicate_citation_year(self, root)

    def _run_duplicate_citation_key(self, root: Path) -> ValidationRunResult:
        """Flag same-key duplicates in cite groups: ``[@k; @k]`` or ``[@k] [@k]``."""
        return _import_check_module("refs_checks").run_duplicate_citation_key(self, root)

    def _run_manual_bracket_citation(self, root: Path) -> ValidationRunResult:
        """Flag hand-typed author/year attributions in prose."""
        return _import_check_module("refs_checks").run_manual_bracket_citation(self, root)

    def _run_duplicate_labels(self, root: Path, label_types: Dict[str, List[re.Pattern[str]]]) -> ValidationRunResult:
        """labels --scope duplicates: flag labels defined more than once.

        Definitions inside code fences are ignored, and every location of a duplicated label is
        reported.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        definitions: Dict[str, List[Tuple[Path, int, str]]] = {}

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for label_type, patterns in label_types.items():
                    for pattern in patterns:
                        for match in pattern.finditer(line):
                            label = match.group(1)
                            definitions.setdefault(label, []).append((file, idx, label_type))

        for label, locations in definitions.items():
            if len(locations) <= 1:
                continue
            for file, line_no, label_type in locations:
                issues.append(ValidationIssue(
                    file=self._relative_file(file),
                    line=line_no,
                    code="duplicate_label",
                    message=f"Duplicate {label_type.lower()} label: {label}",
                    severity="error",
                    context=label,
                ))

        return ValidationRunResult(
            name="duplicate-labels",
            description="Detect duplicate label definitions",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_unreferenced_labels(self, root: Path, label_types: Dict[str, List[re.Pattern[str]]]) -> ValidationRunResult:
        """labels --scope orphans: flag unreferenced labels and unresolved references.

        Code fences and HTML comments are skipped, except pseudocode ``#| label: algo-`` chunk
        options, which count as definitions. Non-section labels that are never referenced are
        warnings; references with no matching definition in the scanned files are errors.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        defined: Dict[str, Tuple[Path, int, str]] = {}
        references: Dict[str, List[Tuple[Path, int]]] = {}

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code_block = False
            in_html_comment = False
            for idx, line in enumerate(lines, 1):
                # Skip three forms of non-rendered content:
                #   1. Fenced code blocks (```...```). `@xref` mentions in
                #      Python cell box-comment headers (`# │ Context: @sec-foo`)
                #      are documentation that never renders. Counting them as
                #      references produces false-positive unresolved-reference
                #      errors for refs that target intentional documentation.
                #   2. HTML comments (`<!-- ... -->`). Commented-out tikz
                #      examples often contain ``` fence-looking lines, which
                #      desynchronize the naive in_code_block toggle if not
                #      tracked separately. Track comment state explicitly.
                #   3. Labels themselves are never defined inside fences or
                #      HTML comments, so skipping the whole region is safe.
                stripped = line.lstrip()

                # Update HTML-comment state first — comment markers may sit
                # on the same line as content (rare) or span many lines.
                if not in_code_block:
                    if "<!--" in line and "-->" not in line[line.index("<!--"):]:
                        in_html_comment = True
                        continue
                    if in_html_comment:
                        if "-->" in line:
                            in_html_comment = False
                        continue

                # Pseudocode algorithm labels are declared as a chunk option
                # (`#| label: algo-xyz`) INSIDE a ```pseudocode fence, so the
                # code-block skip below would hide them and leave every
                # @algo-/@Algo- reference unresolved. A chunk-option label is a
                # genuine definition wherever it lives, so harvest it before the
                # skip. (mlsysbook-ext/pseudocode; native @alg- collides with
                # Quarto's algorithm theorem env, hence the algo- prefix.)
                algo_def = PSEUDOCODE_LABEL_PATTERN.match(stripped)
                if algo_def:
                    defined.setdefault(algo_def.group(1), (file, idx, "Algorithm"))

                if stripped.startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block:
                    continue

                for label_type, patterns in label_types.items():
                    for pattern in patterns:
                        for match in pattern.finditer(line):
                            defined.setdefault(match.group(1), (file, idx, label_type))

                for match in LABEL_REF_PATTERN.finditer(line):
                    label = match.group(1)
                    # Normalize capitalized Quarto prefix (@Fig- -> fig-)
                    label = label[0].lower() + label[1:]
                    references.setdefault(label, []).append((file, idx))

        # unreferenced definitions (skip section defaults, consistent with legacy behavior)
        for label, (file, line_no, label_type) in defined.items():
            if label_type == "Section":
                continue
            if label not in references:
                issues.append(ValidationIssue(
                    file=self._relative_file(file),
                    line=line_no,
                    code="unreferenced_label",
                    message=f"{label_type} label {label} is never referenced",
                    severity="warning",
                    context=label,
                ))

        # unresolved references
        defined_labels = set(defined.keys())
        for label, locations in references.items():
            if label in defined_labels:
                continue
            for file, line_no in locations:
                issues.append(ValidationIssue(
                    file=self._relative_file(file),
                    line=line_no,
                    code="unresolved_reference",
                    message=f"Reference @{label} has no matching label definition",
                    severity="error",
                    context=f"@{label}",
                ))

        return ValidationRunResult(
            name="unreferenced-labels",
            description="Detect unreferenced labels and unresolved references",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_inline_refs(self, root: Path, check_patterns: bool,
                         check_scope: bool = False) -> ValidationRunResult:
        """refs --scope inline: flag inline Python references not defined in Python cells."""
        return _import_check_module("refs_checks").run_inline_refs(
            self, root, check_patterns, check_scope=check_scope
        )

    # ------------------------------------------------------------------
    # Headers  (ported from manage_section_ids.py --verify)
    # ------------------------------------------------------------------

    def _run_headers(self, root: Path) -> ValidationRunResult:
        """headers --scope ids: flag headings without a ``{#sec-...}`` ID.

        Headings inside code fences, HTML comments, and class divs are skipped, as are
        ``.unnumbered`` headings.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        header_pat = re.compile(r"^(#{1,6})\s+(.+?)(?:\s*\{[^}]*\})?$")
        div_start_pat = re.compile(r"^:::\s*\{\.")
        div_end_pat = re.compile(r"^:::\s*$")
        code_block_pat = re.compile(r"^```[^`]*$")
        sec_id_pat = re.compile(r"\{#sec-[^}]+\}")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            in_div = False
            in_html_comment = False

            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                # HTML comments are tracked OUTSIDE code blocks. A code fence
                # inside an HTML comment (e.g. a hidden TikZ example) is just
                # text, not a real fence — toggling in_code on it would mis-
                # classify the rest of the file. See `_maintain_section_ids`
                # in maintenance.py for the matching writer-side fix.
                if not in_code:
                    if "<!--" in stripped and "-->" not in stripped:
                        in_html_comment = True
                        continue
                    if in_html_comment:
                        if "-->" in stripped:
                            in_html_comment = False
                        continue
                if code_block_pat.match(stripped):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if div_start_pat.match(stripped):
                    in_div = True
                    continue
                if div_end_pat.match(stripped):
                    in_div = False
                    continue
                if in_div:
                    continue

                match = header_pat.match(line)
                if not match:
                    continue

                # Extract existing attributes
                existing_attrs = ""
                if "{" in line:
                    attrs_start = line.find("{")
                    attrs_end = line.rfind("}")
                    if attrs_end > attrs_start:
                        existing_attrs = line[attrs_start : attrs_end + 1]

                if ".unnumbered" in existing_attrs:
                    continue

                if not sec_id_pat.search(line):
                    title = match.group(2).strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="missing_section_id",
                            message=f"Header missing section ID: {title}",
                            severity="error",
                            context=line.strip()[:160],
                        )
                    )

        return ValidationRunResult(
            name="headers",
            description="Verify section headers have {#sec-...} IDs",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Footnote Placement  (ported from check_forbidden_footnotes.py)
    # ------------------------------------------------------------------

    def _run_footnote_placement(self, root: Path) -> ValidationRunResult:
        """footnotes --scope placement: flag footnotes in forbidden or misanchored spots."""
        return _import_check_module("footnotes_checks").run_footnote_placement(self, root)

    def _run_footnote_refs(self, root: Path) -> ValidationRunResult:
        """footnotes --scope integrity: check footnote references against definitions."""
        return _import_check_module("footnotes_checks").run_footnote_refs(self, root)

    def _run_mitpress_caption_head_style(self, root: Path) -> ValidationRunResult:
        """figures --scope caption-heads: check captions use ``**Bold Title**: Explanation``."""
        return _import_check_module("figures_checks").run_mitpress_caption_head_style(self, root)

    def _run_explore_bindings(self, root: Path) -> ValidationRunResult:
        """Report outdated Explore inputs before the book falls back to static figures."""
        return _import_check_module("figures_checks").run_explore_bindings(self, root)

    def _run_figures(self, root: Path) -> ValidationRunResult:
        """figures --scope captions: flag figures missing a caption or alt text."""
        return _import_check_module("figures_checks").run_figures(self, root)

    # ------------------------------------------------------------------
    # Captionless floats: pipe tables, markdown-image figures, and #lst-
    # listings that lack the required caption/label/lst-cap. Baseline
    # at books/config/binder/baselines/captions_baseline.json grandfathers
    # pre-existing violations; new ones block the commit.
    # ------------------------------------------------------------------

    # "/_shared/" holds front-matter partials included by more than one volume
    # (the notation body, the AI-use statement). They are front matter wherever
    # they are included from, so they inherit the same exemption.
    _CAPTIONS_SKIP_PATH_PARTS = ("/frontmatter/", "/backmatter/", "/_shared/")
    _CAPTIONS_CALLOUT_OPEN_RE = re.compile(r"^:::+\s*\{[^}]*\.callout-")
    _CAPTIONS_DIV_OPEN_RE = re.compile(r"^:::+\s*\{")
    _CAPTIONS_DIV_CLOSE_RE = re.compile(r"^:::\s*$")
    _PIPE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
    _PIPE_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
    _TBL_CAP_ANY_RE = re.compile(r"^\s*:\s+\S", re.M)
    _TBL_CAP_LABELED_RE = re.compile(r"^\s*:\s+.+\{#tbl-[\w-]+", re.M)
    _MD_IMAGE_ANY_RE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)")
    _MD_IMAGE_WITH_LABEL_RE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)\s*\{[^}]*#fig-")
    _LST_DIV_OPEN_RE = re.compile(r"^:::+\s*\{[^}]*#(lst-[\w-]+)")
    _LST_CAP_ATTR_RE = re.compile(r'lst-cap\s*=\s*"')

    def _captions_skip_file(self, file: Path) -> bool:
        """True for front matter, back matter, and shared partials exempt from caption checks."""
        rel = str(file).replace("\\", "/")
        return any(p in rel for p in self._CAPTIONS_SKIP_PATH_PARTS)

    def _load_captions_baseline(self) -> Dict[str, Dict[str, int]]:
        """Load per-file violation counts. Missing file → empty (no grandfather)."""
        try:
            data = json.loads(CAPTIONS_BASELINE_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError:
            return {}
        return data.get("counts", {})

    def _apply_captions_baseline(
        self,
        issues: List[ValidationIssue],
        code: str,
    ) -> List[ValidationIssue]:
        """Drop up to N issues per file where N is the baseline budget.

        Same semantics as bib_lint_baseline.json: grandfathered violations
        are filtered out entirely so the check passes; only NEW violations
        (i.e., counts that *exceed* the per-file budget) surface as errors.
        Shrink the baseline as the corpus debt gets cleaned up.
        """
        baseline = self._load_captions_baseline().get(code, {})
        grouped: Dict[str, List[ValidationIssue]] = {}
        for issue in issues:
            grouped.setdefault(issue.file, []).append(issue)
        out: List[ValidationIssue] = []
        for file, group in grouped.items():
            budget = baseline.get(file, 0)
            for i, issue in enumerate(group):
                if i < budget:
                    continue
                out.append(issue)
        return out

    def _captions_iter_body_lines(
        self,
        lines: List[str],
    ):
        """Yield (idx, line, in_callout) for lines outside code fences.

        Tracks div nesting; flags whether the current line sits inside any
        open ::: {.callout-*} block.
        """
        in_code = False
        div_stack: List[str] = []
        for idx, line in enumerate(lines, 1):
            stripped = line.rstrip()
            if stripped.startswith("```"):
                in_code = not in_code
                yield idx, line, ("callout" in div_stack), in_code, "code-toggle"
                continue
            if in_code:
                yield idx, line, ("callout" in div_stack), in_code, "code"
                continue
            if self._CAPTIONS_CALLOUT_OPEN_RE.match(stripped):
                div_stack.append("callout")
                yield idx, line, True, False, "div-open"
                continue
            if self._CAPTIONS_DIV_OPEN_RE.match(stripped):
                div_stack.append("other")
                yield idx, line, ("callout" in div_stack), False, "div-open"
                continue
            if self._CAPTIONS_DIV_CLOSE_RE.match(stripped):
                if div_stack:
                    div_stack.pop()
                yield idx, line, ("callout" in div_stack), False, "div-close"
                continue
            yield idx, line, ("callout" in div_stack), False, "prose"

    def _run_table_caption_required(self, root: Path) -> ValidationRunResult:
        """Flag pipe tables (body prose AND inside callouts) lacking `: caption {#tbl-X}`.

        Per the policy codified after the 2026-05 release pass: every pipe
        table that carries quantitative content needs a caption + ID,
        regardless of whether it sits in body prose, inside a callout, or
        inside a `{tbl-colwidths=...}` div. The MIT Press / H&P / CS:APP
        convention is universal captioning.

        Skips files under frontmatter/. Pre-existing violations (including
        the ~93 captionless tables surfaced when this rule was extended)
        are grandfathered via the captions baseline; new ones error.
        """
        start = time.time()
        files = self._qmd_files(root)
        raw_issues: List[ValidationIssue] = []
        for file in files:
            if self._captions_skip_file(file):
                continue
            lines = self._read_text(file).splitlines()
            state = list(self._captions_iter_body_lines(lines))
            # Cache (idx-1 → in_callout, kind)
            meta = {idx: (cal, kind) for idx, _, cal, _, kind in state}
            i = 0
            n = len(lines)
            while i < n:
                idx = i + 1
                line = lines[i]
                cal, kind = meta.get(idx, (False, "prose"))
                if kind != "prose":
                    i += 1
                    continue
                # NOTE: We used to skip tables inside ::: {.callout-*} divs
                # ("the callout title acts as the contextual heading"). That
                # exception was retired after the 2026-05 release pass — the
                # callout title is not a citable reference, and tables that
                # carry quantitative content need IDs in any context.
                if (self._PIPE_ROW_RE.match(line)
                        and i + 1 < n
                        and self._PIPE_SEP_RE.match(lines[i + 1])):
                    table_start = idx
                    j = i + 2
                    while j < n and self._PIPE_ROW_RE.match(lines[j]):
                        j += 1
                    # `caption-required` is intentionally permissive so it
                    # can distinguish missing captions from misplaced ones.
                    # `caption-position` below enforces the book convention:
                    # pipe-table captions belong after the table body.
                    after: List[str] = []
                    k = j
                    while k < n and len(after) < 5:
                        if lines[k].strip():
                            after.append(lines[k])
                        k += 1
                    before: List[str] = []
                    k = i - 1
                    while k >= 0 and len(before) < 3:
                        s = lines[k].strip()
                        if s:
                            # Stop scanning upward once we hit something
                            # that clearly isn't a caption (a heading, a
                            # paragraph of prose, a fenced block).
                            if s.startswith(("#", "```", ":::", "|")):
                                if not s.startswith(":"):
                                    break
                            before.append(lines[k])
                            if s.startswith(":") and not s.startswith("::"):
                                break
                        k -= 1
                    cap_text = "\n".join(after + before)
                    if not self._TBL_CAP_ANY_RE.search(cap_text):
                        raw_issues.append(ValidationIssue(
                            file=self._relative_file(file),
                            line=table_start,
                            code="table_missing_caption",
                            message=(
                                "Pipe table in body prose has no caption "
                                "line. Add: `: **Title**: explanation. "
                                "{#tbl-X}` after the table, then "
                                "reference it with `@tbl-X` in prose."
                            ),
                            severity="error",
                            context=line.strip()[:120],
                        ))
                    elif not self._TBL_CAP_LABELED_RE.search(cap_text):
                        raw_issues.append(ValidationIssue(
                            file=self._relative_file(file),
                            line=table_start,
                            code="table_caption_missing_label",
                            message=(
                                "Pipe table caption is missing a "
                                "{#tbl-X} label, so the table cannot be "
                                "cross-referenced. Add the label."
                            ),
                            severity="error",
                            context=line.strip()[:120],
                        ))
                    i = j
                else:
                    i += 1

        issues = self._apply_captions_baseline(raw_issues, "table_caption_required")
        return ValidationRunResult(
            name="table-caption-required",
            description=(
                "Body-prose pipe tables must carry a caption + #tbl- label "
                "(skipping callouts, frontmatter, backmatter)"
            ),
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _caption_is_after_pipe_table(
        self,
        lines: List[str],
        caption_idx: int,
    ) -> bool:
        """Return True when a caption is already attached below a pipe table."""
        j = caption_idx - 1
        while j >= 0:
            stripped = lines[j].strip()
            if not stripped or stripped.startswith("\\index{"):
                j -= 1
                continue
            # A caption may sit just after a closing div fence when a legacy
            # colwidths wrapper is involved.
            if stripped.startswith(":::"):
                j -= 1
                continue
            return self._PIPE_ROW_LOOSE_RE.match(lines[j]) is not None
        return False

    def _pipe_table_start_after_caption(
        self,
        lines: List[str],
        caption_idx: int,
    ) -> Optional[int]:
        """Return 0-indexed pipe-table header line after a top caption."""
        j = caption_idx + 1
        limit = min(len(lines), caption_idx + 8)
        while j < limit:
            stripped = lines[j].strip()
            if not stripped:
                j += 1
                continue
            # Allow a wrapper fence between a misplaced caption and table.
            if stripped.startswith(":::"):
                j += 1
                continue
            if (
                self._PIPE_ROW_RE.match(lines[j])
                and j + 1 < len(lines)
                and self._PIPE_SEP_RE.match(lines[j + 1])
            ):
                return j
            return None
        return None

    def _run_table_caption_position(self, root: Path) -> ValidationRunResult:
        """Flag pipe-table captions placed before the table body.

        MLSysBook convention is the Pandoc/Quarto pipe-table form:

            | **Column** | **Column** |
            |:-----------|:-----------|
            | value      | value      |

            : **Caption**: Explanation. {#tbl-id}

        A caption placed above the pipe table still looks plausible in source,
        but it is inconsistent with the corpus convention and makes later
        table-moving/layout tooling ambiguous.
        """
        start = time.time()
        files = self._qmd_files(root)
        raw_issues: List[ValidationIssue] = []
        for file in files:
            # Frontmatter is allowed to contain non-book scaffolding; all book
            # body/backmatter pipe tables use the same caption placement.
            if "/frontmatter/" in str(file).replace("\\", "/"):
                continue
            lines = self._read_text(file).splitlines()
            state = list(self._captions_iter_body_lines(lines))
            meta = {idx: kind for idx, _, _, _, kind in state}
            for i, line in enumerate(lines):
                idx = i + 1
                if meta.get(idx) != "prose":
                    continue
                if not self._TBL_CAP_LABELED_RE.match(line):
                    continue
                if self._caption_is_after_pipe_table(lines, i):
                    continue
                table_start = self._pipe_table_start_after_caption(lines, i)
                if table_start is None:
                    continue
                raw_issues.append(ValidationIssue(
                    file=self._relative_file(file),
                    line=idx,
                    code="table_caption_before_pipe_table",
                    message=(
                        "Pipe-table caption appears before the table "
                        f"(table header starts at line {table_start + 1}). "
                        "Move the caption below the final table row."
                    ),
                    severity="error",
                    context=line.strip()[:120],
                    suggestion=(
                        "Use the canonical order: pipe table first, then "
                        "`: **Title**: explanation. {#tbl-id}`."
                    ),
                ))
        return ValidationRunResult(
            name="table-caption-position",
            description="Pipe-table captions must appear below the table body",
            files_checked=len(files),
            issues=raw_issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    _CAPTION_ORPHAN_RE = re.compile(r"^\s*:\s+.*\{#tbl-[A-Za-z0-9_-]+[\s}]")
    _CAPTION_CLOSE_FENCE_RE = re.compile(r"^\s*:{3,}\s*$")

    def _run_table_caption_orphan(self, root: Path) -> ValidationRunResult:
        """Flag `: caption {#tbl-...}` lines sandwiched between two `:::` close fences.

        The pattern that broke vol1 EPUB on 2026-05-18 (commit 54ca22d7d7):

            ::: {.content-visible when-format="html"}
            ::: {tbl-colwidths="..."}

            | row | row |

            :::                              ← inner close

            : **Caption**: ... {#tbl-foo}    ← orphan caption

            :::                              ← outer close

        Pandoc's EPUB writer cannot bind a caption across the inner-close
        fence; the label never registers, `@tbl-` xrefs go unresolved, and
        epubcheck reports ERRORs. PDF is unaffected because the PDF block
        uses raw LaTeX `tabular`.

        Safe form: move `tbl-colwidths` onto the caption attribute and drop
        the inner nested div.
        """
        start = time.time()
        files = self._qmd_files(root)
        raw_issues: List[ValidationIssue] = []
        for file in files:
            lines = self._read_text(file).splitlines()
            # One toggle for every fence: a raw TikZ/LaTeX block closes with a
            # plain ``` like any other, so tracking it separately left the
            # rest of the file unscanned after the first such block.
            in_code = False
            n = len(lines)
            for i, line in enumerate(lines):
                if re.match(r"^\s*(```+|~~~+)", line):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if not self._CAPTION_ORPHAN_RE.match(line):
                    continue
                # Walk backward to closest non-blank.
                prev_idx = None
                j = i - 1
                while j >= 0:
                    if lines[j].strip():
                        prev_idx = j
                        break
                    j -= 1
                # Walk forward to closest non-blank.
                next_idx = None
                k = i + 1
                while k < n:
                    if lines[k].strip():
                        next_idx = k
                        break
                    k += 1
                if prev_idx is None or next_idx is None:
                    continue
                prev_is_close = self._CAPTION_CLOSE_FENCE_RE.match(lines[prev_idx]) is not None
                next_is_close = self._CAPTION_CLOSE_FENCE_RE.match(lines[next_idx]) is not None
                if prev_is_close and next_is_close:
                    raw_issues.append(ValidationIssue(
                        file=self._relative_file(file),
                        line=i + 1,
                        code="table_caption_orphan",
                        message=(
                            "Caption is sandwiched between two `:::` close "
                            f"fences (prev close at line {prev_idx + 1}, "
                            f"next close at line {next_idx + 1}). Pandoc's "
                            "EPUB writer will orphan the caption and "
                            "@tbl- refs will go unresolved. Move "
                            "`tbl-colwidths` onto the caption attribute "
                            "and drop the inner nested div."
                        ),
                        severity="error",
                        context=line.strip()[:120],
                    ))
        return ValidationRunResult(
            name="table-caption-orphan",
            description=(
                "Captions must not sit between two `:::` close fences "
                "(EPUB build integrity)"
            ),
            files_checked=len(files),
            issues=raw_issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    _TABLE_CAPTION_RE = re.compile(
        r"^:\s+\*?\*?.*\{#tbl-[\w-]+",
    )
    _PIPE_ROW_LOOSE_RE = re.compile(r"^\s*\|.+\|")

    def _run_table_caption_detached(self, root: Path) -> ValidationRunResult:
        """Flag pipe tables whose `: caption {#tbl-}` is separated by prose.

        Quarto only binds a pipe-table caption to the table when the
        `: Caption {#tbl-X}` line is the first non-blank line after the
        last data row.  Intervening prose breaks the binding and the
        cross-reference renders as ``?@tbl-X`` in the PDF.
        """
        start = time.time()
        files = self._qmd_files(root)
        raw_issues: List[ValidationIssue] = []
        for file in files:
            lines = self._read_text(file).splitlines()
            n = len(lines)
            in_code = False
            i = 0
            while i < n:
                line = lines[i]
                if re.match(r"^\s*```", line):
                    in_code = not in_code
                    i += 1
                    continue
                if in_code:
                    i += 1
                    continue
                if (self._PIPE_ROW_RE.match(line)
                        and i + 1 < n
                        and self._PIPE_SEP_RE.match(lines[i + 1])):
                    j = i + 2
                    while j < n and self._PIPE_ROW_LOOSE_RE.match(lines[j]):
                        j += 1
                    table_end = j - 1
                    k = j
                    while k < n and not lines[k].strip():
                        k += 1
                    if k < n and self._TABLE_CAPTION_RE.match(lines[k]):
                        i = k + 1
                        continue
                    cap_k = k
                    found = False
                    while cap_k < n and cap_k < j + 8:
                        if self._TABLE_CAPTION_RE.match(lines[cap_k]):
                            found = True
                            raw_issues.append(ValidationIssue(
                                file=self._relative_file(file),
                                line=cap_k + 1,
                                code="table_caption_detached",
                                message=(
                                    f"Caption with #tbl- label is separated "
                                    f"from its pipe table (table ends line "
                                    f"{table_end + 1}) by intervening prose. "
                                    f"Move the caption immediately after the "
                                    f"table or merge the prose into the caption."
                                ),
                                severity="error",
                                context=lines[cap_k].strip()[:120],
                            ))
                            break
                        cap_k += 1
                    # Resume after the caption, or right after the table so
                    # fences in the lookahead window are still tracked.
                    i = cap_k + 1 if found else j
                else:
                    i += 1
        return ValidationRunResult(
            name="table-caption-detached",
            description=(
                "Pipe-table captions must immediately follow the table "
                "(no intervening prose)"
            ),
            files_checked=len(files),
            issues=raw_issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_margin_caption_required(self, root: Path) -> ValidationRunResult:
        """Every `.column-margin` figure carries a one-line italic caption."""
        return _import_check_module("figures_checks").run_margin_caption_required(self, root)

    def _run_figure_label_required(self, root: Path) -> ValidationRunResult:
        """Flag `![](...)` markdown image figures with no `{#fig-X}` label."""
        return _import_check_module("figures_checks").run_figure_label_required(self, root)

    def _run_listing_caption_required(self, root: Path) -> ValidationRunResult:
        """Flag `::: {#lst-X ...}` listing divs missing `lst-cap="..."`.

        Listings are floating elements that must carry a caption so they
        can be cross-referenced like figures and tables. A `#lst-` label
        without an `lst-cap` is a malformed listing.
        """
        start = time.time()
        files = self._qmd_files(root)
        raw_issues: List[ValidationIssue] = []
        for file in files:
            if self._captions_skip_file(file):
                continue
            lines = self._read_text(file).splitlines()
            for idx, line in enumerate(lines, 1):
                m = self._LST_DIV_OPEN_RE.search(line)
                if not m:
                    continue
                # The opening div may carry attrs across continuation
                # lines, but in practice the lst-cap=" lives on the same
                # line. Look on the same line; widen to next 2 lines as a
                # cheap fallback for unusual line-wrapping.
                lookahead = line
                if idx < len(lines):
                    lookahead += "\n" + lines[idx]
                if idx + 1 < len(lines):
                    lookahead += "\n" + lines[idx + 1]
                if self._LST_CAP_ATTR_RE.search(lookahead):
                    continue
                raw_issues.append(ValidationIssue(
                    file=self._relative_file(file),
                    line=idx,
                    code="listing_missing_caption",
                    message=(
                        f"Listing {m.group(1)} has no lst-cap=\"...\" "
                        f"attribute. Add a bold caption so the listing "
                        f"can be cross-referenced with `@{m.group(1)}` "
                        f"in prose."
                    ),
                    severity="error",
                    context=line.strip()[:120],
                ))

        issues = self._apply_captions_baseline(raw_issues, "listing_caption_required")
        return ValidationRunResult(
            name="listing-caption-required",
            description=(
                "#lst- listing divs must carry lst-cap=\"...\" so the "
                "listing can be captioned and cross-referenced"
            ),
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Figure div syntax  (ported from check_figure_div_syntax.py)
    # ------------------------------------------------------------------

    def _run_figure_div_syntax(self, root: Path) -> ValidationRunResult:
        """Enforce div syntax for figures (no markdown-image figs or chunk options)."""
        return _import_check_module("figures_checks").run_figure_div_syntax(self, root)

    def _run_float_flow(self, root: Path) -> ValidationRunResult:
        """figures --scope flow: flag figures and tables placed far from their first reference."""
        return _import_check_module("figures_checks").run_float_flow(self, root)

    # ------------------------------------------------------------------
    # Indexes  (ported from check_index_placement.py)
    # ------------------------------------------------------------------

    def _run_indexes(self, root: Path) -> ValidationRunResult:
        """index --scope placement: flag misplaced LaTeX index commands.

        Outside code fences, reports an index command on a heading line, right before a ``:::``
        fence, on a div opening line without ``fig-cap=``, or at the start of a line that also holds
        a footnote definition.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        checks = [
            ("index_on_heading", re.compile(r"^#{1,6}\s+.*\\index\{"), "\\index{} on same line as heading"),
            ("index_before_div", re.compile(r"\\index\{[^}]*\}:::"), "\\index{} directly before ::: (div/callout)"),
            ("index_after_div", re.compile(r"^::+\s+\{[^}]*\}\s*\\index\{"), "\\index{} on same line as div/callout"),
            ("index_before_footnote", re.compile(r"^\\index\{[^}]*\}.*\[\^[^\]]+\]:"), "\\index{} before footnote definition"),
        ]

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                if line.strip().startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue

                for code, pattern, message in checks:
                    # Skip fig-cap lines for index_after_div
                    if code == "index_after_div" and "fig-cap=" in line:
                        continue
                    if pattern.search(line):
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code=code,
                                message=message,
                                severity="error",
                                context=line.strip()[:120],
                            )
                        )

        return ValidationRunResult(
            name="indexes",
            description="Check LaTeX \\index{} placement",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Rendering  (ported from check_render_patterns.py)
    # ------------------------------------------------------------------

    def _run_rendering(self, root: Path) -> ValidationRunResult:
        """markup --scope patterns: flag Markdown patterns that render incorrectly."""
        return _import_check_module("markup_checks").run_rendering(self, root)

    def _run_markdown_list_spacing(self, root: Path) -> ValidationRunResult:
        """Flag bold lead-in paragraphs that need a blank line before a list."""
        return _import_check_module("markup_checks").run_markdown_list_spacing(self, root)

    # ------------------------------------------------------------------
    # Python Code Block Live Execution Verification
    # ------------------------------------------------------------------

    def _run_code_exec(self, root: Path) -> ValidationRunResult:
        """Execute all {python} blocks in QMD files to verify zero runtime errors."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        try:
            from cli.checks.code_exec import check_code_exec
        except ImportError:
            from binder.cli.checks.code_exec import check_code_exec

        for f in files:
            exec_issues = check_code_exec(f)
            for ei in exec_issues:
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(f),
                        line=ei.line,
                        code="python_exec_error",
                        message=ei.message,
                        severity="error",
                        context=ei.context,
                    )
                )

        return ValidationRunResult(
            name="exec",
            description=f"Python cell execution ({len(files)} files)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Inline Reference Execution Order
    # ------------------------------------------------------------------

    def _run_inline_ref_order(self, root: Path) -> ValidationRunResult:
        """Check that inline {python} references appear after their defining cell."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        try:
            from cli.checks.inline_ref_order import check_inline_order
        except ImportError:
            from binder.cli.checks.inline_ref_order import check_inline_order

        for f in files:
            order_issues = check_inline_order(f, self._read_text(f))
            for oi in order_issues:
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(f),
                        line=oi.line,
                        code="inline_ref_before_definition",
                        message=oi.message,
                        severity="error",
                        context=oi.raw,
                    )
                )

        return ValidationRunResult(
            name="inline-order",
            description="Inline {python} references defined before use",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_python_echo(self, root: Path) -> ValidationRunResult:
        """Ensure every ```{python} block has #| echo: false (code must not appear in output)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        block_start_re = re.compile(r"^```\{python\}")
        block_end_re = re.compile(r"^```\s*$")
        # Quarto chunk option: #| echo: false (with optional whitespace)
        echo_false_re = re.compile(r"#\|\s*echo\s*:\s*false", re.IGNORECASE)

        for file in files:
            lines = self._read_text(file).splitlines()
            i = 0
            while i < len(lines):
                line = lines[i]
                if not block_start_re.match(line):
                    i += 1
                    continue
                start_line = i + 1
                found_echo_false = False
                j = i + 1
                # Scan option lines: #| key: value, or blank, until we hit code or closing ```
                while j < len(lines):
                    next_line = lines[j]
                    if block_end_re.match(next_line):
                        break
                    stripped = next_line.strip()
                    if echo_false_re.search(stripped):
                        found_echo_false = True
                        break
                    # Option line or blank — keep scanning
                    if stripped.startswith("#|") or not stripped:
                        j += 1
                        continue
                    # Non-option line (actual code or comment) — options are done
                    break
                if not found_echo_false:
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=start_line,
                            code="python_missing_echo_false",
                            message="Python block must include #| echo: false — code must not appear in rendered output",
                            severity="error",
                            context=lines[i].strip()[:120],
                            suggestion="Add `#| echo: false` as the first line after ```{python}",
                        )
                    )
                # Advance past this block to the line after closing ```
                k = j
                while k < len(lines) and not block_end_re.match(lines[k]):
                    k += 1
                i = k + 1

        return ValidationRunResult(
            name="python-echo",
            description="Check Python blocks have echo: false",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Dropcaps  (ported from validate_dropcap_compat.py)
    # ------------------------------------------------------------------

    def _run_dropcaps(self, root: Path) -> ValidationRunResult:
        """markup --scope dropcaps: flag drop-cap paragraphs that start with non-text."""
        return _import_check_module("markup_checks").run_dropcaps(self, root)

    def _run_parts(self, root: Path) -> ValidationRunResult:
        """structure --scope parts: flag part keys missing from ``summaries.yml``."""
        return _import_check_module("structure_checks").run_parts(self, root)

    def _run_concept_order(self, root: Path) -> ValidationRunResult:
        """Report schema-v2 concepts touched before their owning chapter teaches them."""
        return _import_check_module("structure_checks").run_concept_order(self, root)

    def _run_concept_maps(self, root: Path, include_order: bool = False) -> ValidationRunResult:
        """Validate concept-map YAML files and QMD frontmatter wiring."""
        return _import_check_module("structure_checks").run_concept_maps(
            self, root, include_order=include_order
        )

    def _run_heading_levels(self, root: Path) -> ValidationRunResult:
        """Detect heading level skips outside of div contexts."""
        return _import_check_module("structure_checks").run_heading_levels(self, root)

    def _run_pdf_entry_numbering(self, root: Path) -> ValidationRunResult:
        """Flag a top-level ``number-sections: false`` in a volume's PDF entry file."""
        return _import_check_module("structure_checks").run_pdf_entry_numbering(self, root)

    def _run_number_offset(self, root: Path) -> ValidationRunResult:
        """Require each chapter's ``number-offset`` to equal its folder number minus one."""
        return _import_check_module("structure_checks").run_number_offset(self, root)

    def _run_h2_landings(self, root: Path) -> ValidationRunResult:
        """Require H2 sections to orient readers before H3 subsections."""
        return _import_check_module("structure_checks").run_h2_landings(self, root)

    # ------------------------------------------------------------------
    # Duplicate consecutive words  (detect "the the", "is is", etc.)
    # ------------------------------------------------------------------

    _DUPE_WORD_PAT = re.compile(
        r"\b(\w{2,})\s+\1\b",
        re.IGNORECASE,
    )
    # Known false positives: intentional repetitions
    _DUPE_WORD_ALLOW = frozenset({
        "had", "that", "do", "bye", "bla", "cha", "go",
        "log",  # "log log n" is valid math
    })

    def _run_duplicate_words(self, root: Path) -> ValidationRunResult:
        """prose --scope duplicate-words: warn on repeated consecutive words.

        Skips YAML front matter, code fences, comment, LaTeX, div, HTML, and chunk-option lines,
        allow-listed words, and matches preceded by a backslash or touching a brace.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        code_fence = re.compile(r"^```")
        yaml_fence = re.compile(r"^---\s*$")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            in_yaml = False

            for idx, line in enumerate(lines, 1):
                # Track YAML front matter
                if idx == 1 and yaml_fence.match(line):
                    in_yaml = True
                    continue
                if in_yaml:
                    if yaml_fence.match(line):
                        in_yaml = False
                    continue

                # Skip code blocks
                if code_fence.match(line.strip()):
                    in_code = not in_code
                    continue
                if in_code:
                    continue

                # Skip HTML comments, raw LaTeX, div fences, HTML tags
                stripped = line.strip()
                if stripped.startswith("<!--") or stripped.startswith("\\") or stripped.startswith(":::"):
                    continue
                if stripped.startswith("<") and not stripped.startswith("<http"):
                    continue
                # Skip lines that are mostly attributes/metadata
                if stripped.startswith("#|") or stripped.startswith("%%|"):
                    continue

                for m in self._DUPE_WORD_PAT.finditer(line):
                    word = m.group(1).lower()
                    if word in self._DUPE_WORD_ALLOW:
                        continue
                    # Skip if inside a LaTeX command or attribute
                    before = line[: m.start()]
                    if before.rstrip().endswith("\\") or "{" in line[m.start() : m.end() + 5]:
                        continue
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="duplicate_word",
                            message=f'Duplicate word: "{m.group(1)} {m.group(1)}"',
                            severity="warning",
                            context=line.strip()[:120],
                        )
                    )

        return ValidationRunResult(
            name="duplicate-words",
            description="Detect duplicate consecutive words (typos)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Images  (ported from validate_image_references.py)
    # ------------------------------------------------------------------

    def _run_images(self, root: Path) -> ValidationRunResult:
        """figures --scope files: flag local image references that are missing or miscased."""
        return _import_check_module("figures_checks").run_images(self, root)

    @staticmethod
    def _realcase(path: str) -> str:
        """Resolve actual case of a path on disk."""
        return _import_check_module("figures_checks").realcase(path)

    def _run_self_referential(self, root: Path) -> ValidationRunResult:
        """Detect sections that reference themselves or their parent."""
        return _import_check_module("refs_checks").run_self_referential(self, root)

    # ------------------------------------------------------------------
    # Figure label underscores  (ported from check_fig_references.py)
    # ------------------------------------------------------------------

    def _run_fig_div_comment(self, root: Path) -> ValidationRunResult:
        """Flag a {#fig-} div whose image is preceded by an HTML comment."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        opener = re.compile(r"^:::+\s*\{#fig-")
        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines):
                if line.strip().startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or not opener.match(line):
                    continue
                j = idx + 1
                if j >= len(lines) or not lines[j].lstrip().startswith("<!--"):
                    continue
                while j < len(lines) and "-->" not in lines[j]:
                    j += 1
                if j + 1 < len(lines) and lines[j + 1].lstrip().startswith("!["):
                    issues.append(ValidationIssue(
                        file=self._relative_file(file), line=idx + 2,
                        code="fig_div_comment_before_image",
                        message=("An HTML comment sits between the figure div opener and its "
                                 "image, so the PDF puts the image inside the caption and fails. "
                                 "Move the comment above the ::: {#fig-...} line."),
                        severity="error", context=lines[idx + 1].strip()[:120],
                    ))
        return ValidationRunResult(
            name="fig-div-comment",
            description="HTML comment before a figure image",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_fig_label_underscores(self, root: Path) -> ValidationRunResult:
        """Find figure references containing underscores (invalid in Quarto)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        fig_ref_pat = re.compile(r"(?:\{#|@)fig-([^}\s]+)")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                if line.strip().startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for m in fig_ref_pat.finditer(line):
                    label_suffix = m.group(1)
                    if "_" in label_suffix:
                        issues.append(ValidationIssue(
                            file=self._relative_file(file), line=idx,
                            code="fig_label_underscore",
                            message=f"Figure label contains underscore: fig-{label_suffix} (use hyphens)",
                            severity="error",
                            context=line.strip()[:120],
                        ))

        return ValidationRunResult(
            name="fig-labels",
            description="Detect underscores in figure labels",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # ASCII check  (ported from check_ascii.py)
    # ------------------------------------------------------------------

    def _run_ascii(self, root: Path) -> ValidationRunResult:
        """Find non-ASCII Unicode characters in QMD files."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        non_ascii_pat = re.compile(r"[^\x00-\x7F]")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                # Skip LaTeX raw blocks and HTML comments
                if stripped.startswith("\\") or stripped.startswith("<!--"):
                    continue
                for m in non_ascii_pat.finditer(line):
                    char = m.group(0)
                    col = m.start()
                    context = line[max(0, col - 10):min(len(line), col + 10)]
                    issues.append(ValidationIssue(
                        file=self._relative_file(file), line=idx,
                        code="non_ascii",
                        message=f"Non-ASCII character '{char}' (U+{ord(char):04X})",
                        severity="warning",
                        context=context.strip(),
                    ))

        return ValidationRunResult(
            name="ascii",
            description="Detect non-ASCII characters in QMD files",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Percent spacing  (no space between number/str and %)
    # ------------------------------------------------------------------

    PERCENT_SPACING_PATTERN = re.compile(r"`[^`]*`\s+%")

    # Spelled-out number words immediately before "percent" — digits required per
    # numbers-and-math-in-prose.md §Percent ("percent" acts as a unit; always digits).
    # Covers one–one hundred, including common compounds (twenty-five, etc.).
    _PERCENT_WORD_NUMS = (
        r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
        r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
        r"twenty-one|twenty-two|twenty-three|twenty-four|twenty-five|"
        r"twenty-six|twenty-seven|twenty-eight|twenty-nine|"
        r"thirty|forty|fifty|sixty|seventy|eighty|ninety|"
        r"thirty-\w+|forty-\w+|fifty-\w+|sixty-\w+|seventy-\w+|eighty-\w+|ninety-\w+|"
        r"one hundred)\s+percent\b"
    )
    PERCENT_WORD_BEFORE_PATTERN = re.compile(_PERCENT_WORD_NUMS, re.IGNORECASE)

    def _run_percent_spacing(self, root: Path) -> ValidationRunResult:
        """Flag space between inline expression and % (e.g. `{python} x` % → use `{python} x`%)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for m in self.PERCENT_SPACING_PATTERN.finditer(line):
                    context = line[max(0, m.start() - 5) : min(len(line), m.end() + 10)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="percent_spacing",
                            message="Remove space between value and % (use e.g. `{python} x`% not `{python} x` %)",
                            severity="error",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="percent-spacing",
            description="No space between inline value and % in QMD prose",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_percent_word_before(self, root: Path) -> ValidationRunResult:
        """Flag spelled-out number words before 'percent' (e.g. 'five percent' → '5 percent').

        MIT Press rule: 'percent' acts as a unit; always use digits with units regardless
        of value (numbers-and-math-in-prose.md §Percent). 'five percent' is wrong;
        '5 percent' is correct.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for m in self.PERCENT_WORD_BEFORE_PATTERN.finditer(line):
                    context = line[max(0, m.start() - 10) : min(len(line), m.end() + 20)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="percent_word_before",
                            message=f"Use digit before 'percent', not spelled-out word: '{m.group().strip()}' → replace with digit form",
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="percent-word-before",
            description="Digits required before 'percent' (percent acts as a unit)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_percent_in_tables(self, root: Path) -> ValidationRunResult:
        """Flag the spelled-out word 'percent' used as a unit inside pipe tables.

        House style inverts between prose and tables. In prose and captions,
        'percent' is spelled out (the % symbol is banned — see
        `_run_mitpress_percent_in_captions`). In TABLES, cells are dense
        tabular data and the conventional form is the % symbol: '86.4%', not
        '86.4 percent'.

        Detection lives in ``cli.checks.percent_tables`` — the same module the
        ``format percent-tables`` auto-fixer imports — so the check and the
        fixer cannot drift. Header labels with no leading number and
        'percentage points / pp' are never flagged; captions (prose) keep the
        spelled-out word.

        Auto-fixable: ``./binder/binder format percent-tables``.
        """
        from cli.checks.percent_tables import find_in_text

        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            for hit in find_in_text(self._read_text(file)):
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(file),
                        line=hit.line,
                        code="percent_in_table",
                        message=(
                            "Use the % symbol, not the word 'percent', inside "
                            f"tables: '{hit.match}' → '{hit.replacement}'. Run "
                            "'./binder/binder format percent-tables' to auto-fix."
                        ),
                        severity="error",
                        context=hit.context,
                        suggestion=f"{hit.match} → {hit.replacement}",
                    )
                )

        return ValidationRunResult(
            name="percent-in-tables",
            description="Tables use the % symbol, not the word 'percent' (prose keeps the word)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_sentence_start(self, root: Path) -> ValidationRunResult:
        """Flag a sentence that begins with a lowercase word.

        Added 2026-08-14. A tone-audit pass rewrote `we examine` to
        `this section examines` mid-sentence and left
        "...$\\rho_{\\text{energy}}$. this section introduces..." in two
        places. Obvious to a reader, invisible to every existing check.

        Skips code, math, inline code, index keys, URLs, tables, headings, and
        list items. Exempts abbreviations that end in a period (e.g., i.e.,
        vs., Fig., et al.) and the lowercase-by-convention terms from
        capitalization.md (torch.compile, im2col, bfloat16, p99, ...).
        """
        from cli.checks.prose_integrity import find_bad_sentence_starts
        return self._run_prose_integrity(
            root, find_bad_sentence_starts, "sentence-start",
            "sentence_starts_lowercase",
            lambda h: (f"Sentence starts with the lowercase word '{h.detail}'. "
                       f"Capitalize it, or rewrite so the clause joins the "
                       f"previous sentence."))

    def _run_manual_et_al(self, root: Path) -> ValidationRunResult:
        """Flag hand-typed 'Author et al.' in prose.

        Added 2026-08-14. citation.md forbids bare attributions: citeproc
        renders narrative `@key` as "Author et al. (year)", so typing it by
        hand either duplicates the rendered citation or leaves a claim the
        reader cannot trace to the bibliography.
        """
        from cli.checks.prose_integrity import find_manual_et_al
        return self._run_prose_integrity(
            root, find_manual_et_al, "manual-et-al", "manual_et_al",
            lambda h: (f"Hand-typed '{h.match}'. Use the narrative form "
                       f"`@key` instead — citeproc renders it as "
                       f"'{h.detail} et al. (year)' and keeps the claim "
                       f"traceable to the bibliography."))

    def _run_coined_nouns(self, root: Path) -> ValidationRunResult:
        """Flag the coined noun "ledger" anywhere it renders.

        Added 2026-10-13. A concept-map pass spread "ledger" across all four
        books; the author ruled it jargon and every use was replaced with the
        plain word for the record. The right word depends on context, so this
        flags and never fixes.
        """
        from cli.checks.prose_integrity import find_coined_nouns
        return self._run_prose_integrity(
            root, find_coined_nouns, "coined-nouns", "coined_noun",
            lambda h: (f"'{h.match}' is a banned coined noun. Name the record "
                       f"plainly for what it holds: list, log, table, record, "
                       f"or account."))

    def _run_underscore_italics(self, root: Path) -> ValidationRunResult:
        """Flag `_italic_` outside the Purpose hook question.

        Added 2026-08-14. emphasis.md reserves underscores exclusively for the
        Purpose hook; body prose uses asterisks. A fig/table audit pass
        converted `*statistical significance*` to underscores and it reached
        dev before a re-verification caught it.
        """
        from cli.checks.prose_integrity import find_underscore_italics
        return self._run_prose_integrity(
            root, find_underscore_italics, "underscore-italics",
            "underscore_italics",
            lambda h: (f"`{h.match}` uses underscore italics. Body prose uses "
                       f"asterisks (*{h.detail}*); underscores are reserved "
                       f"for the Purpose hook question."))

    def _run_standalone_prose(self, root: Path) -> ValidationRunResult:
        """Flag series-dependent volume naming in prose.

        Volumes in the curriculum must read as standalone books. Disallows
        referencing "this volume", "companion volume", "Volume I/II/III/IV", etc.,
        except when discussing physical/data volume (storage, sound, traffic)
        or inside code spans.
        """
        from cli.checks.prose_integrity import find_standalone_prose
        return self._run_prose_integrity(
            root, find_standalone_prose, "standalone-prose", "standalone_prose",
            lambda h: (f"Series-dependent volume reference '{h.match}'. "
                       f"The book must be standalone; use 'this book' or describe "
                       f"the topic directly instead of referencing volumes."))

    def _run_prose_integrity(self, root, finder, name, code, msg):
        """Shared driver for the prose-integrity detectors."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        for file in files:
            rel = self._relative_file(file)
            for hit in finder(self._read_text(file)):
                issues.append(ValidationIssue(
                    file=rel, line=hit.line, code=code, message=msg(hit),
                    severity="error", context=hit.context,
                ))
        return ValidationRunResult(
            name=name,
            description=f"{name} ({len(files)} files)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_percent_in_prose(self, root: Path) -> ValidationRunResult:
        """Flag the % symbol where body prose should spell out 'percent'.

        Symmetric inverse of ``_run_mitpress_percent_in_tables``. Per MIT Press
        ``books/shared/scripts/mit_press/AU_QUERY_RESPONSES.md`` Category H (aligned with Chicago §9.18),
        running prose spells out 'percent'; the % symbol is reserved for
        tables, equations, code, and labels inside figures.

        Detection lives in ``cli.checks.percent_prose`` and exempts every
        legitimate non-prose context: code, math, attributes, link/image
        targets, ``<style>`` CSS, HTML comments, caption / alt-text lines,
        table rows, and quoted material (a `%` inside double quotes is a
        verbatim quotation). Ranges need prose judgment ('30 to 50 percent'),
        so there is no auto-fixer — fix flagged lines by hand.
        """
        from cli.checks.percent_prose import find_prose_percent

        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            for hit in find_prose_percent(self._read_text(file)):
                if hit.is_range:
                    msg = (
                        f"Spell out 'percent' in body prose: '{hit.match}' is "
                        "part of a range — rewrite the whole range as "
                        "'X to Y percent' (e.g. '30 to 50 percent')."
                    )
                    suggestion = f"{hit.match} → (range) X to Y percent"
                else:
                    msg = (
                        "Spell out 'percent' in body prose, not the % symbol: "
                        f"'{hit.match}' → '{hit.replacement}'. (% stays in "
                        "tables, equations, code, and figures.)"
                    )
                    suggestion = f"{hit.match} → {hit.replacement}"
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(file),
                        line=hit.line,
                        code="percent_in_prose",
                        message=msg,
                        severity="error",
                        context=hit.context,
                        suggestion=suggestion,
                    )
                )

        return ValidationRunResult(
            name="percent-in-prose",
            description="Body prose spells out 'percent'; % only in tables/equations/code/figures",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Unit spacing  (style: "100 ms", "4 GB" — never "100ms" or "4GB")
    # ------------------------------------------------------------------

    # Number (optional decimal) immediately followed by unit with no space (invalid per book-prose.md).
    UNIT_SPACING_PATTERN = re.compile(
        r"\d+(?:\.\d+)?"
        r"(?:ms|GB|TB|MB|KB|Gbps|Mbps|Tbps|TFLOPS|GFLOPS|W)\b"
    )

    # ------------------------------------------------------------------
    # Prose masking shared by the unit/binary-unit scanners
    #
    # 2026-09-20: both scanners previously skipped only fenced code blocks, so
    # they fired inside inline math, inline code spans, and pipe-table cells —
    # exactly the contexts book-prose.md exempts. On Volume III that was 321 of
    # 354 binary-unit hits and 17 of 20 unit-spacing hits, all false positives.
    # Mask first, then match.
    # ------------------------------------------------------------------

    INLINE_MATH_PATTERN = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")
    INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")

    _UNIT_TOKEN_ALLOWLIST: Optional[frozenset] = None

    @classmethod
    def _unit_token_allowlist(cls) -> frozenset:
        """Tokens whose digit-letter run is a proper noun, not a missing space."""
        if cls._UNIT_TOKEN_ALLOWLIST is None:
            path = resolve_rule_path(default_repo_root(), "unit_token_allowlist.txt")
            entries = set()
            if path.exists():
                for raw in path.read_text(encoding="utf-8").splitlines():
                    entry = raw.split("#", 1)[0].strip()
                    if entry:
                        entries.add(entry)
            cls._UNIT_TOKEN_ALLOWLIST = frozenset(entries)
        return cls._UNIT_TOKEN_ALLOWLIST

    @classmethod
    def _mask_prose_line(cls, line: str) -> Optional[str]:
        """Blank out spans where units are allowed; return None to skip the line.

        Inline math and inline code keep their length so match offsets stay
        valid against the original line. Pipe-table rows are skipped whole.
        """
        if line.lstrip().startswith("|"):
            return None
        masked = cls.INLINE_MATH_PATTERN.sub(lambda m: "\x00" * len(m.group(0)), line)
        masked = cls.INLINE_CODE_PATTERN.sub(lambda m: "\x00" * len(m.group(0)), masked)
        return masked

    def _run_unit_spacing(self, root: Path) -> ValidationRunResult:
        """Flag number+unit with no space (e.g. 100ms → 100 ms, 4GB → 4 GB)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                masked = self._mask_prose_line(line)
                if masked is None:
                    continue
                allowlist = self._unit_token_allowlist()
                for m in self.UNIT_SPACING_PATTERN.finditer(masked):
                    # Widen to the whole surrounding token so a part number
                    # such as A100-SXM4-80GB is tested, not just its "80GB".
                    ts, te = m.start(), m.end()
                    while ts > 0 and (line[ts - 1].isalnum() or line[ts - 1] == "-"):
                        ts -= 1
                    while te < len(line) and (line[te].isalnum() or line[te] == "-"):
                        te += 1
                    if line[ts:te] in allowlist or m.group(0) in allowlist:
                        continue
                    context = line[max(0, m.start() - 2) : min(len(line), m.end() + 5)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="unit_spacing",
                            message="Insert space between number and unit (e.g. 100 ms not 100ms, 4 GB not 4GB)",
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="unit-spacing",
            description="Require space between number and unit (book-prose.md)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Binary units  (style: "GB" and "TB", not "GiB" or "TiB" in prose)
    # ------------------------------------------------------------------

    BINARY_UNITS_PATTERN = re.compile(r"\b(GiB|TiB|MiB|KiB)\b")

    def _run_binary_units(self, root: Path) -> ValidationRunResult:
        """Flag GiB/TiB in prose — use GB/TB per book-prose.md."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                masked = self._mask_prose_line(line)
                if masked is None:
                    continue
                for m in self.BINARY_UNITS_PATTERN.finditer(masked):
                    context = line[max(0, m.start() - 3) : min(len(line), m.end() + 3)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="binary_units",
                            message="Use GB/TB not GiB/TiB in prose (book-prose.md)",
                            severity="warning",
                            context=context,
                            suggestion=f"{m.group(1)} → {m.group(1).replace('i', '')}",
                        )
                    )

        return ValidationRunResult(
            name="binary-units",
            description="No GiB/TiB in prose — use GB/TB",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_currency_style(self, root: Path) -> ValidationRunResult:
        """Flag literal USD outside the single notation definition."""
        from cli.checks.currency_style import audit, iter_target_files

        start = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        scan_inputs = list(explicit_targets) if explicit_targets is not None else [root]
        target_files = iter_target_files(scan_inputs) if scan_inputs else []
        violations = audit(target_files) if target_files else []

        issues: List[ValidationIssue] = []
        for violation in violations:
            file_path = Path(violation.file)
            try:
                rel = str(file_path.resolve().relative_to(self.config_manager.book_dir))
            except ValueError:
                try:
                    rel = str(file_path.resolve().relative_to(self.config_manager.root_dir))
                except ValueError:
                    rel = violation.file
            issues.append(
                ValidationIssue(
                    file=rel,
                    line=violation.line,
                    code=violation.code,
                    message=violation.message,
                    severity="error",
                    context=violation.context,
                    suggestion=violation.suggestion,
                )
            )

        return ValidationRunResult(
            name="currency",
            description="Use $ in content; define USD once in notation",
            files_checked=len(target_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_rendered_currency_style(self, root: Path) -> ValidationRunResult:
        """Scan cached rendered HTML for visible currency/math artifacts."""
        from cli.checks.currency_style import audit_rendered_html, iter_html_files

        start = time.time()
        repo_root = self.config_manager.root_dir
        html_root = root
        if not root.is_file() and not list(iter_html_files([root])):
            html_root = repo_root  / "books" / "_build" / "html-audit"

        issues: List[ValidationIssue] = []
        if not html_root.exists():
            return self._result("rendered-currency", "Rendered currency audit", 0,
                                [self._missing_html_audit(html_root, repo_root)], start)

        html_files = iter_html_files([html_root])
        for violation in audit_rendered_html([html_root]):
            file_path = Path(violation.file)
            try:
                rel = str(file_path.resolve().relative_to(repo_root))
            except ValueError:
                rel = violation.file
            issues.append(
                ValidationIssue(
                    file=rel,
                    line=violation.line,
                    code=violation.code,
                    message=violation.message,
                    severity="error",
                    context=violation.context,
                    suggestion=violation.suggestion,
                )
            )

        return ValidationRunResult(
            name="rendered-currency",
            description="Scan rendered HTML for USD/$$/raw-LaTeX currency artifacts",
            files_checked=len(html_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Contractions  (forbidden in body prose per book-prose.md)
    # ------------------------------------------------------------------

    # Contraction → full form. Body prose forbids contractions as a deliberate
    # register choice, overriding the copy
    # editor's permissive "OK unless excessive." The lone exception is quoted
    # speech / direct dialogue, so we mask double-quoted spans before matching.
    CONTRACTION_EXPANSIONS = {
        "can't": "cannot", "don't": "do not", "it's": "it is", "we'll": "we will",
        "won't": "will not", "hasn't": "has not", "haven't": "have not",
        "isn't": "is not", "aren't": "are not", "wasn't": "was not",
        "weren't": "were not", "doesn't": "does not", "didn't": "did not",
        "wouldn't": "would not", "couldn't": "could not", "shouldn't": "should not",
        "that's": "that is", "there's": "there is", "here's": "here is",
        "what's": "what is", "you're": "you are", "we're": "we are",
        "they're": "they are", "they've": "they have", "let's": "let us",
        "who's": "who is",
    }
    CONTRACTIONS_PATTERN = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in CONTRACTION_EXPANSIONS) + r")\b",
        re.IGNORECASE,
    )

    def _run_mitpress_contractions(self, root: Path) -> ValidationRunResult:
        """Flag contractions in prose — use full forms (cannot, do not, etc.)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if stripped.startswith("|") or stripped.startswith("<!--"):
                    continue
                # §10.11 exception: quoted speech / dialogue. Blank inline code
                # and double-quoted spans so contractions there are not flagged.
                masked = re.sub(r"`[^`]*`", "", line)
                masked = re.sub(r'"[^"]*"', "", masked)
                masked = re.sub(r"“[^”]*”", "", masked)
                for m in self.CONTRACTIONS_PATTERN.finditer(masked):
                    found = m.group()
                    full = self.CONTRACTION_EXPANSIONS[found.lower()]
                    if found[0].isupper():
                        full = full[0].upper() + full[1:]
                    context = masked[max(0, m.start() - 2): min(len(masked), m.end() + 2)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="contractions",
                            message=(
                                f"Contractions forbidden in body prose (§10.11): "
                                f"'{found}' → '{full}'."
                            ),
                            severity="warning",
                            context=context,
                            suggestion=f"{found} → {full}",
                        )
                    )

        return ValidationRunResult(
            name="contractions",
            description="No contractions in body prose (book-prose.md)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_spelling_dict(self, root: Path) -> ValidationRunResult:
        """Enforce the MIT Press canonical spelling dictionary (§10.7).

        Flags the unambiguous spelling/hyphenation errors and proper-noun
        miscapitalizations (trade-off, dataset, data center, Wi-Fi, GPUDirect,
        TinyML, …). Detection lives in ``cli.checks.mitpress_terms`` — shared
        with the ``mitpress-terms`` format auto-fixer — and masks code, math,
        cross-references, footnotes, and attributes, and skips glossary files
        (their keys follow the §10.14 lowercase convention). Context-sensitive
        adj/predicate pairs (compute-bound, open-source, real-time) are out of
        scope. Auto-fix: ``./binder/binder format mitpress-terms``.
        """
        from cli.checks.mitpress_terms import find_in_text, should_skip_file

        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        for file in files:
            if should_skip_file(file):
                continue
            for hit in find_in_text(self._read_text(file)):
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(file),
                        line=hit.line,
                        code="mitpress_spelling",
                        message=(
                            f"Canonical spelling (§10.7): '{hit.match}' → "
                            f"'{hit.replacement}'. Auto-fix with "
                            "'./binder/binder format mitpress-terms'."
                        ),
                        severity="error",
                        context=hit.context,
                        suggestion=f"{hit.match} → {hit.replacement}",
                    )
                )

        return ValidationRunResult(
            name="spelling-dict",
            description="MIT Press canonical spellings §10.7 (trade-off, dataset, Wi-Fi, …)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Unblended prose  (paragraph split with leading space after period)
    # ------------------------------------------------------------------

    def _run_unblended_prose(self, root: Path) -> ValidationRunResult:
        """Flag line starting with single space after previous line ended with period."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for i in range(1, len(lines)):
                if lines[i - 1].strip().startswith("```"):
                    in_code = not in_code
                if in_code:
                    continue
                prev = lines[i - 1].strip()
                curr = lines[i]
                if not prev.endswith("."):
                    continue
                if not (len(curr) > 1 and curr[0] == " " and curr[1].isupper()):
                    continue
                context = (curr[:60] + "…") if len(curr) > 60 else curr
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(file),
                        line=i + 1,
                        code="unblended_prose",
                        message="Paragraph likely split: line starts with space after period — merge into one paragraph",
                        severity="warning",
                        context=context.strip(),
                    )
                )

        return ValidationRunResult(
            name="unblended-prose",
            description="Detect wrongly split paragraphs (leading space after period)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Times spacing  (space after $\\times$ before word/unit per book-prose.md)
    # ------------------------------------------------------------------

    # $\times$ followed immediately by letter or ( with no separating space.
    TIMES_SPACING_PATTERN = re.compile(r"\$\\times\s*\$(?=[a-zA-Z\(])")

    def _run_times_spacing(self, root: Path) -> ValidationRunResult:
        """Flag $\\times$ immediately followed by word/paren with no space."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for m in self.TIMES_SPACING_PATTERN.finditer(line):
                    context = line[max(0, m.start() - 2) : min(len(line), m.end() + 10)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="times_spacing",
                            message="Add space after $\\times$ before word or unit (e.g. $\\times$ speedup)",
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="times-spacing",
            description="Space after $\\times$ before word/unit (book-prose.md)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Times product spacing (space around $\times$ in product expressions)
    # ------------------------------------------------------------------

    # Catch tight $\times$ in product expressions involving inline code or
    # numbers.  Multiplier patterns like `val`$\times$ speedup (space after,
    # followed by a word) are intentional and NOT flagged.
    #
    # Patterns flagged (all need spaces around $\times$):
    #   `val`$\times$`val`   — inline × inline
    #   `val`$\times$3       — inline × number
    #   3$\times$`val`       — number × inline
    #   `val`$\times$$math$  — inline × math span
    TIMES_PRODUCT_PATTERNS = [
        # inline × inline:  `..`$\times$`..`
        re.compile(r"`\$\\times\$`"),
        # inline × number:  `..`$\times$<digit>
        re.compile(r"`\$\\times\$\d"),
        # number × inline:  <digit>$\times$`..`
        re.compile(r"\d\$\\times\$`"),
        # inline × math:    `..`$\times$$..$ (tight dollar after times)
        re.compile(r"`\$\\times\$\$"),
    ]

    def _run_times_product_spacing(self, root: Path) -> ValidationRunResult:
        """Flag tight $\\times$ in product expressions (should be spaced)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                for pat in self.TIMES_PRODUCT_PATTERNS:
                    for m in pat.finditer(line):
                        context = line[max(0, m.start() - 10) : min(len(line), m.end() + 10)].strip()
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="times_product_spacing",
                                message="Add space around $\\times$ in product (e.g. ` $\\times$ ` not `$\\times$`)",
                                severity="warning",
                                context=context,
                            )
                        )

        return ValidationRunResult(
            name="times-product-spacing",
            description="Space around $\\times$ in product expressions",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Math: LaTeX leaks inside attribute strings (titles + captions + alt text)
    # ------------------------------------------------------------------
    #
    # WHY THIS EXISTS
    #
    # Quarto runs Pandoc's math parser only on document body prose. Attribute
    # values — callout `title="..."`, `fig-cap`, `tbl-cap`, `lst-cap`,
    # `fig-alt`, `tbl-alt` — are extracted as plain strings and reused by
    # downstream consumers (HTML lightbox `<img title="...">` tooltip, EPUB
    # bookmarks, screen readers, PDF outline). Any LaTeX inside them either
    # renders as literal `\command` / `^{N}` / `$..$` or, in the lightbox
    # case, leaks raw LaTeX into the hover tooltip. See the audit retrospective
    # in the project prose style guide ("Anti-pattern: LaTeX inside attribute
    # strings"). Fix by switching to Unicode (×, ³, α, β, ρ, ≤, ≥, →, ∞, …).
    #
    # FAILURE MODES CAUGHT
    #   1. Callout `title="..."` containing $...$, \command, or ^{...}/_{N}
    #      → ERROR (never renders correctly, in any output format)
    #   2. fig-cap/tbl-cap/etc. with bare `^{N}` or `_{N}` outside `$...$`
    #      → ERROR (LaTeX-only syntax; renders literally without delimiters)
    #   3. fig-cap/tbl-cap with inline `$\command$` math fragments
    #      → WARNING (caption renders fine, but lightbox tooltip leaks raw
    #      LaTeX). Reserve $...$ for genuinely complex math; prefer Unicode
    #      for short fragments like ρ, ≤, ×.

    # Backslash-LaTeX commands commonly seen leaking. Kept conservative —
    # adding new commands here is safe (more catches), but any addition that
    # introduces false positives in legitimate prose should be reviewed.
    _ATTR_LATEX_COMMANDS = (
        r"times|frac|approx|alpha|beta|gamma|delta|epsilon|zeta|eta|theta|"
        r"iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|"
        r"omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega|"
        r"sqrt|sum|int|cdot|leq|geq|neq|partial|nabla|infty|"
        r"log|ln|exp|min|max|pm|mp|forall|exists|in|notin|to|gets|"  # codespell:ignore notin
        r"mapsto|rightarrow|Rightarrow|prod|equiv|sim|propto|"
        r"land|lor|neg|text|mathbf|mathit|mathcal|mathbb"
    )
    _ATTR_LATEX_CMD_RE = re.compile(rf"\\(?:{_ATTR_LATEX_COMMANDS})\b")
    # Candidate `$...$` span. We post-filter the captured inner content with
    # _looks_like_math() to reject currency false positives like
    # `$500 outweighs ... ($100)` where two unescaped `$` digit-prefixes
    # bracket a sentence that is not math at all.
    _ATTR_DOLLAR_MATH_RE = re.compile(r"(?<!\\)\$([^\s$][^$\n]*?)(?<!\\)\$")
    _ATTR_CARET_BRACE_RE = re.compile(r"(?<![A-Za-z0-9_])\^\{[^}\n]{1,40}\}")
    _ATTR_UNDER_BRACE_RE = re.compile(r"(?<![A-Za-z0-9_])_\{[^}\n]{1,40}\}")

    @classmethod
    def _looks_like_math(cls, content: str) -> bool:
        """True iff a `$...$` span's inner content is plausibly math.

        Distinguishes real math from unescaped-currency false positives like
        `$500 outweighs ... ($100)`. Heuristic:

          - Anything with a backslash command, `^{...}` superscript, or
            `_{...}` subscript is math.
          - A span whose first character is a digit AND that contains no
            LaTeX-y signals (backslash / ^ / _) is treated as currency
            (false positive: `$500 outweighs ... ($100)` matches the
            outer regex but is two adjacent dollar-prefixed amounts).
          - Otherwise (single symbols like `$B$`, equations like `$T=0.5$`,
            short mixes like `$y < 0$`) — math.
        """
        if not content:
            return False
        if "\\" in content or "^{" in content or "_{" in content:
            return True
        if content[0].isdigit():
            return False
        return True

    @classmethod
    def _has_attr_math(cls, value: str) -> bool:
        """True iff *value* contains a `$...$` math span (after currency
        false-positive filtering)."""
        return any(cls._looks_like_math(m.group(1))
                   for m in cls._ATTR_DOLLAR_MATH_RE.finditer(value))

    # Callout open fence with title= attribute (single line; multi-line attr
    # values are rare in this codebase and intentionally out of scope here).
    _CALLOUT_TITLE_RE = re.compile(
        r"""^:::+\s*\{[^}]*\btitle\s*=\s*"([^"]*)"[^}]*\}\s*$"""
    )
    # YAML caption-like keys at top of a chunk options block or block YAML.
    # Match e.g. `fig-cap: "..."`, `fig-cap: '...'`, `fig-cap: bare text`.
    _YAML_CAP_RE = re.compile(
        r"""^(?P<indent>\s*)(?:\#\|\s*)?(?P<key>fig-cap|tbl-cap|lst-cap|fig-alt|tbl-alt)\s*:\s*(?P<value>.*?)\s*$"""
    )
    # Inline div attribute: `{#fig-x ... fig-cap="..." fig-alt="..."}` or
    # similar single-line attribute blocks. Match any of the cap/alt keys.
    _INLINE_CAP_RE = re.compile(
        r"""\b(?P<key>fig-cap|tbl-cap|lst-cap|fig-alt|tbl-alt)\s*=\s*"(?P<value>[^"]*)\""""
    )

    @classmethod
    def _strip_quotes(cls, raw: str) -> str:
        """Remove one pair of matching single or double quotes around a stripped value."""
        s = raw.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            return s[1:-1]
        return s

    @classmethod
    def _strip_inline_math(cls, value: str) -> str:
        """Remove `$...$` math spans so we can scan the *non-math* remainder
        for bare `^{}`/`_{}` that should have been wrapped in dollars.

        Only strips spans that pass the math heuristic — currency false
        positives (`$500 ... $100`) are left in place because they're
        not math zones we want to ignore for the bare-brace scan.
        """
        def _sub(m: re.Match) -> str:
            """Blank out a dollar span that looks like math; keep currency-like spans."""
            return " " if cls._looks_like_math(m.group(1)) else m.group(0)
        return cls._ATTR_DOLLAR_MATH_RE.sub(_sub, value)

    def _scan_title_value(self, value: str) -> List[tuple]:
        """Return list of (code, severity, message_suffix) for issues in a
        callout `title=` value. Math NEVER renders inside title; flag any."""
        out: list[tuple] = []
        if self._has_attr_math(value):
            out.append(("attr_title_math", "error",
                        "callout title= contains $...$ — math is not parsed in attribute values; use Unicode (×, ³, α, β, ρ, …)"))
        elif self._ATTR_LATEX_CMD_RE.search(value):
            out.append(("attr_title_latex", "error",
                        "callout title= contains a LaTeX command — markdown is not parsed in attribute values; use Unicode"))
        if self._ATTR_CARET_BRACE_RE.search(value) or self._ATTR_UNDER_BRACE_RE.search(value):
            out.append(("attr_title_brace", "error",
                        "callout title= contains ^{...} or _{...} — use Unicode superscript/subscript (³, ₂, …)"))
        return out

    # Lightbox tooltip leak applies to fig-cap only — Quarto's lightbox is
    # image-specific. Listing captions (lst-cap), table captions (tbl-cap),
    # and alt text (fig-alt/tbl-alt) do not get a lightbox tooltip and so
    # cannot leak through that channel. Math in those caps still renders
    # correctly; warning about a non-existent leak there is just noise.
    _LIGHTBOX_AFFECTED_KEYS = frozenset({"fig-cap"})

    def _scan_caption_value(self, key: str, value: str, include_lightbox: bool = False) -> List[tuple]:
        """Return list of (code, severity, message_suffix) for issues in a
        fig-cap/tbl-cap/lst-cap/fig-alt/tbl-alt value.

        Math IS parsed inside the body of these captions, so `$...$` is
        valid markup. Two failure modes:

          - Bare `^{}/_{}` outside `$...$` is an error (LaTeX-only syntax;
            won't render without delimiters). Applies to all caption-like
            attribute keys.
          - Inline `$...$` math in fig-cap renders fine in the caption
            itself but Quarto's lightbox plugin extracts the caption string
            for the `<img title>` hover tooltip with markdown stripped,
            leaking raw LaTeX. Hover-only HTML cosmetic artifact; surfaces
            only when *include_lightbox=True* (opt-in) and only for
            fig-cap (other keys don't drive a lightbox).
        """
        out: list[tuple] = []
        non_math = self._strip_inline_math(value)
        if self._ATTR_CARET_BRACE_RE.search(non_math) or self._ATTR_UNDER_BRACE_RE.search(non_math):
            out.append((f"{key.replace('-', '_')}_bare_brace", "error",
                        f"{key} contains bare `^{{...}}` / `_{{...}}` outside `$...$` — wrap in `$...$` or use Unicode (³, ₂, …)"))
        if (include_lightbox and key in self._LIGHTBOX_AFFECTED_KEYS
                and self._has_attr_math(value)):
            out.append((f"{key.replace('-', '_')}_lightbox_leak", "warning",
                        f"{key} contains `$...$` math — the caption renders fine, but Quarto's lightbox copies this string into the `<img title>` tooltip with markdown stripped, leaking raw LaTeX. Prefer Unicode for short fragments."))
        return out

    def _run_attr_latex_leaks(self, root: Path, include_lightbox: bool = False) -> ValidationRunResult:
        """LaTeX leakage inside Quarto attribute strings.

        ``include_lightbox`` (default False) opts into surfacing the
        warning class for fig-cap/tbl-cap math fragments that leak into
        the HTML lightbox tooltip. Off by default so pre-commit only
        blocks on true rendering errors.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            text = self._read_text(file)
            lines = text.splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                # Track fenced code blocks so we don't scan code samples
                # that legitimately contain `title="..."` or `fig-cap=...`.
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue

                # 1. Callout title= attribute
                m = self._CALLOUT_TITLE_RE.match(line)
                if m:
                    value = m.group(1)
                    for code, severity, message in self._scan_title_value(value):
                        issues.append(ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code=code,
                            message=message,
                            severity=severity,
                            context=stripped[:160],
                        ))

                # 2. YAML-style caption / alt key (chunk options or block YAML)
                ym = self._YAML_CAP_RE.match(line)
                if ym and not stripped.startswith(":::") and not stripped.startswith("{"):
                    key = ym.group("key")
                    value = self._strip_quotes(ym.group("value"))
                    if value:
                        for code, severity, message in self._scan_caption_value(key, value, include_lightbox):
                            issues.append(ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code=code,
                                message=message,
                                severity=severity,
                                context=stripped[:160],
                            ))

                # 3. Inline div attribute: {... fig-cap="..." ...}
                for im in self._INLINE_CAP_RE.finditer(line):
                    key = im.group("key")
                    value = im.group("value")
                    for code, severity, message in self._scan_caption_value(key, value, include_lightbox):
                        issues.append(ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code=code,
                            message=message,
                            severity=severity,
                            context=stripped[:160],
                        ))

        return ValidationRunResult(
            name="attr-leaks",
            description="LaTeX inside attribute strings (callout title=, fig-cap, tbl-cap, fig-alt, tbl-alt)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Code: LaTeX inside *_str Python exports (the original bug)
    # ------------------------------------------------------------------
    #
    # WHY THIS EXISTS
    #
    # The `_str` suffix is the project's convention for "this Python value is
    # plain text destined for an inline `{python}` substitution". Inline
    # `{python}` substitutions happen AFTER Pandoc's math parser runs, so any
    # raw LaTeX (`$...$`, `\\command`, `^{...}`) embedded in a `_str` export
    # survives into the rendered output as literal text. The fix is either:
    #   - Wrap the export in fmt_math() — and rename it `_math` so the
    #     suffix tells the next reader "this is a Markdown-wrapped LaTeX
    #     object, not a plain string."
    #   - Or compute and emit the value as plain text / Unicode.
    # See the project prose style guide ("Anti-pattern: bare LaTeX inside a
    # `_str` export").

    # `_str` assignments inside Python code blocks. Capture the variable name
    # so we can include it in the error message and skip `_math`/other names.
    _STR_ASSIGN_RE = re.compile(
        r"""^\s*(?P<lhs>[A-Za-z_][A-Za-z0-9_.]*_str)\s*=\s*(?P<rhs>[fFrR]{0,2}["'].*)$"""
    )
    # Common LaTeX commands likely to appear inside an f-string. Pre-compiled
    # with the leading backslash already escaped for the Python source.
    _STR_LATEX_CMD_RE = re.compile(rf"\\\\(?:{_ATTR_LATEX_COMMANDS})\b")
    # `$...$` math span inside a Python string. Conservative on two axes:
    #   1. Requires a non-space char immediately after the opening `$` to
    #      avoid matching legitimate uses of `$` for currency in plain prose.
    #   2. Excludes `$` immediately followed by `{` — that is f-string
    #      substitution syntax for currency formatting (`f"${rate:.0f}"`),
    #      which writes a literal `$` followed by the substituted value.
    #      Math spans never have `${`-form openings.
    _STR_DOLLAR_MATH_RE = re.compile(r"(?<!\\)\$(?!\{)[^\s$][^$\n]{0,80}?(?<!\\)\$")
    # `^{...}` inside a Python string — LaTeX-only syntax, never legitimate
    # in a plain `_str` value.
    _STR_CARET_BRACE_RE = re.compile(r"\^\{[^}\n]{1,40}\}")
    # Comment / docstring discriminator: skip lines that are obviously
    # docstrings or comments (these don't affect rendering).
    _PY_COMMENT_RE = re.compile(r"^\s*#")

    def _run_str_latex_leak(self, root: Path) -> ValidationRunResult:
        """`*_str` exports must be plain text — no embedded LaTeX."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        block_start = re.compile(r"^```\{python\}")
        block_end = re.compile(r"^```\s*$")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_python = False
            for idx, line in enumerate(lines, 1):
                if block_start.match(line):
                    in_python = True
                    continue
                if block_end.match(line):
                    in_python = False
                    continue
                if not in_python:
                    continue
                if self._PY_COMMENT_RE.match(line):
                    continue

                m = self._STR_ASSIGN_RE.match(line)
                if not m:
                    continue
                lhs = m.group("lhs")
                rhs = m.group("rhs")

                hits: list[tuple] = []
                if self._STR_DOLLAR_MATH_RE.search(rhs):
                    hits.append(("str_export_dollar_math",
                                 f"`{lhs}` contains `$...$` math — `_str` exports must be plain text. "
                                 f"Rename to `{lhs[:-4]}_math` and wrap in `fmt_math(...)`."))
                if self._STR_LATEX_CMD_RE.search(rhs):
                    hits.append(("str_export_latex_cmd",
                                 f"`{lhs}` contains a LaTeX command (`\\\\times`, `\\\\frac`, `\\\\alpha`, …) — "
                                 f"`_str` exports must be plain text. Rename to `{lhs[:-4]}_math` and wrap in `fmt_math(...)`."))
                if self._STR_CARET_BRACE_RE.search(rhs):
                    hits.append(("str_export_caret_brace",
                                 f"`{lhs}` contains `^{{...}}` / `_{{...}}` — `_str` exports must be plain text. "
                                 f"Rename to `{lhs[:-4]}_math` and wrap in `fmt_math(...)`, or emit Unicode (³, ₂, …)."))

                for code, message in hits:
                    issues.append(ValidationIssue(
                        file=self._relative_file(file),
                        line=idx,
                        code=code,
                        message=message,
                        severity="error",
                        context=line.strip()[:160],
                    ))

        return ValidationRunResult(
            name="str-latex-leak",
            description="*_str Python exports must not contain raw LaTeX (use fmt_math())",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Math: full HTML render audit (delegates to binder/tools/audit/math_render/audit_math_rendering.py)
    # ------------------------------------------------------------------
    #
    # WHY THIS EXISTS
    #
    # The static `attr-leaks` and `str-latex-leak` checks catch the source-
    # level patterns we know about. The render audit is the empirical fallback:
    # it actually builds each chapter's HTML and scans the *rendered* output
    # for any LaTeX that escaped MathJax — including failure modes we haven't
    # written a static check for yet. It is also the source of truth for the
    # lightbox-tooltip leak class.
    #
    # SLOW. Wired through `binder check math --scope render-audit` so it can
    # be run interactively or in CI, and registered as a `manual`-stage hook
    # in `.pre-commit-config.yaml` (do not let it block routine commits).

    def _run_math_render_audit(self, root: Path) -> ValidationRunResult:
        """Build each chapter's HTML and scan for unrendered LaTeX leakage.

        Delegates to `binder/tools/audit/math_render/audit_math_rendering.py`. This is slow
        (~10 minutes for the full book) and is registered as a manual-stage
        pre-commit hook; it is NOT run on every commit.
        """
        start = time.time()
        repo_root = self.config_manager.root_dir
        script = repo_root / "binder" / "tools" / "audit" / "math_render" / "audit_math_rendering.py"
        issues: List[ValidationIssue] = []
        if not script.exists():
            issues.append(ValidationIssue(
                file=str(script.relative_to(repo_root)) if script.is_absolute() else str(script),
                line=0,
                code="render_audit_missing",
                message="Render-audit script not found — expected binder/tools/audit/math_render/audit_math_rendering.py",
                severity="error",
                context="",
            ))
            return ValidationRunResult(
                name="render-audit",
                description="Full HTML build + leak scan (delegates to binder/tools/audit/math_render/)",
                files_checked=0,
                issues=issues,
                elapsed_ms=int((time.time() - start) * 1000),
            )

        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        # The audit script writes audit-math-report.json; surface the summary
        # line + nonzero exit as a single issue if there was leakage.
        if proc.returncode != 0:
            tail = (proc.stdout or "").strip().splitlines()
            summary = next((line for line in reversed(tail)
                            if "leaky" in line.lower() or "fail" in line.lower()),
                           tail[-1] if tail else "render audit reported leaks")
            issues.append(ValidationIssue(
                file="audit-math-report.json",
                line=0,
                code="render_audit_leaks",
                message=f"Render audit found leaks (exit {proc.returncode}): {summary}. "
                        f"See audit-math-report.md for details.",
                severity="error",
                context="",
            ))

        return ValidationRunResult(
            name="render-audit",
            description="Full HTML build + leak scan (delegates to binder/tools/audit/math_render/)",
            files_checked=0,
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_math_canonical(self, root: Path) -> ValidationRunResult:
        """math --scope canonical: fmt-family and suffix discipline for LEGO cells."""
        from cli.checks.math_canonical import audit

        start = time.time()
        qmd_files = self._qmd_files(root)
        violations = audit(qmd_files) if qmd_files else []

        issues = self._issues_from_violations(violations)

        return ValidationRunResult(
            name="math-canonical",
            description="fmt-family + _str/_math/_eq/_frac suffix discipline",
            files_checked=len(qmd_files) if qmd_files else len({v.file for v in violations}),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_fmt_prose_contract(self, root: Path) -> ValidationRunResult:
        """math --scope prose-contract: formatter-owned glyphs match prose use."""
        from cli.checks.fmt_prose_contract import check_file

        start = time.time()
        qmd_files = self._qmd_files(root)

        issues: List[ValidationIssue] = []
        for qmd in qmd_files:
            for violation in check_file(qmd):
                issues.append(ValidationIssue(
                    file=self._relative_file(Path(violation.file).resolve()),
                    line=violation.line,
                    code=violation.code,
                    message=violation.msg,
                    severity="error",
                    context=f"{{python}} {violation.ref}",
                ))

        return ValidationRunResult(
            name="fmt-prose-contract",
            description="Formatter-owned glyph/unit prose contract",
            files_checked=len(qmd_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_math_multiplier_style(self, root: Path) -> ValidationRunResult:
        """math --scope multiplier-style: multiplier and times typography."""
        from cli.checks.math_multiplier_style import audit

        start = time.time()
        qmd_files = self._qmd_files(root)
        violations = audit([root])

        issues = self._issues_from_violations(violations)

        return ValidationRunResult(
            name="math-multiplier-style",
            description="Multiplier suffixes, Unicode times, and product spacing",
            files_checked=len(qmd_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_fmt_semantic_suffix(self, root: Path) -> ValidationRunResult:
        """math --scope suffix-semantics: value-kind must be a typed formatter."""
        from cli.checks.fmt_semantic_suffix import audit

        start = time.time()
        qmd_files = self._qmd_files(root)
        violations = audit([root])

        issues = self._issues_from_violations(violations)

        return ValidationRunResult(
            name="fmt-semantic-suffix",
            description="Value-kind (percent/multiplier/pp/scale) must be a typed formatter",
            files_checked=len(qmd_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Purpose sections must be unnumbered
    # ------------------------------------------------------------------

    def _run_purpose_unnumbered(self, root: Path) -> ValidationRunResult:
        """Ensure all '## Purpose' headings have {.unnumbered}."""
        return _import_check_module("structure_checks").run_purpose_unnumbered(self, root)

    def _run_purpose_stack(self, root: Path) -> ValidationRunResult:
        """Ensure every chapter has Purpose section, architecture stack SVG, and hook question."""
        return _import_check_module("structure_checks").run_purpose_stack(self, root)

    def _run_div_fences(self, root: Path) -> ValidationRunResult:
        """Flag ::: or :::: lines with trailing text instead of {.class} or closure."""
        return _import_check_module("markup_checks").run_div_fences(self, root)

    @classmethod
    def _load_custom_callout_classes(cls, config_path: Path) -> frozenset[str]:
        """Return ``callout-*`` class names declared in *config_path*."""
        return _import_check_module("markup_checks").load_custom_callout_classes(config_path)

    def _allowed_callout_classes(self) -> frozenset[str]:
        """Combine standard Quarto callouts with project-declared custom callout classes."""
        return _import_check_module("markup_checks").allowed_callout_classes(self)

    def _run_callout_structure(self, root: Path) -> ValidationRunResult:
        """Validate generic callout mechanics from book-prose §4."""
        return _import_check_module("markup_checks").run_callout_structure(self, root)

    def _run_callout_schema(self, root: Path) -> ValidationRunResult:
        """Enforce a uniform bold-label structure per callout type."""
        return _import_check_module("markup_checks").run_callout_schema(self, root)

    # ==================================================================
    # MIT PRESS CHECKS (§10 of book-prose-merged.md)
    # ==================================================================

    def _run_mitpress_percent_in_captions(self, root: Path) -> ValidationRunResult:
        """Flag % in fig-cap/tbl-cap prose — should be 'percent' (§10.2)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        pct_in_cap = re.compile(r'(fig-cap|tbl-cap)="([^"]*)"')
        pct_pat = re.compile(r"\d\s*%")

        for file in files:
            for idx, line in enumerate(self._read_text(file).splitlines(), 1):
                for cap_m in pct_in_cap.finditer(line):
                    cap_text = cap_m.group(2)
                    for m in pct_pat.finditer(cap_text):
                        context = cap_text[max(0, m.start() - 10) : m.end() + 10].strip()
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="mitpress_percent_in_caption",
                                message='Use "percent" not "%" in fig-cap/tbl-cap prose (§10.2)',
                                severity="warning",
                                context=context,
                            )
                        )

        return ValidationRunResult(
            name="mitpress-percent-in-captions",
            description="No % in figure/table captions — spell out 'percent' (MIT Press §10.2)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_spaced_emdash(self, root: Path) -> ValidationRunResult:
        """Flag spaced em dashes (word — word) in prose — should be closed (word—word)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        spaced_em = re.compile(r"\S — \S")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if stripped.startswith("#|") or stripped.startswith("# "):
                    continue
                # Table placeholder dashes are fine
                if "| —" in line or "— |" in line:
                    continue
                if "fig-cap=" in line or "fig-alt=" in line or "title=" in line:
                    continue
                for m in spaced_em.finditer(line):
                    context = line[max(0, m.start() - 5) : min(len(line), m.end() + 15)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_spaced_emdash",
                            message="Close up em dash: word—word not word — word (§1)",
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="mitpress-spaced-emdash",
            description="No spaced em dashes in prose — use word—word (MIT Press §1)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_spaced_slash(self, root: Path) -> ValidationRunResult:
        """Flag spaced slashes (word / word) in prose — should be closed (word/word)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        spaced_slash = re.compile(r"[a-zA-Z0-9]\s+/\s+[a-zA-Z0-9]")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            in_html_comment = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if in_html_comment:
                    if "-->" in stripped:
                        in_html_comment = False
                    continue
                if stripped.startswith("<!--"):
                    if "-->" not in stripped:
                        in_html_comment = True
                    continue
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if stripped.startswith("#|") or stripped.startswith("# "):
                    continue
                for m in spaced_slash.finditer(line):
                    context = line[max(0, m.start() - 5) : min(len(line), m.end() + 15)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_spaced_slash",
                            message="Close up slash: word/word not word / word (§1)",
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="mitpress-spaced-slash",
            description="No spaced slashes in prose — use word/word (MIT Press §1)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_vs_period(self, root: Path) -> ValidationRunResult:
        """Flag bare 'vs' without period — should be 'vs.' (§10.5)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        # Match ' vs ' in prose (space-bounded) NOT followed by '.'
        bare_vs = re.compile(r"(?<= )vs(?=[ ,;:)\]])")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if stripped.startswith("#|") or stripped.startswith("#"):
                    continue
                # Skip lines with IDs, labels, URLs, fig-attributes, index, tables
                if any(skip in line for skip in ["{#", "@sec-", "@fig-", "@tbl-",
                       "fig-cap=", "fig-alt=", "title=", "http", "-vs-",
                       "\\index{", "`{python}", "| "]):
                    continue
                for m in bare_vs.finditer(line):
                    context = line[max(0, m.start() - 10) : min(len(line), m.end() + 10)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_vs_period",
                            message='Use "vs." with period, not bare "vs" (§10.5)',
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="mitpress-vs-period",
            description='Use "vs." not bare "vs" (MIT Press §10.5)',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_eg_ie_comma(self, root: Path) -> ValidationRunResult:
        """Flag missing comma after e.g. and i.e. (§10.10)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        # e.g. or i.e. followed by a space and a word (no comma)
        missing_comma = re.compile(r"\b(e\.g|i\.e)\.\s+(?!,)(\w)")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|"):
                    continue
                for m in missing_comma.finditer(line):
                    context = line[max(0, m.start() - 5) : min(len(line), m.end() + 15)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_eg_ie_comma",
                            message='Missing comma after e.g./i.e. — write "e.g.," or "i.e.," (§10.10)',
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="mitpress-eg-ie-comma",
            description='Comma after e.g. and i.e. (MIT Press §10.10)',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_quote_punctuation(self, root: Path) -> ValidationRunResult:
        """Flag periods and commas placed outside quotation marks per CMOS §6.9 / MIT Press §10."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        # Match closing double quote or right double quotation mark followed immediately by period or comma
        quote_punct_pat = re.compile(r"(\w+)([\"”])([,\.])")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            in_comment = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                if stripped.startswith("<!--"):
                    if "-->" not in stripped:
                        in_comment = True
                    continue
                if in_comment:
                    if "-->" in stripped:
                        in_comment = False
                    continue
                if stripped.startswith("#"):
                    continue

                # Mask inline code, math, and Quarto attribute blocks
                masked = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)
                masked = re.sub(r"\$\$?[^$]+\$\$?", lambda m: " " * len(m.group(0)), masked)
                masked = re.sub(r"\{[^{}]*\}", lambda m: " " * len(m.group(0)), masked)
                masked = re.sub(r"\]\([^)]+\)", lambda m: " " * len(m.group(0)), masked)

                for m in quote_punct_pat.finditer(masked):
                    word = m.group(1)
                    quote = m.group(2)
                    punct = m.group(3)
                    context = line[max(0, m.start() - 10) : min(len(line), m.end() + 15)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="quote_punctuation_placement",
                            message=(
                                f"Period or comma placed outside quotation marks ('{quote}{punct}'); "
                                f"move punctuation inside quotes (e.g. '{punct}{quote}') per CMOS §6.9 / MIT Press §10"
                            ),
                            severity="warning",
                            context=context,
                            suggestion=f"{word}{punct}{quote}",
                        )
                    )

        return ValidationRunResult(
            name="mitpress-quote-punctuation",
            description='Periods and commas inside quotation marks (CMOS §6.9 / MIT Press §10)',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_acknowledgements(self, root: Path) -> ValidationRunResult:
        """Flag British spelling 'Acknowledgements' — should be 'Acknowledgments' (American)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            lines = self._read_text(file).splitlines()
            for idx, line in enumerate(lines, 1):
                if "Acknowledgements" in line:
                    context = line.strip()[:80]
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_acknowledgements",
                            message='Use American spelling "Acknowledgments" not "Acknowledgements"',
                            severity="warning",
                            context=context,
                        )
                    )

        return ValidationRunResult(
            name="mitpress-acknowledgements",
            description='American spelling: "Acknowledgments" not "Acknowledgements"',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_capitalized_refs(self, root: Path) -> ValidationRunResult:
        """Flag capitalized prose references: 'Chapter 12' → 'chapter 12' (§10.4)."""
        return _import_check_module("refs_checks").run_mitpress_capitalized_refs(self, root)

    def _run_xref_sentence_start_case(self, root: Path) -> ValidationRunResult:
        """Flag crossref prefix casing that fights sentence position."""
        return _import_check_module("refs_checks").run_xref_sentence_start_case(self, root)

    def _run_unlinked_prose_refs(self, root: Path) -> ValidationRunResult:
        """Flag unlinked hardcoded prose references such as 'Appendix B' or 'Section 3.1'."""
        return _import_check_module("refs_checks").run_unlinked_prose_refs(self, root)

    def _run_cross_volume_epub_refs(self, root: Path) -> ValidationRunResult:
        """Flag cross-volume reference targets that will break single-volume EPUB/HTML builds."""
        return _import_check_module("refs_checks").run_cross_volume_epub_refs(self, root)

    def _run_callout_title_hygiene(self, root: Path) -> ValidationRunResult:
        """Flag callout blocks with generic titles, missing titles, or broken markup."""
        return _import_check_module("markup_checks").run_callout_title_hygiene(self, root)

    def _run_callout_title_case(self, root: Path) -> ValidationRunResult:
        """Enforce sentence-case on callout title attributes."""
        return _import_check_module("markup_checks").run_callout_title_case(self, root)

    def _run_unclosed_html_comments(self, root: Path) -> ValidationRunResult:
        """Flag unclosed <!-- HTML comment tags that silently swallow prose and code."""
        return _import_check_module("markup_checks").run_unclosed_html_comments(self, root)

    def _run_cross_chapter_callout_ref(self, root: Path) -> ValidationRunResult:
        """Flag \\ref{} to callout ids defined in a different file."""
        return _import_check_module("markup_checks").run_cross_chapter_callout_ref(self, root)

    def _run_raw_tex_inline_value(self, root: Path) -> ValidationRunResult:
        """Flag raw LaTeX boxes wrapping inline {python} values in prose (dropped by HTML)."""
        return _import_check_module("markup_checks").run_raw_tex_inline_value(self, root)

    def _run_missing_image_files(self, root: Path) -> ValidationRunResult:
        """Flag local image file references in QMD files that do not exist on disk."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        md_img_re = re.compile(r"!\[.*?\]\(([^)]+)\)")
        html_img_re = re.compile(r'<img\s+[^>]*src=["\']([^"\']+)["\']')

        repo_root = self.config_manager.root_dir

        for file in files:
            text = self._read_text(file)
            lines = text.splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|") or stripped.startswith("<!--"):
                    continue

                for m in md_img_re.finditer(line):
                    src = m.group(1).strip()
                    if src.startswith(("http://", "https://", "data:", "#")):
                        continue
                    src_clean = src.split()[0].strip('"\'')
                    if src_clean.startswith("/"):
                        img_path = (repo_root / "books" / src_clean.lstrip("/")).resolve()
                        if not img_path.exists():
                            img_path = (repo_root / src_clean.lstrip("/")).resolve()
                    else:
                        img_path = (file.parent / src_clean).resolve()
                    if not img_path.exists():
                        context = stripped[:100]
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="missing_image_file",
                                message=f"Image file '{src_clean}' referenced in QMD does not exist on disk at '{self._relative_file(img_path)}'",
                                severity="error",
                                context=context,
                            )
                        )

                for m in html_img_re.finditer(line):
                    src = m.group(1).strip()
                    if src.startswith(("http://", "https://", "data:", "#")):
                        continue
                    src_clean = src.split()[0].strip('"\'')
                    if src_clean.startswith("/"):
                        img_path = (repo_root / "books" / src_clean.lstrip("/")).resolve()
                        if not img_path.exists():
                            img_path = (repo_root / src_clean.lstrip("/")).resolve()
                    else:
                        img_path = (file.parent / src_clean).resolve()
                    if not img_path.exists():
                        context = stripped[:100]
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="missing_image_file",
                                message=f"HTML img src '{src_clean}' referenced in QMD does not exist on disk at '{self._relative_file(img_path)}'",
                                severity="error",
                                context=context,
                            )
                        )

        return ValidationRunResult(
            name="missing-image-files",
            description="Flag local image file references that do not exist on disk",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # Prefixes for the book's custom numbered callouts are declared once, in
    # config/shared/base/custom-numbered-blocks.yml (`classes: <name>: prefix:`).
    # Read them from that file rather than hardcoding a list here, so adding a
    # new numbered callout type extends this check automatically.
    CUSTOM_BLOCKS_CONFIG = (
        Path(__file__).resolve().parents[3]
        / "books" / "config" / "shared" / "base" / "custom-numbered-blocks.yml"
    )

    def _custom_callout_prefixes(self) -> List[str]:
        """Prefixes declared in custom-numbered-blocks.yml, longest-first."""
        return _import_check_module("refs_checks").custom_callout_prefixes(self)

    def _run_callout_ref_form(self, root: Path) -> ValidationRunResult:
        """Custom numbered callouts must be referenced with \\ref{id}, not @id."""
        return _import_check_module("refs_checks").run_callout_ref_form(self, root)

    def _run_redundant_xref_prefix(self, root: Path) -> ValidationRunResult:
        """Flag redundant prose nouns preceding native cross-references."""
        return _import_check_module("refs_checks").run_redundant_xref_prefix(self, root)

    def _run_mitpress_above_below(self, root: Path) -> ValidationRunResult:
        """Flag 'above'/'below' spatial references — use @sec- cross-refs or 'earlier'/'later'."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        spatial = re.compile(
            r"\b(as shown above|as shown below|see above|see below|discussed above|"
            r"discussed below|mentioned above|mentioned below|described above|"
            r"described below|noted above|noted below|"
            r"outlined above|outlined below|listed above|listed below)\b",
            re.IGNORECASE,
        )

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|") or stripped.startswith("#"):
                    continue
                for m in spatial.finditer(line):
                    context = line[max(0, m.start() - 10) : min(len(line), m.end() + 10)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="mitpress_above_below",
                            message='Use @sec-/@fig- cross-refs or "earlier"/"later", not "above"/"below"',
                            severity="warning",
                            context=context,
                            suggestion="Replace spatial phrase with a section cross-reference (@sec-...) or temporal word ('earlier' / 'later')",
                        )
                    )

        return ValidationRunResult(
            name="mitpress-above-below",
            description='No "above"/"below" spatial refs — use cross-refs or "earlier"/"later"',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_self_referential_xref(self, root: Path) -> ValidationRunResult:
        """Flag self-referential @sec- cross-references within their own section scope."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        heading_pattern = re.compile(r'^(#{1,6})\s+.*\{#(sec-[^\}\s]+)\}')
        xref_pattern = re.compile(r'(@[Ss]ec-[a-zA-Z0-9_-]+)')

        for file in files:
            lines = self._read_text(file).splitlines()
            stack = []
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|"):
                    continue

                h_match = heading_pattern.match(stripped)
                if h_match:
                    level = len(h_match.group(1))
                    sec_id = h_match.group(2).lower()
                    while stack and stack[-1]['level'] >= level:
                        stack.pop()
                    stack.append({'level': level, 'sec_id': sec_id})
                    continue

                if not stack or stripped.startswith("#") or stripped.startswith("//"):
                    continue

                # A chapter's own H1 id is in scope for the whole file, so
                # book-level structure that legitimately names this chapter
                # alongside its siblings would otherwise always self-trigger.
                # Two such shapes are not "see this section" references:
                #   - a range endpoint: "@sec-boundary through @sec-brain"
                #   - a roadmap or synthesis table that lists every chapter,
                #     as a row ("| ... | @sec-frontier | ...") or its caption
                # Rewriting either to "this section" would corrupt the artifact.
                is_table_row = stripped.startswith("|") or stripped.startswith(": ")
                span_ids = {
                    ("sec" + sid).lower()
                    for pair in SELF_XREF_SPAN_RE.findall(stripped)
                    for sid in pair
                }

                xrefs = xref_pattern.findall(stripped)
                if xrefs:
                    active_ids = {s['sec_id'] for s in stack}
                    for xref in xrefs:
                        ref_id = xref.lstrip('@').lower()
                        if is_table_row or ref_id in span_ids:
                            continue
                        if ref_id in active_ids:
                            context = stripped[max(0, stripped.find(xref) - 15) : min(len(stripped), stripped.find(xref) + len(xref) + 15)].strip()
                            issues.append(
                                ValidationIssue(
                                    file=self._relative_file(file),
                                    line=idx,
                                    code="mitpress_self_referential_xref",
                                    message=f'Avoid self-referential section cross-reference "{xref}" within its own section scope',
                                    severity="warning",
                                    context=context,
                                    suggestion=f"Remove self-referential '{xref}' or refer to current section directly ('this section')",
                                )
                            )

        return ValidationRunResult(
            name="mitpress-self-referential-xref",
            description='No self-referential @sec- cross-references within their own section scope',
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_mitpress_hyphen_range(self, root: Path) -> ValidationRunResult:
        """Flag hyphen in number ranges — should use en dash (100–200 not 100-200)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        hyphen_range = re.compile(r"(?<!CVE-)\b(\d{2,})-(\d{2,})")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|"):
                    continue
                # Skip math, URLs, labels, code refs
                if "$" in line or "http" in line or "{#" in line or "@" in line:
                    continue
                if stripped.startswith("|"):
                    continue
                for m in hyphen_range.finditer(line):
                    a, b = int(m.group(1)), int(m.group(2))
                    if b > a and a >= 10:  # likely a range
                        context = line[max(0, m.start() - 10) : min(len(line), m.end() + 10)].strip()
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="mitpress_hyphen_range",
                                message=f'Use en dash for ranges: {m.group(1)}–{m.group(2)} not {m.group()} (§2)',
                                severity="warning",
                                context=context,
                                suggestion=f"Use en-dash for number range: '{m.group(1)}--{m.group(2)}'",
                            )
                        )

        return ValidationRunResult(
            name="mitpress-hyphen-range",
            description="En dash for number ranges (100–200 not 100-200, MIT Press §2)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Cross-chapter footnote duplicates  (ported from audit_footnotes_cross_chapter.py)
    # ------------------------------------------------------------------

    def _run_footnote_cross_chapter(self, root: Path) -> ValidationRunResult:
        """Find duplicate footnote IDs across chapters."""
        return _import_check_module("footnotes_checks").run_footnote_cross_chapter(self, root)

    def _run_footnote_capitalization(self, root: Path) -> ValidationRunResult:
        """footnotes --scope capitalization: flag lowercase footnote openings."""
        return _import_check_module("footnotes_checks").run_footnote_capitalization(self, root)

    def _run_footnote_definition_shape(self, root: Path) -> ValidationRunResult:
        """Footnote definition lines must match one canonical opener shape."""
        return _import_check_module("footnotes_checks").run_footnote_definition_shape(self, root)

    def _run_footnote_slug_taxonomy(self, root: Path) -> ValidationRunResult:
        """Validate that footnote IDs follow canonical 3-token / 2-hyphen fn-topic-slug format."""
        return _import_check_module("footnotes_checks").run_footnote_slug_taxonomy(self, root)

    def _run_footnote_silence_rule(self, root: Path) -> ValidationRunResult:
        """Flag elementary SI unit definitions or generic CS 101 glosses."""
        return _import_check_module("footnotes_checks").run_footnote_silence_rule(self, root)

    def _run_footnote_physical_units(self, root: Path) -> ValidationRunResult:
        """Flag physical unit capitalization mismatches (e.g. PJ/bit instead of pJ/bit)."""
        return _import_check_module("footnotes_checks").run_footnote_physical_units(self, root)

    def _run_footnote_sentence_count(self, root: Path) -> ValidationRunResult:
        """Enforce maximum 3 sentences per footnote definition (Litmus Gate 4)."""
        return _import_check_module("footnotes_checks").run_footnote_sentence_count(self, root)

    def _run_footnote_lead_in_colon_capitalization(self, root: Path) -> ValidationRunResult:
        """Enforce CMOS §6.63 / §14.19 bold lead-in colon capitalization."""
        return _import_check_module("footnotes_checks").run_footnote_lead_in_colon_capitalization(self, root)

    # ------------------------------------------------------------------
    # Table content validation  (delegated to validate_tables.py)
    # ------------------------------------------------------------------

    def _run_table_content(self, root: Path) -> ValidationRunResult:
        """Validate grid table content (bare pipes, fracs, HTML entities)."""
        try:
            from cli.checks.table_content import validate_file
        except ImportError:
            from binder.cli.checks.table_content import validate_file

        t0 = time.time()
        qmd_files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        for qmd in qmd_files:
            try:
                table_issues = validate_file(qmd)
            except Exception as exc:  # report a crash instead of passing the file
                issues.append(self._checker_error(self._relative_file(qmd), 0, "content", exc))
                continue
            for ti in table_issues:
                rel = self._display_path(ti.file, root)
                issues.append(ValidationIssue(
                    file=rel, line=ti.line, code=ti.code,
                    message=ti.message, severity=ti.severity,
                    context=(ti.context or "")[:160],
                ))
        return ValidationRunResult(
            name="table-content",
            description="Grid table content invariants (bare pipes, fracs, HTML entities)",
            files_checked=len(qmd_files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # ------------------------------------------------------------------
    # Spelling checks
    # ------------------------------------------------------------------

    def _run_spelling(self, root: Path, kind: str) -> ValidationRunResult:
        """Run the prose or TikZ spell check; aspell must be on PATH.

        Without aspell the prose check cannot run at all and the TikZ check
        falls back to its typo table, so either way the run reports it.
        """
        import shutil

        from cli.checks import spelling_prose, spelling_tikz

        t0 = time.time()
        has_aspell = shutil.which("aspell") is not None
        issues: List[ValidationIssue] = []
        if not has_aspell:
            issues.append(self._missing_tool(
                "aspell_missing", "aspell",
                "Install it (brew install aspell, or apt-get install aspell aspell-en), then rerun."))
        qmd_files = self._qmd_files(root) if has_aspell or kind == "tikz" else []
        for qmd in qmd_files:
            if kind == "prose":
                for err in spelling_prose.check_file(qmd):
                    issues.append(ValidationIssue(
                        file=self._relative_file(qmd),
                        line=err.get("line", 0),
                        code="spelling-prose",
                        message=f"Misspelled: {', '.join(err.get('misspelled', []))}",
                        severity="warning",
                        context=err.get("text", "")[:120],
                        suggestion="Correct the spelling, or add a legitimate term to "
                                   "books/config/binder/rules/spelling_prose_allowlist.txt.",
                    ))
            else:
                for err in spelling_tikz.check_file(qmd, use_aspell=has_aspell):
                    issues.append(ValidationIssue(
                        file=self._relative_file(qmd),
                        line=err.get("line", 0),
                        code="spelling-tikz",
                        message=f"TikZ text typo: {', '.join(err.get('suggestions', []))}",
                        severity="warning",
                        context=err.get("context", "")[:120],
                        suggestion="Correct the spelling, or add a legitimate TikZ term to "
                                   "books/config/binder/rules/spelling_tikz_allowlist.txt.",
                    ))
        description = ("Spell check prose text (aspell)" if kind == "prose"
                       else "Spell check TikZ diagram text (aspell)")
        return self._result(f"spelling-{kind}", description, len(qmd_files), issues, t0)

    def _run_spelling_prose(self, root: Path) -> ValidationRunResult:
        """Spell check prose text (requires aspell)."""
        return self._run_spelling(root, "prose")

    def _run_spelling_tikz(self, root: Path) -> ValidationRunResult:
        """Spell check TikZ diagram text (requires aspell)."""
        return self._run_spelling(root, "tikz")

    # ------------------------------------------------------------------
    # EPUB validation
    #
    # Three scopes share this section, each targeting a different layer of
    # the EPUB build pipeline. See binder/cli/commands/_epub_checks.py for
    # the per-check logic and the rationale for the layering.
    #
    #   hygiene   — source-level invariants (pre-build, fast, pre-commit)
    #   epubcheck — W3C validator on built artifacts (post-build, CI)
    #   structure — legacy custom checks on built EPUB (no Java required)
    # ------------------------------------------------------------------

    def _run_epub_hygiene(self, root: Path, *, fix: bool = False) -> ValidationRunResult:
        """Run the pre-commit-grade EPUB source hygiene checks.

        Walks `books/**/*.svg` and `books/**/*.bib`
        looking for the four source-level patterns that produced FATAL
        or ERROR-level epubcheck failures in April 2026:

          1. C0 control chars inside SVG aria-label attributes
          2. Duplicate `<marker id="X"/>` defs inside one SVG
          3. BibTeX `\\_` or `\\%` escapes inside url= / http doi= fields
          4. Raw `<` or `>` inside those same URL fields

        Runs in <1s and is safe to invoke from pre-commit on every push.

        When `fix=True` (from `--fix`), the detected issues are rewritten
        in place first, so the returned issue list holds only what the fix
        could not repair; the description reports how many were fixed.
        """
        from cli.commands._epub_checks import (
            find_hygiene_issues,
            fix_hygiene_issues,
        )

        t0 = time.time()
        # Walk from repo root so the check sees both volumes.
        repo_root = Path(__file__).resolve().parents[3]

        fixes: Dict[str, int] = {}
        if fix:
            fixes = fix_hygiene_issues(repo_root)

        epub_issues, files_checked = find_hygiene_issues(repo_root)

        issues = [
            ValidationIssue(
                file=e.file,
                line=e.line,
                code=e.code,
                message=e.message,
                severity="error",  # hygiene issues are always blocking
                context=e.context,
            )
            for e in epub_issues
        ]

        description = "EPUB source hygiene (SVG + BibTeX invariants)"
        if fix:
            touched = sum(fixes.values())
            description += (
                f" — --fix applied: "
                f"{fixes.get('svg_c0_chars_removed', 0)} C0 chars stripped, "
                f"{fixes.get('svg_duplicate_markers', 0)} duplicate markers removed, "
                f"{fixes.get('bib_url_rewrites', 0)} URL-field rewrites "
                f"(touched {touched} total)"
            )

        return ValidationRunResult(
            name="epub-hygiene",
            description=description,
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _check_baseline(
        self,
        *,
        baseline_path: Optional[str],
        update_baseline: bool,
        per_volume_counts: Dict[str, Dict[str, int]],
    ) -> List[ValidationIssue]:
        """Ratchet: compare per-volume counts against a recorded baseline.

        If *baseline_path* is None, do nothing (the flat --max-fatal /
        --max-errors thresholds take over in the caller).

        If *update_baseline* is True, rewrite the baseline file with the
        current counts and return an empty issue list. This is the way
        to lower the ceiling after a cleanup lands.

        Otherwise: load the baseline file, compare to current counts,
        and return a synthetic ValidationIssue per volume + severity
        that regressed.
        """
        if baseline_path is None:
            if update_baseline:
                # No path to update into — emit a clear error.
                return [ValidationIssue(
                    file="(baseline)", line=0,
                    code="EPUBCHECK-BASELINE-NO-PATH",
                    message="--update-baseline supplied without --baseline PATH",
                    severity="error",
                )]
            return []

        import datetime as _dt
        import json as _json

        baseline_file = Path(baseline_path)

        # --- Update mode ------------------------------------------------
        if update_baseline:
            payload = {
                "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "generated_by": "binder check epub --scope epubcheck --update-baseline",
                "description": (
                    "Max allowed per-volume epubcheck counts. "
                    "`./binder/binder check epub --scope epubcheck --baseline <this>` "
                    "fails only if any current count exceeds the recorded "
                    "value. Run `--update-baseline` again after a cleanup "
                    "to lower the ceiling."
                ),
                "volumes": per_volume_counts,
            }
            baseline_file.parent.mkdir(parents=True, exist_ok=True)
            baseline_file.write_text(_json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            console.print(
                f"[green]✓ Baseline updated:[/green] {baseline_file} "
                f"[dim]({len(per_volume_counts)} volumes recorded)[/dim]"
            )
            return []

        # --- Compare mode -----------------------------------------------
        if not baseline_file.exists():
            return [ValidationIssue(
                file=str(baseline_file), line=0,
                code="EPUBCHECK-BASELINE-MISSING",
                message=(
                    f"Baseline file not found: {baseline_file}. Initialize "
                    "with `./binder/binder check epub --scope epubcheck "
                    f"--baseline {baseline_file} --update-baseline`."
                ),
                severity="error",
            )]

        try:
            payload = _json.loads(baseline_file.read_text(encoding="utf-8"))
        except _json.JSONDecodeError as e:
            return [ValidationIssue(
                file=str(baseline_file), line=0,
                code="EPUBCHECK-BASELINE-INVALID",
                message=f"Baseline file is not valid JSON: {e}",
                severity="error",
            )]

        recorded = payload.get("volumes", {}) or {}
        issues: List[ValidationIssue] = []
        any_under = False

        for vol, counts in per_volume_counts.items():
            base = recorded.get(vol, {})
            for severity in ("FATAL", "ERROR", "WARNING"):
                current = counts.get(severity, 0)
                allowed = int(base.get(severity, 0))
                if current > allowed:
                    issues.append(ValidationIssue(
                        file="(epubcheck baseline)",
                        line=0,
                        code=f"EPUBCHECK-BASELINE-{severity}",
                        message=(
                            f"{vol}: {severity} count regressed — current "
                            f"{current} > baseline {allowed} (delta "
                            f"+{current - allowed}). Fix the underlying "
                            f"issues or run `--update-baseline` after "
                            f"verifying this is an accepted increase."
                        ),
                        severity="error",
                    ))
                elif current < allowed:
                    any_under = True

        if any_under and not issues:
            console.print(
                "[dim]ⓘ epubcheck counts are under baseline in one or more "
                "volumes; run `--update-baseline` to lower the ceiling.[/dim]"
            )

        return issues

    @staticmethod
    def _missing_epub() -> ValidationIssue:
        """Issue for an EPUB scope that found no built EPUB to read."""
        return ValidationIssue(
            file="books/_build/epub-vol*/",
            line=0,
            code="epub_missing",
            message="No built EPUB found under books/_build/epub-vol*/; nothing was checked.",
            severity="error",
            suggestion="Build one first: ./binder/binder build epub --vol1 (or --vol2 ...)",
        )

    def _run_epub_smoke(self, root: Path) -> ValidationRunResult:
        """Reader-compatibility smoke checks against the built EPUB(s).

        Epubcheck validates EPUB 3 spec conformance. This scope catches
        patterns that pass epubcheck but break specific readers:

          * CSS custom properties (`--var`, `var(--x)`) that older
            ClearView / Tolino firmware cannot resolve.
          * External resource references (`src="https://..."`,
            `<link href="https://...">`) that EPUB readers do not fetch.

        Runs against every EPUB discovered under `_build/epub-vol*/`.
        Does not require Java — safe to run on any dev machine.
        """
        from cli.commands._epub_checks import (
            _discover_built_epubs,
            run_smoke_checks_on,
        )

        t0 = time.time()
        repo_root = Path(__file__).resolve().parents[3]
        epubs = _discover_built_epubs(repo_root)

        if not epubs:
            return self._result("epub-smoke", "EPUB reader-compatibility smoke", 0,
                                [self._missing_epub()], t0)

        all_issues: List[ValidationIssue] = []
        for epub in epubs:
            for e in run_smoke_checks_on(epub, repo_root=repo_root):
                all_issues.append(ValidationIssue(
                    file=e.file,
                    line=e.line,
                    code=e.code,
                    message=e.message,
                    # Smoke issues are advisory (warnings), not blockers,
                    # because they flag reader-subset behavior rather than
                    # spec violations. Promote to error by fixing at source.
                    severity=e.severity,
                ))

        return ValidationRunResult(
            name="epub-smoke",
            description=(
                f"EPUB reader-compatibility smoke "
                f"({len(epubs)} EPUB(s) scanned)"
            ),
            files_checked=len(epubs),
            issues=all_issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_epubcheck(
        self,
        root: Path,
        *,
        max_fatal: int = 0,
        max_errors: Optional[int] = None,
        baseline_path: Optional[str] = None,
        update_baseline: bool = False,
    ) -> ValidationRunResult:
        """Run the W3C `epubcheck` validator against the built EPUBs.

        Discovers every `books/_build/epub-vol*/*.epub` (most recent
        per volume), invokes `epubcheck --json -` on each, parses the
        JSON message array, and converts each message to a
        `ValidationIssue`. Also emits GitHub Actions `::error` annotations
        when running under CI so the findings appear inline on PR diffs.

        Threshold semantics
        -------------------
        Any FATAL above *max_fatal* marks the run as failed. Any ERROR
        above *max_errors* (when supplied) marks the run as failed.
        ERRORs below the threshold are still reported in the issue list
        so reviewers see them; they just do not fail the build. The
        default `max_errors=None` treats ERRORs as report-only, which
        matches the current grandfathered CI policy.
        """
        from cli.commands._epub_checks import (
            _discover_built_epubs,
            emit_github_annotations,
            run_epubcheck_on,
        )

        t0 = time.time()
        repo_root = Path(__file__).resolve().parents[3]
        epubs = _discover_built_epubs(repo_root)

        if not epubs:
            # Asking to validate EPUBs that do not exist is a failure: in CI
            # it means the artifact download landed somewhere else.
            return self._result("epubcheck", "epubcheck", 0, [self._missing_epub()], t0)

        all_issues: List[ValidationIssue] = []
        per_volume_counts: Dict[str, Dict[str, int]] = {}
        total_fatal = 0
        total_errors = 0

        for epub in epubs:
            # Derive a stable volume key from the parent directory name.
            # `_build/epub-vol1/foo.epub` → "vol1"; falls back to the
            # EPUB's stem if the path layout is unexpected.
            vol_key = epub.parent.name.replace("epub-", "") or epub.stem

            epub_issues, counts = run_epubcheck_on(epub, repo_root=repo_root)
            emit_github_annotations(epub_issues)

            per_volume_counts[vol_key] = {
                "FATAL": counts.get("FATAL", 0),
                "ERROR": counts.get("ERROR", 0),
                "WARNING": counts.get("WARNING", 0),
            }
            total_fatal += counts.get("FATAL", 0)
            total_errors += counts.get("ERROR", 0)

            for e in epub_issues:
                all_issues.append(ValidationIssue(
                    file=e.file,
                    line=e.line,
                    code=e.code,
                    message=e.message,
                    # Map FATAL to "error" for ValidationIssue (which only
                    # has error/warning/info). The code field and message
                    # preserve the FATAL distinction for the summary line
                    # below so the user sees FATAL vs ERROR counts.
                    severity="error" if e.severity in ("fatal", "error") else e.severity,
                ))

        # --- Ratchet / baseline handling --------------------------------
        # The baseline is per-volume, per-severity. Semantics:
        #   current == baseline  → pass silently
        #   current <  baseline  → pass; print a hint that the baseline
        #                          can be tightened (don't auto-update
        #                          without --update-baseline to avoid
        #                          silently lowering the bar).
        #   current >  baseline  → fail; emit a synthetic issue with the
        #                          per-volume delta so reviewers see what
        #                          regressed.
        baseline_issues = self._check_baseline(
            baseline_path=baseline_path,
            update_baseline=update_baseline,
            per_volume_counts=per_volume_counts,
        )
        all_issues.extend(baseline_issues)

        # Threshold enforcement (applied only when the ratchet is not in
        # use — supplying --baseline tells the tool to use the ratchet
        # instead of flat thresholds).
        if baseline_path is None:
            if total_fatal > max_fatal:
                all_issues.append(ValidationIssue(
                    file="(epubcheck)",
                    line=0,
                    code="EPUBCHECK-FATAL-THRESHOLD",
                    message=(
                        f"FATAL count {total_fatal} exceeds threshold "
                        f"{max_fatal} — Kindle / ClearView will reject this EPUB."
                    ),
                    severity="error",
                ))
            if max_errors is not None and total_errors > max_errors:
                all_issues.append(ValidationIssue(
                    file="(epubcheck)",
                    line=0,
                    code="EPUBCHECK-ERROR-THRESHOLD",
                    message=(
                        f"ERROR count {total_errors} exceeds threshold "
                        f"{max_errors}. Tighten or fix the underlying RSC-* issues."
                    ),
                    severity="error",
                ))

        # Build the description so the user sees the severity summary even
        # when all issues are warnings/info.
        desc = (
            f"epubcheck ({len(epubs)} EPUB(s); "
            f"{total_fatal} FATAL, {total_errors} ERROR)"
        )

        return ValidationRunResult(
            name="epubcheck",
            description=desc,
            files_checked=len(epubs),
            issues=all_issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # ------------------------------------------------------------------
    # PDF: built-artifact verification (pdftotext cross-ref scan)
    # ------------------------------------------------------------------

    def _resolve_pdf_volumes(
        self,
        root: Path,
        quarto_dir: Path,
        vol1: bool = False,
        vol2: bool = False,
        vol3: bool = False,
        vol4: bool = False,
        tinytorch: bool = False,
    ) -> List[str]:
        """Resolve the target volumes to verify for PDF artifact checks.

        Preserves all explicitly requested volume flags. If no explicit flags were
        provided, checks whether `root` points directly to a single volume directory,
        defaulting to ["vol1", "vol2"] when running at whole-repository scope.

        Args:
            root: Root path provided to validation runner.
            quarto_dir: Books/Quarto directory path.
            vol1: True if Volume I explicitly requested.
            vol2: True if Volume II explicitly requested.
            vol3: True if Volume III explicitly requested.
            vol4: True if Volume IV explicitly requested.
            tinytorch: True if TinyTorch volume explicitly requested.

        Returns:
            List of volume identifier strings to check.
        """
        volumes: List[str] = []
        if vol1:
            volumes.append("vol1")
        if vol2:
            volumes.append("vol2")
        if vol3:
            volumes.append("vol3")
        if vol4:
            volumes.append("vol4")
        if tinytorch:
            volumes.append("tinytorch")
        if volumes:
            return volumes
        from cli.core.discovery import discover_volumes
        all_vols = discover_volumes(quarto_dir)
        if root and root.name in all_vols:
            return [root.name]
        return ["vol1", "vol2"]


    def _pdf_targets(self, root: Path, flags: Dict[str, bool]) -> Tuple[Path, Path, List[str]]:
        """Return ``(repo_root, quarto_dir, volumes)`` for a built-PDF scope."""
        repo_root = Path(__file__).resolve().parents[3]
        quarto_dir = repo_root / "books"
        return repo_root, quarto_dir, self._resolve_pdf_volumes(root, quarto_dir, **flags)

    @staticmethod
    def _pdf_rel(pdf_path: Path, repo_root: Path) -> str:
        """Display path of a built PDF, relative to the repo when possible."""
        try:
            return str(pdf_path.relative_to(repo_root))
        except ValueError:
            return str(pdf_path)

    def _pdf_issue(self, issue: Any, pdf_path: Path, vol: str, repo_root: Path) -> ValidationIssue:
        """Convert a ``_pdf_checks.PdfIssue`` into a ValidationIssue with a next step."""
        suggestion = {
            "missing-pdf": f"This scope reads the rendered PDF; build it first: ./binder/binder build pdf --{vol}",
            "pdftotext-missing": "Install poppler (brew install poppler), then rerun.",
        }.get(issue.code, "")
        return ValidationIssue(
            file=self._pdf_rel(pdf_path, repo_root),
            line=0,
            code=issue.code,
            message=issue.message,
            severity=issue.severity,
            context=f"count={issue.count}" if issue.count > 1 else "",
            suggestion=suggestion,
        )

    def _missing_pdf(self, pdf_path: Path, vol: str, repo_root: Path) -> ValidationIssue:
        """Issue for a PDF scope whose input artifact has not been built."""
        from cli.commands._pdf_checks import PdfIssue

        return self._pdf_issue(
            PdfIssue(code="missing-pdf",
                     message=f"PDF not found: {self._pdf_rel(pdf_path, repo_root)}; nothing was checked."),
            pdf_path, vol, repo_root)

    @staticmethod
    def _missing_tool(code: str, tool: str, install: str) -> ValidationIssue:
        """Issue for a scope that cannot run because a tool or package is missing."""
        return ValidationIssue(
            file="(environment)",
            line=0,
            code=code,
            message=f"{tool} is not available, so this scope could not run.",
            severity="error",
            suggestion=install,
        )

    def _run_pdf_verify(
        self,
        root: Path,
        *,
        log_path: Optional[str] = None,
        **flags: bool,
    ) -> ValidationRunResult:
        """pdf --scope verify: verify built volume PDFs and report failures as issues.

        Volumes come from the volume flags or the scanned root. Each PDF is checked with
        ``log_path`` or the log left by the build. A failing volume reports every issue
        plus any failed checklist row that has no issue of its own; its last issue carries
        the formatted checklist as context.
        """
        from cli.commands._pdf_checks import format_checklist, default_log_path, verify_volume_pdf

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        # An explicit --log wins; otherwise fall back to the log the build left
        # beside the .tex, so log-based gates run without extra ceremony.
        log = Path(log_path) if log_path else None

        issues: List[ValidationIssue] = []
        for vol in volumes:
            result = verify_volume_pdf(quarto_dir, vol, log_path=log or default_log_path(quarto_dir, vol))
            if result.ok:
                continue
            vol_issues = [self._pdf_issue(i, result.pdf_path, vol, repo_root) for i in result.issues]
            reported = {i.code for i in result.issues}
            for row in result.checks:
                # The artifact row is covered by the missing-pdf issue.
                if row.passed or row.skipped or row.is_warning or row.check_id in reported \
                        or row.check_id == "artifact":
                    continue
                vol_issues.append(ValidationIssue(
                    file=self._pdf_rel(result.pdf_path, repo_root),
                    line=0,
                    code=row.check_id,
                    message=f"Failed: {row.label}",
                    severity="error",
                    suggestion="Run ./binder/binder layout overlaps to locate the pages.",
                ))
            if vol_issues:
                vol_issues[-1].context = format_checklist(result)[:300]
            issues.extend(vol_issues)

        return self._result("pdf-verify", f"Built PDF verification ({', '.join(volumes)})",
                            len(volumes), issues, t0)

    def _run_pdf_numbering(self, root: Path, **flags: bool) -> ValidationRunResult:
        """pdf --scope numbering: scan built volume PDFs for object-numbering regressions."""
        from cli.commands._pdf_checks import default_pdf_path, scan_pdf_numbering

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        issues: List[ValidationIssue] = []
        for vol in volumes:
            pdf_path = default_pdf_path(quarto_dir, vol)
            issues.extend(self._pdf_issue(i, pdf_path, vol, repo_root) for i in scan_pdf_numbering(pdf_path))

        return self._result(
            "pdf-numbering", f"Built PDF object-numbering regression scan ({', '.join(volumes)})",
            len(volumes), issues, t0)

    def _run_pdf_figure_font_floor(self, root: Path, *, floor_pt: float = 6.0,
                                   **flags: bool) -> ValidationRunResult:
        """pdf --scope figure-font-floor: printed point size of figure text.

        For every page carrying a numbered figure caption, collects text spans
        below ``floor_pt`` whose font is not a math font (math sub/superscripts
        are legitimately small) and that sit above the caption line. One issue
        per figure page, with the smallest size seen.
        """
        from cli.commands._pdf_checks import default_pdf_path

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return self._result(
                "pdf-figure-font-floor", "Printed figure text size", 0,
                [self._missing_tool("pymupdf_missing", "PyMuPDF (import fitz)",
                                    "pip install pymupdf into the venv that runs binder")], t0)
        issues: List[ValidationIssue] = []
        checked = 0
        math_font = re.compile(r"math|cmsy|cmmi|cmex|msam|msbm|stix", re.I)
        for vol in volumes:
            pdf_path = default_pdf_path(quarto_dir, vol)
            if not pdf_path.exists():
                issues.append(self._missing_pdf(pdf_path, vol, repo_root))
                continue
            checked += 1
            doc = fitz.open(str(pdf_path))
            for pno in range(len(doc)):
                page = doc[pno]
                text = page.get_text("text")
                caps = re.findall(r"Figure (\d+\.\d+|[A-Z]\.\d+):", text)
                if not caps:
                    continue
                small = []
                for block in page.get_text("dict")["blocks"]:
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            if span["text"].strip() and span["size"] < floor_pt and not math_font.search(span["font"]):
                                small.append(span["size"])
                if len(small) >= 3:
                    issues.append(ValidationIssue(
                        file=self._pdf_rel(pdf_path, repo_root), line=pno + 1,
                        code="figure-font-floor", severity="warning",
                        message=f"Figure {', '.join(sorted(set(caps)))}: {len(small)} text spans print below {floor_pt:g} pt (smallest {min(small):.1f} pt)",
                        suggestion="Enlarge the figure's text or shrink its canvas so text prints at "
                                   f"{floor_pt:g} pt or more (line = PDF page).",
                    ))
        return self._result("pdf-figure-font-floor",
                            f"Printed figure text size ({', '.join(volumes)})", checked, issues, t0)

    def _run_pdf_table_spacing(self, root: Path, **flags: bool) -> ValidationRunResult:
        """pdf --scope table-spacing: find table rules jammed against following text.

        Scans each selected volume's built PDF and keeps the severity set by the scanner.
        """
        import importlib.util

        from cli.commands._pdf_checks import default_pdf_path, scan_table_prose_spacing

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        if importlib.util.find_spec("pdfplumber") is None:
            return self._result(
                "pdf-table-spacing", "Rendered PDF table/prose spacing scan", 0,
                [self._missing_tool("pdfplumber_missing", "pdfplumber",
                                    "pip install pdfplumber into the venv that runs binder")], t0)
        issues: List[ValidationIssue] = []
        checked = 0
        for vol in volumes:
            pdf_path = default_pdf_path(quarto_dir, vol)
            if not pdf_path.is_file():
                issues.append(self._missing_pdf(pdf_path, vol, repo_root))
                continue
            checked += 1
            issues.extend(self._pdf_issue(i, pdf_path, vol, repo_root)
                          for i in scan_table_prose_spacing(pdf_path))

        return self._result(
            "pdf-table-spacing", f"Rendered PDF table/prose spacing scan ({', '.join(volumes)})",
            checked, issues, t0)

    def _run_pdf_purpose_overflow(self, root: Path, **flags: bool) -> ValidationRunResult:
        """Check that chapter Purpose sections fit on their opener page in the built PDF."""
        from cli.commands._pdf_checks import default_pdf_path, scan_purpose_overflow

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        issues: List[ValidationIssue] = []
        checked = 0
        for vol in volumes:
            pdf_path = default_pdf_path(quarto_dir, vol)
            if not pdf_path.is_file():
                issues.append(self._missing_pdf(pdf_path, vol, repo_root))
                continue
            checked += 1
            issues.extend(self._pdf_issue(i, pdf_path, vol, repo_root)
                          for i in scan_purpose_overflow(pdf_path, vol, repo_root))

        return self._result(
            "purpose-overflow", f"Chapter Purpose opener page fit in PDF ({', '.join(volumes)})",
            checked, issues, t0)

    # ------------------------------------------------------------------
    # Registry: constants → registry migration gates
    # ------------------------------------------------------------------

    def _run_registry_file_check(self, root: Path, check: str, name: str,
                                 description: str) -> ValidationRunResult:
        """Run one ``_registry_checks.<check>(repo, paths=...)`` over the QMD files under ``root``."""
        try:
            from . import _registry_checks
        except ImportError:  # pragma: no cover - alternate import layouts
            try:
                from commands import _registry_checks
            except ImportError:
                try:
                    from cli.commands import _registry_checks
                except ImportError:
                    from binder.cli.commands import _registry_checks

        t0 = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        if check == "check_registry_sources":
            if explicit_targets is not None:
                qmd_files = [p for p in explicit_targets if p.suffix == ".qmd"]
            elif getattr(self, "_batch_qmd_files", None) is not None:
                qmd_files = list(self._batch_qmd_files)
            elif root.is_file():
                qmd_files = [root] if root.suffix == ".qmd" else []
            else:
                qmd_files = _registry_checks.iter_qmd_files(root)
        else:
            qmd_files = self._qmd_files(root)
        repo = _registry_checks.repo_root_from_here()
        fn = getattr(_registry_checks, check)
        if check == "check_registry_sources":
            raw = fn(repo, paths=qmd_files, text_cache=self._text_cache)
        else:
            raw = fn(repo, paths=qmd_files)
        # The module reports repo-relative paths; show them book-relative like every other scope.
        issues = self._issues_from_records(
            raw,
            file_map=lambda f: self._relative_file(Path(f) if Path(f).is_absolute() else repo / f),
        )
        return self._result(name, f"{description} ({len(qmd_files)} files)",
                            len(qmd_files), issues, t0)

    def _run_registry_sources(self, root: Path) -> ValidationRunResult:
        """registry --scope sources: flag banned legacy constant and registry patterns."""
        return self._run_registry_file_check(
            root, "check_registry_sources", "registry-sources", "QMD registry source scan")

    def _run_registry_repo_check(self, check: str, name: str, description: str,
                                 files_checked: int = 1) -> ValidationRunResult:
        """Run one repo-wide ``_registry_checks.<check>(repo)`` gate."""
        from cli.commands import _registry_checks

        t0 = time.time()
        raw = getattr(_registry_checks, check)(_registry_checks.repo_root_from_here())
        return self._result(name, description, files_checked,
                            self._issues_from_records(raw), t0)

    def _run_registry_tests(self, root: Path) -> ValidationRunResult:
        """registry --scope tests: run MLSysIM registry gates and book usage checks."""
        from cli.commands._registry_checks import registry_test_files, repo_root_from_here

        return self._run_registry_repo_check(
            "run_registry_pytest", "registry-tests", "mlsysim registry pytest gates",
            files_checked=len(registry_test_files(repo_root_from_here())))

    def _run_registry_appendix(self, root: Path) -> ValidationRunResult:
        """registry --scope appendix: verify appendix LEGO cells against the registry."""
        return self._run_registry_repo_check(
            "verify_appendix_lego", "registry-appendix",
            "Appendix LEGO verify against live registry")

    def _run_registry_anchors(self, root: Path) -> ValidationRunResult:
        """registry --scope anchors: validate paper anchor consistency."""
        return self._run_registry_repo_check(
            "verify_paper_anchors", "registry-anchors", "Paper anchor validation")

    # ------------------------------------------------------------------
    # Content tree: require the canonical two-volume frontmatter shape.
    # ------------------------------------------------------------------

    def _run_content_tree(self, root: Path) -> ValidationRunResult:
        """Ensure book volumes have the expected release-time structure and frontmatter.

        Verifies that target volumes carry required structural elements (such as
        ``frontmatter/`` and ``frontmatter/notation.qmd``). Automatically adapts
        between individual volume scope (when run against a volume directory) and
        full project scope (discovering all volume folders under ``books/``). If run
        outside a volume directory or collection, safely returns a no-op result.

        Args:
            root: Scoping path (file, volume directory, or repository root).

        Returns:
            ValidationRunResult containing any discovered structural issues.
        """
        t0 = time.time()
        if not root.is_dir():
            return ValidationRunResult(
                name="content-tree",
                description="Content tree (volume frontmatter required)",
                files_checked=0,
                issues=[],
                elapsed_ms=int((time.time() - t0) * 1000),
            )

        if (root.name.startswith("vol") or root.name == "tinytorch") and root.parent.name in ("books", "contents"):
            contents_dir = root.parent
            target_vols = [root.name]
        elif (root / "books").is_dir():
            contents_dir = root / "books"
            target_vols = sorted([
                d.name for d in contents_dir.iterdir()
                if d.is_dir() and ((d.name.startswith("vol") and d.name[3:].isdigit()) or d.name == "tinytorch")
            ])
        else:
            contents_dir = root
            target_vols = sorted([
                d.name for d in contents_dir.iterdir()
                if d.is_dir() and ((d.name.startswith("vol") and d.name[3:].isdigit()) or d.name == "tinytorch")
            ])

        if not target_vols or not (contents_dir / "vol1").is_dir():
            return ValidationRunResult(
                name="content-tree",
                description="Content tree (volume frontmatter required)",
                files_checked=0,
                issues=[],
                elapsed_ms=int((time.time() - t0) * 1000),
            )

        required_paths = []
        for vol in target_vols:
            required_paths.append((f"{vol}/frontmatter", True))
            required_paths.append((f"{vol}/frontmatter/notation.qmd", False))

        issues: List[ValidationIssue] = []
        for rel, is_dir in required_paths:
            path = contents_dir / rel
            if is_dir:
                if not path.is_dir():
                    issues.append(
                        ValidationIssue(
                            file=str(path),
                            line=0,
                            code="content-tree",
                            message=f"Required directory missing: {rel}",
                            severity="error",
                        )
                    )
            else:
                if not path.is_file():
                    issues.append(
                        ValidationIssue(
                            file=str(path),
                            line=0,
                            code="content-tree",
                            message=f"Required file missing: {rel}",
                            severity="error",
                        )
                    )
        elapsed = int((time.time() - t0) * 1000)
        return ValidationRunResult(
            name="content-tree",
            description="Content tree (volume frontmatter required)",
            files_checked=len(required_paths),
            issues=issues,
            elapsed_ms=elapsed,
        )

    # ------------------------------------------------------------------
    # Source citation validation (native audit.checks.source_citations)
    # ------------------------------------------------------------------

    def _run_sources(self, root: Path, ns: Optional[argparse.Namespace] = None) -> ValidationRunResult:
        """Validate source citation patterns via `audit.checks.source_citations`."""
        if ns is not None and getattr(ns, "files", None):
            file_paths: list[Path] = []
            for raw in ns.files:
                p = Path(raw)
                if not p.is_absolute():
                    p = self.config_manager.root_dir / p
                if p.is_file():
                    file_paths.append(p)
            if file_paths:
                return self._run_audit_check(
                    root,
                    "audit.checks.source_citations",
                    "sources",
                    "Source citation validation",
                    files=file_paths,
                )
        return self._run_audit_check(
            root,
            "audit.checks.source_citations",
            "sources",
            "Source citation validation",
        )

    def _case_study_findings(
        self, severity: str, ns: Optional[argparse.Namespace] = None
    ) -> tuple:
        """Collect case-study provenance findings of one severity as issues.

        When ``ns.files`` is provided (for example from pre-commit with
        ``pass_filenames: true``), only Vol 4 ``.qmd`` files in ``ns.files``
        are scanned; edits limited to Vol 1–3 return immediately with zero
        file reads.

        Returns ``(files_checked, issues)``.
        """
        from cli.checks import case_study_provenance

        repo = self.config_manager.root_dir
        raw_files = getattr(ns, "files", None) if ns is not None else None
        if raw_files:
            books_dir = repo / "books" if (repo / "books").is_dir() else repo
            vol4_root = (books_dir / "vol4").resolve()
            vol4_qmds: List[Path] = []
            for raw in raw_files:
                p = Path(raw)
                if not p.is_absolute():
                    p = repo / p
                p = p.resolve()
                if p.is_file() and p.suffix == ".qmd" and vol4_root in p.parents:
                    vol4_qmds.append(p)
            if not vol4_qmds:
                return 0, []

            vol4_bib = books_dir / "references-vol4.bib"
            bib = vol4_bib if vol4_bib.exists() else books_dir / "references.bib"
            keys = case_study_provenance.bib_keys(bib)
            findings = []
            checked = 0
            if not keys:
                findings.append(case_study_provenance.Finding(
                    case_study_provenance._rel(bib, repo),
                    0,
                    "missing-bibliography",
                    "bibliography missing or empty",
                    "error",
                ))
            else:
                for qmd in vol4_qmds:
                    rel = case_study_provenance._rel(qmd, repo)
                    text = self._read_text(qmd)
                    for line_no, body in case_study_provenance.blocks(text.split("\n")):
                        checked += 1
                        title = case_study_provenance.title_of(body)
                        used = case_study_provenance.cites(body)
                        if not used:
                            findings.append(case_study_provenance.Finding(
                                rel, line_no, "no-citation",
                                f"case study {title!r} names no source. Every case study must cite "
                                "a primary source: an investigation report, a regulatory filing, a "
                                "peer-reviewed paper, or a first-party postmortem.",
                                "error",
                            ))
                        else:
                            for c in sorted(set(used)):
                                if c not in keys:
                                    findings.append(case_study_provenance.Finding(
                                        rel, line_no, "unresolved-key",
                                        f"case study {title!r} cites @{c}, which is not in {bib.name}.",
                                        "error",
                                    ))
                        hit = case_study_provenance.AUTHORITY.search(body)
                        if hit and not used:
                            findings.append(case_study_provenance.Finding(
                                rel, line_no, "unverifiable-body",
                                f"case study {title!r} names {hit.group(0)!r} as its authority but "
                                "cites nothing. Name the document, not the genre of document.",
                                "error",
                            ))
                        if not re.search(r"\*\*Provenance:?\*\*|^Provenance:", body, re.M):
                            findings.append(case_study_provenance.Finding(
                                rel, line_no, "no-provenance",
                                f"{title!r} has no Provenance line.", "warning",
                            ))
        else:
            checked, findings = case_study_provenance.collect(repo=repo)

        issues = [
            ValidationIssue(
                file=f.file,
                line=f.line,
                code=f.code,
                message=f.message,
                severity=f.severity,
            )
            for f in findings
            if f.severity == severity
        ]
        return checked, issues

    def _run_case_study_sources(
        self, root: Path, ns: Optional[argparse.Namespace] = None
    ) -> ValidationRunResult:
        """sources --scope case-studies: every case study cites a source that resolves."""
        start = time.time()
        checked, issues = self._case_study_findings("error", ns=ns)
        return ValidationRunResult(
            name="case-studies",
            description="Case studies cite a source in the volume bibliography",
            files_checked=checked,
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_case_study_provenance_lines(
        self, root: Path, ns: Optional[argparse.Namespace] = None
    ) -> ValidationRunResult:
        """sources --scope case-study-provenance: case studies carry a Provenance line."""
        start = time.time()
        checked, issues = self._case_study_findings("warning", ns=ns)
        return ValidationRunResult(
            name="case-study-provenance",
            description="Case studies carry a Provenance line",
            files_checked=checked,
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_check_references(self, root: Path, ns: Optional[argparse.Namespace] = None) -> ValidationRunResult:
        """Validate .bib references against academic DBs (native implementation)."""
        repo_root = self.config_manager.root_dir
        if getattr(ns, "refs_file", None):
            bib_paths = [Path(f) if Path(f).is_absolute() else repo_root / f for f in ns.refs_file]
        else:
            bib_paths = [repo_root / p for p in reference_check.DEFAULT_BIB_REL_PATHS]
        output_path = Path(ns.refs_output) if getattr(ns, "refs_output", None) else None
        limit = getattr(ns, "refs_limit", None)
        skip_verified = getattr(ns, "refs_skip_verified", False)
        thorough = getattr(ns, "refs_thorough", False)
        cache_path = getattr(ns, "refs_cache", None)
        if cache_path is not None:
            cache_path = Path(cache_path) if Path(cache_path).is_absolute() else repo_root / cache_path
        else:
            cache_path = repo_root / ".references_verified.json"

        only_keys: Optional[List[str]] = None
        only_from_report = getattr(ns, "refs_only_from_report", None)
        only_keys_file = getattr(ns, "refs_only_keys_file", None)
        if only_from_report:
            report_path = Path(only_from_report) if Path(only_from_report).is_absolute() else repo_root / only_from_report
            if report_path.exists():
                only_keys = reference_check.parse_report_keys(report_path)
            else:
                console.print(f"[red]Report not found: {report_path}[/red]")
                return ValidationRunResult(name="references", description="Bibliography vs academic DBs (hallucinator)", files_checked=0, issues=[ValidationIssue(file=str(report_path), line=0, code="references", message=f"Report not found: {report_path}", severity="error")], elapsed_ms=0)
        elif only_keys_file:
            keys_path = Path(only_keys_file) if Path(only_keys_file).is_absolute() else repo_root / only_keys_file
            if keys_path.exists():
                only_keys = [line.strip() for line in keys_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                console.print(f"[red]Keys file not found: {keys_path}[/red]")
                return ValidationRunResult(name="references", description="Bibliography vs academic DBs (hallucinator)", files_checked=0, issues=[ValidationIssue(file=str(keys_path), line=0, code="references", message=f"Keys file not found: {keys_path}", severity="error")], elapsed_ms=0)

        passed, elapsed_ms, issue_dicts, files_checked = reference_check.run(
            bib_paths,
            output_path=output_path,
            limit=limit,
            dedupe=True,
            resilient=True,
            console=console,
            cache_path=cache_path,
            skip_verified=skip_verified,
            thorough=thorough,
            only_keys=only_keys,
        )
        issues = [
            ValidationIssue(
                file=d["file"],
                line=d["line"],
                code=d["code"],
                message=d["message"],
                severity=d.get("severity", "error"),
            )
            for d in issue_dicts
        ]
        return ValidationRunResult(
            name="references",
            description="Bibliography vs academic DBs (hallucinator)",
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _line_for_token(self, content: str, token: str) -> int:
        """Return the 1-based line of a token's first occurrence, or 1 when absent."""
        index = content.find(token)
        if index < 0:
            return 1
        return content[:index].count("\n") + 1

    def _print_human_summary(
        self,
        summary: Dict[str, Any],
        verbose: bool = True,
        plain: bool = False,
        timing: bool = False,
    ) -> None:
        """Print check results as plain diagnostics or a rich summary.

        ``plain`` prints one ``file:line: SEVERITY: [code] message`` line per issue, adding context
        and suggestion lines when ``verbose``. When ``timing`` is True, prints a sorted
        (slowest-first) per-scope timing table even when all scopes pass. Otherwise prints a
        one-line summary on clean pass, or a summary table and up to 30 issues per failing run.
        """
        runs = summary["runs"]
        total = summary["total_issues"]

        if plain:
            for run in runs:
                for issue in run["issues"]:
                    line = issue["line"]
                    file = issue["file"]
                    msg = issue["message"]
                    code = issue.get("code", "")
                    sev = issue["severity"]
                    code_str = f" [{code}]" if code else ""
                    print(f"{file}:{line}: {sev.upper()}:{code_str} {msg}")
                    if verbose:
                        if issue.get("context"):
                            print(f"    source: {issue['context']}")
                        if issue.get("suggestion"):
                            print(f"    fix: {issue['suggestion']}")
            return

        if timing:
            timing_table = Table(show_header=True, header_style="bold cyan", box=None)
            timing_table.add_column("Scope", style="cyan")
            timing_table.add_column("Files", style="dim", justify="right")
            timing_table.add_column("Status", style="white")
            timing_table.add_column("Time (s)", style="yellow", justify="right")
            sorted_runs = sorted(runs, key=lambda r: r["elapsed_ms"], reverse=True)
            for run in sorted_runs:
                status_str = (
                    "[yellow]NO-OP[/yellow]"
                    if run["passed"] and run["files_checked"] == 0
                    else "[green]PASS[/green]" if run["passed"] else "[red]FAIL[/red]"
                )
                timing_table.add_row(
                    _rich_escape(run["name"]),
                    str(run["files_checked"]),
                    status_str,
                    f'{run["elapsed_ms"] / 1000:.3f}',
                )
            total_ms = summary.get("total_elapsed_ms", sum(r["elapsed_ms"] for r in runs))
            total_files = sum(r["files_checked"] for r in runs)
            timing_table.add_row(
                "[bold]Total[/bold]",
                f"[bold]{total_files}[/bold]",
                "[green]PASS[/green]" if total == 0 else "[red]FAIL[/red]",
                f"[bold]{total_ms / 1000:.3f}[/bold]",
            )
            console.print(Panel(timing_table, title="Binder Check Timing (slowest first)", border_style="cyan"))
            if total == 0:
                return

        # On success with no empty scans, print one line so a caller can tell
        # "passed" from "ran nothing" (pre-commit hides it for passing hooks).
        # If any check scanned 0 files, show the table so NO-OPs are never hidden.
        has_noop = any(run["passed"] and run["files_checked"] == 0 for run in runs)
        if total == 0 and not has_noop:
            if verbose:
                files = sum(run["files_checked"] for run in runs)
                seconds = sum(run["elapsed_ms"] for run in runs) / 1000
                names = ", ".join(run["name"] for run in runs)
                console.print(f"[green]✓ {len(runs)} check(s) passed, {files} file-scan(s), "
                              f"0 issues ({seconds:.1f}s): {_rich_escape(names)}[/green]")
            return

        # Show the summary table when there are issues
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Check", style="cyan")
        table.add_column("Files", style="dim")
        table.add_column("Issues", style="yellow")
        table.add_column("Elapsed", style="dim")
        table.add_column("Status", style="white")
        for run in runs:
            table.add_row(
                run["name"],
                str(run["files_checked"]),
                str(run["issue_count"]),
                f'{run["elapsed_ms"]}ms',
                # A check that scanned nothing is not a passing check. The
                # cross-volume-epub-refs scope reported PASS for weeks while
                # examining 0 files because its directory never resolved, and
                # two cross-volume refs reached the EPUB build behind it.
                # Surface that state distinctly instead of dressing it as PASS.
                (
                    "[yellow]NO-OP[/yellow]"
                    if run["passed"] and run["files_checked"] == 0
                    else "[green]PASS[/green]" if run["passed"] else "[red]FAIL[/red]"
                ),
            )
        console.print(Panel(table, title="Binder Check Summary", border_style="cyan"))

        # Count errors vs warnings across all runs
        total_errors = 0
        total_warnings = 0
        for run in runs:
            for issue in run["issues"]:
                if issue["severity"] == "error":
                    total_errors += 1
                else:
                    total_warnings += 1

        for run in runs:
            if run["issue_count"] == 0:
                continue
            run_errors = sum(1 for i in run["issues"] if i["severity"] == "error")
            run_warnings = run["issue_count"] - run_errors
            parts = []
            if run_errors:
                parts.append(f"{run_errors} error(s)")
            if run_warnings:
                parts.append(f"{run_warnings} warning(s)")
            label = ", ".join(parts)
            color = "bold red" if run_errors else "bold yellow"
            console.print(f"[{color}]{run['name']}[/{color}] ({label})")
            for issue in run["issues"][:30]:
                line = issue["line"]
                file = issue["file"]
                msg = issue["message"]
                code = issue.get("code", "")
                sev = issue["severity"]
                sev_label = "ERROR" if sev == "error" else "WARN"
                sev_style = "red" if sev == "error" else "yellow"
                safe_file = _rich_escape(str(file))
                safe_msg = _rich_escape(str(msg))
                code_label = f" {_rich_escape(f'[{code}]')}" if code else ""
                console.print(f"  [{sev_style}]{sev_label}[/{sev_style}] {safe_file}:{line}{code_label} {safe_msg}")
                if issue.get("context"):
                    console.print(f"     [dim]source: {_rich_escape(str(issue['context']))}[/dim]")
                if issue.get("suggestion"):
                    console.print(f"     [dim cyan]fix: {_rich_escape(str(issue['suggestion']))}[/dim cyan]")
            if run["issue_count"] > 30:
                console.print(f"  [dim]... {run['issue_count'] - 30} more "
                              f"(--plain or --json lists them all)[/dim]")
            console.print()

        parts = []
        if total_errors:
            parts.append(f"{total_errors} error(s)")
        if total_warnings:
            parts.append(f"{total_warnings} warning(s)")
        if parts:
            label = " and ".join(parts)
            console.print(f"[red]Validation failed with {label}.[/red]")

    def _emit(self, as_json: bool, payload: Dict[str, Any], failed: bool) -> None:
        """Print a status payload as JSON, or print its message in red or green."""
        if as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        if failed:
            console.print(f"[red]{payload.get('message', 'Operation failed')}[/red]")
        else:
            console.print(f"[green]{payload.get('message', 'Operation succeeded')}[/green]")

    def _run_grid_tables(self, root: Path) -> ValidationRunResult:
        """Check for grid tables (prefer pipe tables)."""
        try:
            from cli.checks.grid_tables import check_grid_tables
        except ImportError:
            from binder.cli.checks.grid_tables import check_grid_tables

        t0 = time.time()
        qmd_files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        for qmd in qmd_files:
            rel = self._relative_file(qmd)
            try:
                grid_hits = check_grid_tables(self._read_text(qmd))
            except Exception as exc:  # report a crash instead of passing the file
                issues.append(self._checker_error(rel, 0, "grid-tables", exc))
                continue
            for line_num, desc in grid_hits:
                issues.append(ValidationIssue(
                    file=rel, line=line_num, code="grid-table",
                    message=desc, severity="error", context="",
                    suggestion="Rewrite it as a pipe table (| a | b | rows with a |---| separator).",
                ))
        return ValidationRunResult(
            name="grid-tables",
            description="Grid tables (prefer pipe tables)",
            files_checked=len(qmd_files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_mitpress_heading_case(self, root: Path) -> ValidationRunResult:
        """Enforce H1/H2 headline case + H3+ sentence case (MIT Press §10.3.1).

        Native implementation: imports ``find_violations`` from
        ``cli.core.heading_case`` directly. Emits one ValidationIssue per
        violation with the offending current form and the expected
        sentence-case form.
        """
        try:
            from ..core.heading_case import find_violations
        except ImportError:  # pragma: no cover - alternate import layouts
            try:
                from core.heading_case import find_violations
            except ImportError:
                try:
                    from cli.core.heading_case import find_violations
                except ImportError:
                    from binder.cli.core.heading_case import find_violations
        t0 = time.time()
        qmd_files = [str(f) for f in self._qmd_files(root)]
        violations = find_violations(qmd_files)
        issues: List[ValidationIssue] = []
        for v in violations:
            rel = v.path.replace(str(root) + "/", "")
            issues.append(ValidationIssue(
                file=rel, line=v.line, code="heading-case",
                message=f"expected: {v.expected.strip()}",
                severity="error", context=v.current.strip(),
            ))
        return ValidationRunResult(
            name="heading-case",
            description="H1/H2 headline + H3+ sentence case (§10.3.1)",
            files_checked=len(qmd_files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    @dataclass(frozen=True)
    class _BibScope:
        """A bibliography scope: QMD path prefixes and the ``.bib`` files serving them."""
        name: str
        qmd_prefixes: Tuple[str, ...]
        bib_paths: Tuple[Path, ...]

    _BIB_FENCE_RE = re.compile(r"^\s*(```|~~~)")
    _BIB_TERMS_CACHE: Optional[Tuple[frozenset[str], frozenset[str]]] = None

    def _book_bib_scope_for_qmd(self, qmd_path: Path) -> Optional[_BibScope]:
        """Return the bibliography scope covering a QMD file in the book, or None."""
        return _import_check_module("bib_checks").book_bib_scope_for_qmd(self, qmd_path)

    def _book_bib_files_for_root(self, root: Path) -> List[Path]:
        """Return the existing ``.bib`` files serving the QMD files under *root*."""
        return _import_check_module("bib_checks").book_bib_files_for_root(self, root)

    def _citation_occurrences_for_qmd(self, path: Path):
        """Return citation-key occurrences in a QMD file that has a bibliography scope."""
        return _import_check_module("bib_checks").citation_occurrences_for_qmd(self, path)

    def _run_bib_integrity(self, root: Path) -> ValidationRunResult:
        """Validate citation keys against the shared book bibliography."""
        return _import_check_module("bib_checks").run_bib_integrity(self, root)

    def _run_bib_orphans(self, root: Path) -> ValidationRunResult:
        """Report shared BibTeX entries that no book QMD cites."""
        return _import_check_module("bib_checks").run_bib_orphans(self, root)

    def _run_bib_hygiene(self, root: Path) -> ValidationRunResult:
        """Validate .bib files against §5 Bibliography Hygiene schema."""
        return _import_check_module("bib_checks").run_bib_hygiene(self, root)

    def _run_bib_style(self, root: Path) -> ValidationRunResult:
        """Fail on new warning/info BibTeX metadata debt."""
        return _import_check_module("bib_checks").run_bib_style(self, root)

    @classmethod
    def _load_bib_terms(
        cls,
        repo_root: Optional[Path] = None,
        *,
        allow_repo_fallback: bool = True,
    ) -> Tuple[frozenset[str], frozenset[str]]:
        """Load corporate author tokens and standards key prefixes from ``bib_terms.yaml``."""
        return _import_check_module("bib_checks").load_bib_terms(
            repo_root, allow_repo_fallback=allow_repo_fallback
        )

    def _bib_terms(self) -> Tuple[frozenset[str], frozenset[str]]:
        """Return ``(corporate_author_tokens, standards_key_prefixes)`` for this project."""
        return _import_check_module("bib_checks").bib_terms(self)

    def _run_bib_key_content(self, root: Path, errors_only: bool = False) -> ValidationRunResult:
        """Verify bib key surname/year tokens match author and year fields."""
        return _import_check_module("bib_checks").run_bib_key_content(
            self, root, errors_only=errors_only
        )

    def _run_bib_key_year(self, root: Path) -> ValidationRunResult:
        """Errors-only subset of key-content: key year vs entry year (>1yr gap)."""
        return _import_check_module("bib_checks").run_bib_key_year(self, root)

    def _run_bib_duplicate_keys(self, root: Path) -> ValidationRunResult:
        """Every citekey must be unique across the bibliography."""
        return _import_check_module("bib_checks").run_bib_duplicate_keys(self, root)

    def _run_bib_links(self, root: Path) -> ValidationRunResult:
        """DOI/URL liveness for the shared bibliography."""
        return _import_check_module("bib_checks").run_bib_links(self, root)

    def _run_bib_verify(self, root: Path) -> ValidationRunResult:
        """Verify BibTeX entries against the cryptographic ledger and primary databases."""
        return _import_check_module("bib_checks").run_bib_verify(self, root)


    # ──────────────────────────────────────────────────────────────────────
    # Native audit-check adapters (binder/tools/audit/checks/*).
    #
    # Each of these imports the matching check module from the audit
    # package and invokes its `check(path, text, scope, counter)` entry
    # point directly, per file. No subprocess. The audit package's
    # sophisticated protected-context detection (code fences, math,
    # attribute strings, index tags, citations, proper-noun phrases,
    # D·A·M/C³ axes, etc.) lives in `audit.protected_contexts` and is
    # reused verbatim — these wrappers add only the per-file iteration
    # and Issue → ValidationIssue conversion.
    #
    # Scanner categories exposed as binder scopes (see GROUPS dict):
    #   prose.compound-prefix           → audit.checks.compound_prefix
    #   prose.concept-caps              → audit.checks.concept_term_capitalization
    #   prose.abbreviation-first-use    → audit.checks.abbreviation_first_use
    #   prose.latin-abbrevs             → audit.checks.latin_running_text
    #   figures.alt-text-style          → audit.checks.alt_text_style
    #
    # These complement the existing native runners that reimplement a
    # subset of the same rules in-tree (e.g. _run_mitpress_heading_case,
    # _run_mitpress_acknowledgements). Over time those should migrate to
    # use the audit package as the single source of truth.
    # ──────────────────────────────────────────────────────────────────────

    def _run_audit_check(
        self,
        root: Path,
        module_path: str,
        name: str,
        description: str,
        files: Optional[List[Path]] = None,
    ) -> ValidationRunResult:
        """Import an ``audit.checks.*`` module and run its ``check()`` per QMD file.

        Scans ``files`` when given (pre-commit passes the changed files), else the
        chapter QMDs under ``root``. The audit package lives at
        ``binder/tools/audit/`` and imports itself as top-level ``audit``, so
        ``binder/tools`` must be on sys.path.
        """
        mod = _import_audit_module(module_path)

        t0 = time.time()
        if files is None:
            qmd_files = self._qmd_files(root)
        else:
            qmd_files = [f for f in files if f.suffix == ".qmd" and f.exists()]
        issues: List[ValidationIssue] = []
        counter = 0
        for qmd in qmd_files:
            rel = self._relative_file(qmd)
            try:
                text = self._read_text_cached(qmd)
            except (OSError, UnicodeDecodeError) as exc:
                issues.append(self._checker_error(rel, 0, name, exc))
                continue
            audit_issues, counter = mod.check(qmd, text, "both", counter)
            for issue in audit_issues:
                # needs_review → warning (a human decides); auto-fixable and
                # protected issues → error (scripted fix).
                issues.append(ValidationIssue(
                    file=rel,
                    line=issue.line,
                    code=issue.category,
                    message=issue.reason or issue.rule_text or issue.category,
                    severity="warning" if getattr(issue, "needs_review", False) else "error",
                    context=(issue.before or "")[:160],
                    suggestion=getattr(issue, "suggested_after", "") or "",
                ))
        return self._result(name, description, len(qmd_files), issues, t0)

    def _run_mitpress_compound_prefix(self, root: Path) -> ValidationRunResult:
        """Close up pre-/non- compound prefixes per §10.8 (strict 6-term list).

        Flags: pre-training, pre-trained, pre-deployment, pre-learning,
        pre-processing, non-zero. Does NOT flag multi-/semi-/anti-
        compounds (domain-specific hyphens kept per §10.8).
        """
        return self._run_audit_check(
            root, "audit.checks.compound_prefix",
            "compound-prefix", "pre-/non- close-up (§10.8)",
        )

    def _run_mitpress_concept_term_capitalization(self, root: Path) -> ValidationRunResult:
        """Lowercase concept terms in body prose per §10.3.

        Flags Title Case appearances of iron law, memory wall, compute
        wall, data wall, bitter lesson, scaling laws, verification gap,
        degradation equation, etc. Respects the exception contexts
        (bold first-definition, §10.3 exception 2; §10.9 H1/H2 headline
        case; principle callout titles; `\\index{}` keys).
        """
        return self._run_audit_check(
            root, "audit.checks.concept_term_capitalization",
            "concept-caps", "concept-term lowercase in prose (§10.3)",
        )

    def _run_mitpress_abbreviation_first_use(self, root: Path) -> ValidationRunResult:
        """Expand abbreviations on first use per §10.5.

        Enforces the authoritative abbreviation registry in
        `books/config/binder/rules/abbreviations.yaml`. Terms under
        `canonical_expansions` reset by chapter; terms listed only under
        `exempt_baselines` may remain bare. Formal model names and recurring
        lighthouse labels are governed by the lighthouse roster rules, not
        this abbreviation check. Routes through the audit scanner so the
        persistent exact-line accept-list can grandfather reviewed layout
        exceptions without hiding new violations.
        """
        scan_mod = _import_audit_module("audit.scan")

        contents_root = self.config_manager.book_dir
        resolved_root = root.resolve()
        repo_books = getattr(scan_mod, "CONTENTS_ROOT", contents_root).resolve()
        if resolved_root == (repo_books / "vol1").resolve():
            scope = "vol1"
        elif resolved_root == (repo_books / "vol2").resolve():
            scope = "vol2"
        elif resolved_root == repo_books:
            scope = "both"
        else:
            scope = str(resolved_root)

        t0 = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            target_qmds = [p for p in explicit_targets if p.suffix == ".qmd" and p.exists()]
            if not target_qmds:
                return ValidationRunResult(
                    name="abbreviation-first-use",
                    description="expand abbreviations on first use (§10.5)",
                    files_checked=0,
                    issues=[],
                    elapsed_ms=0,
                )
            ledger = scan_mod.scan(
                scope="both",
                categories=["abbreviation-first-use"],
                verbose=False,
                use_accept_list=True,
                files=target_qmds,
                text_cache=self._text_cache,
            )
            files_checked = len(target_qmds)
        else:
            ledger = scan_mod.scan(
                scope=scope,
                categories=["abbreviation-first-use"],
                verbose=False,
                use_accept_list=True,
                text_cache=self._text_cache,
            )
            files_checked = sum(
                1 for path in scan_mod.resolve_scope(scope) if path.suffix == ".qmd"
            )

        issues: List[ValidationIssue] = []
        for issue in ledger.issues:
            if issue.status != "open":
                continue
            try:
                rel = str(Path(issue.file).resolve().relative_to(resolved_root))
            except ValueError:
                rel = str(issue.file)
            message = issue.reason or issue.rule_text or issue.category
            severity = "warning" if getattr(issue, "needs_review", False) else "error"
            issues.append(ValidationIssue(
                file=rel,
                line=issue.line,
                code=issue.category,
                message=message,
                severity=severity,
                context=(issue.before or "")[:160],
                suggestion=getattr(issue, "suggested_after", "") or "",
            ))

        return ValidationRunResult(
            name="abbreviation-first-use",
            description="expand abbreviations on first use (§10.5)",
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_notation_consistency(self, root: Path) -> ValidationRunResult:
        """Notation conventions vs the Notations chapter (BW, R_peak, L_lat, D_vol).

        Routes through audit.scan.scan() so the persistent notation
        accept-list at books/config/binder/baselines/accepted_fps_notation.json is
        applied (covers Little's Law L=concurrency, LogP model L=network
        latency, subscripted L_{net}/L_{queue}, P=probability function,
        etc.). The detection rules live in audit.checks.notation_consistency;
        this method is the binder front door — pure Python imports, no
        subprocess. Replaces the standalone binder/tools/audit/run_notation_consistency.py.
        """
        scan_mod = _import_audit_module("audit.scan")

        t0 = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            target_qmds = [p for p in explicit_targets if p.suffix == ".qmd" and p.exists()]
            if not target_qmds:
                return ValidationRunResult(
                    name="notation-consistency",
                    description="Notation conventions: BW, R_peak, L_lat, D_vol (Notations chapter)",
                    files_checked=0,
                    issues=[],
                    elapsed_ms=0,
                )
            ledger = scan_mod.scan(
                scope="both",
                categories=["notation-consistency"],
                verbose=False,
                use_accept_list=True,
                files=target_qmds,
                text_cache=self._text_cache,
            )
            explicit_count: Optional[int] = len(target_qmds)
        else:
            # scope="both" is mandatory: the notation accept-list spans both
            # volumes, and a single-volume binder scan would mark cross-volume
            # entries as stale on every run.
            ledger = scan_mod.scan(
                scope="both",
                categories=["notation-consistency"],
                verbose=False,
                use_accept_list=True,
                text_cache=self._text_cache,
            )
            explicit_count = None

        issues: List[ValidationIssue] = []
        seen_files: set[str] = set()
        for issue in ledger.issues:
            seen_files.add(str(issue.file))
            # Only OPEN issues fail the gate; ACCEPTED and DEFERRED do not.
            if issue.status != "open":
                continue
            try:
                rel = str(Path(issue.file).resolve().relative_to(root))
            except ValueError:
                rel = str(issue.file)
            message = issue.reason or issue.rule_text or issue.category
            issues.append(ValidationIssue(
                file=rel,
                line=issue.line,
                code=issue.category,
                message=message,
                severity="error",
                context=(issue.before or "")[:160],
            ))

        return ValidationRunResult(
            name="notation-consistency",
            description="Notation conventions: BW, R_peak, L_lat, D_vol (Notations chapter)",
            files_checked=explicit_count if explicit_count is not None else len(seen_files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_notation_registry(self, root: Path) -> ValidationRunResult:
        """Check the series notation files against each other (added 2026-10-01).

        Parses every symbol row of the series core (head + tail) and the four
        volume extensions. Errors: a volume extension defines a core symbol with
        a different meaning (unless its row says it is "the core's" quantity), or
        one file defines a symbol two different ways. Tables in a section whose
        heading says "(local)" declare chapter-scoped meanings and are skipped.
        Letters outside the core may mean different things in different volumes
        (rule D2 in notations.md), so cross-volume reuse is not an error.
        """
        t0 = time.time()
        books = next((p for p in [root, *root.parents] if p.name == "books" and (p / "vol1").is_dir()),
                     root / "books")
        files = {
            "vol1": [books / "vol1" / "frontmatter" / "notation.qmd"],
            "vol2": [books / "vol2" / "frontmatter" / "notation.qmd"],
            "vol3": [books / "vol3" / "frontmatter" / "notation.qmd"],
            "vol4": [books / "vol4" / "frontmatter" / "notation.qmd"],
        }
        core_owner = "vol1"

        def norm(s: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"[*$]", "", s.lower())).strip()

        defs: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for owner, paths in files.items():
            for path in paths:
                section, header = "", None
                for lineno, ln in enumerate(self._read_text_cached(path).splitlines(), 1):
                    if ln.startswith("#"):
                        section, header = ln, None
                        continue
                    if not ln.startswith("|"):
                        if ln.strip():
                            header = None
                        continue
                    cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                    if re.match(r"^:?-+", cells[0]):
                        continue
                    if header is None:
                        header = [norm(c) for c in cells]
                        continue
                    if "definition" not in header or "(local)" in section.lower():
                        continue
                    rec = dict(zip(header, cells))
                    meaning = norm(rec.get("definition", ""))
                    if not meaning or meaning.startswith(("expiry ", "t_")):
                        continue
                    for sym in re.findall(r"\$([^$]+)\$", rec.get("symbol", cells[0])):
                        defs[re.sub(r"\s+", "", sym)][owner].append((meaning, str(path.relative_to(books.parent)), lineno, ln))

        issues: List[ValidationIssue] = []
        for sym, owners in sorted(defs.items()):
            for owner, entries in owners.items():
                if len(entries) > 1:
                    meanings = {m for m, *_ in entries}
                    if len(meanings) > 1:
                        _, f, line, _ = entries[-1]
                        issues.append(ValidationIssue(
                            file=f, line=line, code="notation-registry-duplicate",
                            message=f"${sym}$ is defined {len(meanings)} different ways in {owner}: " + " | ".join(sorted(meanings)),
                            severity="error"))
                    else:
                        lines_str = ", ".join(str(e[2]) for e in entries)
                        _, f, line, _ = entries[-1]
                        issues.append(ValidationIssue(
                            file=f, line=line, code="notation-registry-repeated-row",
                            message=f"${sym}$ table row is duplicated {len(entries)} times in {owner} (lines {lines_str})",
                            severity="error",
                            suggestion="Remove duplicate rows to keep the notation chapter clean and prevent table bloat."))
            if core_owner in owners:
                core_meanings = {m for m, *_ in owners[core_owner]}
                for owner, entries in owners.items():
                    if owner == core_owner:
                        continue
                    for meaning, f, line, row in entries:
                        if meaning not in core_meanings and "core" not in row.lower():
                            issues.append(ValidationIssue(
                                file=f, line=line, code="notation-registry-core-redefined",
                                message=f"${sym}$ is a core symbol ({' | '.join(sorted(core_meanings))}); {owner} redefines it as '{meaning}'",
                                severity="error",
                                suggestion="Use the core meaning, choose a non-core symbol, or state in the row that it is the core's quantity."))

        iron_law_symbols = [
            (r"\Bandwidth", r"\text{BW}"),
            (r"\DataVolume", r"D_{\text{vol}}"),
            (r"\EfficiencyHw", r"\eta_{\text{hw}}"),
            (r"\Latency", r"L_{\text{lat}}"),
            (r"\Operations", "O"),
            (r"\PeakRate", r"R_{\text{peak}}"),
        ]
        for macro, latex in iron_law_symbols:
            norm_macro = re.sub(r"\s+", "", macro)
            norm_latex = re.sub(r"\s+", "", latex)
            for vol in ["vol1", "vol2", "vol3", "vol4"]:
                has_sym = (norm_macro in defs and vol in defs[norm_macro]) or (norm_latex in defs and vol in defs[norm_latex])
                if not has_sym:
                    issues.append(ValidationIssue(
                        file=f"books/{vol}/frontmatter/notation.qmd", line=1,
                        code="notation-registry-core-missing",
                        message=f"Iron Law core symbol ${macro}$ is missing from {vol}'s notation table",
                        severity="error",
                        suggestion=f"Include ${macro}$ in {vol}'s Iron Law table so all volumes share the core foundation."))
        return ValidationRunResult(
            name="notation-registry",
            description="Series notation files are mutually consistent",
            files_checked=sum(len(p) for p in files.values()),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_notation_coverage(self, root: Path) -> ValidationRunResult:  # noqa: C901
        """Enforce bidirectional notation coverage between chapters and notation.qmd.

        For each volume:
        1. (Under-coverage) Every notation macro from mlsysim.Notation used in the
           volume's chapters must appear in that volume's frontmatter/notation.qmd tables.
        2. (Over-coverage / Dead notation) Every notation macro listed in that volume's
           frontmatter/notation.qmd tables must actually be used in that volume.
        """
        t0 = time.time()
        books = next((p for p in [root, *root.parents] if p.name == "books" and (p / "vol1").is_dir()),
                     root / "books")

        vol_dirs: Dict[str, Path] = {}
        for v in ["vol1", "vol2", "vol3", "vol4"]:
            v_dir = books / v
            if v_dir.is_dir() and (root == books or root == books.parent or root == v_dir or v_dir in root.parents or root in v_dir.parents or str(root).startswith(str(v_dir))):
                vol_dirs[v] = v_dir

        project_root = books.parent
        if str(project_root / "mlsysim") not in sys.path:
            sys.path.insert(0, str(project_root / "mlsysim"))
        # Fail loudly: an empty registry would report every table row as unused
        # (this happened silently whenever numpy was missing; fixed 2026-10-08).
        try:
            from mlsysim.notation import Notation
        except Exception as exc:
            raise RuntimeError(
                "notation coverage cannot import mlsysim (" + type(exc).__name__ + ": " + str(exc)
                + "). Run binder with the project virtual environment on PATH."
            ) from exc
        all_macros = {s.macro for s in Notation.list()}
        # Retired names compile to their canonical macro (registry `aliases:`).
        macro_aliases = Notation.aliases()
        all_macros |= set(macro_aliases)

        issues: List[ValidationIssue] = []
        files_checked = 0

        for vol, v_dir in sorted(vol_dirs.items()):
            not_file = v_dir / "frontmatter" / "notation.qmd"
            if not not_file.exists():
                continue
            files_checked += 1

            not_text = self._read_text_cached(not_file)
            table_macros: Dict[str, int] = {}
            sym_col = 0     # the column a table's header names "Symbol" (first by default)
            for lineno, line in enumerate(not_text.splitlines(), 1):
                if not line.startswith("|"):
                    sym_col = 0
                    continue
                parts = [c.strip() for c in line.strip("|").split("|")]
                heads = [re.sub(r"[*\s]", "", c).lower() for c in parts]
                if "symbol" in heads and not any("$" in c for c in parts):
                    sym_col = heads.index("symbol")
                    continue
                if not line.startswith("|---") and not line.startswith("|:-") and not line.startswith("| Symbol"):
                    if len(parts) > sym_col:
                        for m in re.finditer(r"\\([A-Za-z]+)", parts[sym_col]):
                            macro_name = "\\" + m.group(1)
                            canon = macro_aliases.get(macro_name, macro_name)
                            if canon in all_macros or not all_macros:
                                table_macros[canon] = lineno

            vol_usage: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
            chapter_usage: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
            for qmd in sorted(v_dir.rglob("*.qmd")):
                if not is_chapter_qmd(qmd) and "frontmatter/notation" not in str(qmd):
                    continue
                files_checked += 1
                qmd_text = self._read_text_cached(qmd)
                qmd_rel = str(qmd.relative_to(project_root))
                if "frontmatter/notation" in str(qmd):
                    # For notation.qmd, remove symbol column so definitions do not self-match as usage
                    clean_lines = []
                    for ln in qmd_text.splitlines():
                        if ln.startswith("|") and not ln.startswith("|---") and not ln.startswith("| Symbol"):
                            parts = ln.strip("|").split("|")
                            clean_lines.append("|".join(parts[1:]) if len(parts) > 1 else ln)
                        else:
                            clean_lines.append(ln)
                    qmd_text = "\n".join(clean_lines)

                in_notation = "frontmatter/notation" in str(qmd)
                # A chapter's own symbols (front matter `notation-local: [...]`)
                # are declared there, not in the notation table; the declaration
                # line itself is not a use (2026-10-08).
                local_decl = set()
                local_line = 1
                fm_end = 0
                if qmd_text.startswith("---"):
                    head = qmd_text.split("\n---", 1)[0]
                    fm_end = head.count("\n") + 2
                    lm = re.search(r"^notation-local:\s*\[(.*?)\]\s*$", head, re.M)
                    if lm:
                        local_line = head.count("\n", 0, lm.start()) + 1
                        local_decl = {macro_aliases.get("\\" + n, "\\" + n)
                                      for n in re.findall(r"\\?([A-Z][A-Za-z]*)", lm.group(1))}
                local_used = set()
                for lineno, line in enumerate(qmd_text.splitlines(), 1):
                    if lineno <= fm_end:
                        continue
                    for m in re.finditer(r"\\([A-Za-z]+)(?![A-Za-z])", line):
                        macro_name = "\\" + m.group(1)
                        canon = macro_aliases.get(macro_name, macro_name)
                        if canon in local_decl:
                            local_used.add(canon)
                            continue
                        if canon in all_macros:
                            vol_usage[canon].append((qmd_rel, lineno))
                            # A row is alive only if a chapter uses it; the notation
                            # chapter's own notes cannot keep a row alive (2026-10-08).
                            if not in_notation:
                                chapter_usage[canon].append((qmd_rel, lineno))

                for m in sorted(local_decl - all_macros):
                    issues.append(ValidationIssue(
                        file=qmd_rel, line=local_line, code="notation-local-unknown",
                        message=f"Macro {m} in notation-local is not registered in mlsysim.Notation",
                        severity="error",
                        suggestion=f"Register {m} in mlsysim/mlsysim/notation/data/*.yaml or remove it from notation-local",
                    ))
                for m in sorted(local_decl & set(table_macros.keys())):
                    issues.append(ValidationIssue(
                        file=qmd_rel, line=local_line, code="notation-local-redundant",
                        message=f"Macro {m} in notation-local is already in {vol}'s notation table (line {table_macros[m]})",
                        severity="error",
                        suggestion=f"Remove {m} from {qmd_rel} notation-local so the volume's notation table governs it",
                    ))
                for m in sorted((local_decl & all_macros) - local_used):
                    issues.append(ValidationIssue(
                        file=qmd_rel, line=local_line, code="notation-local-unused",
                        message=f"Macro {m} is declared in {qmd_rel} notation-local (line {local_line}) but is never used in the chapter",
                        severity="error",
                        suggestion=f"Remove unused macro {m} from {qmd_rel} notation-local",
                    ))

            # 1. Under-coverage: Used in volume, but missing from notation table
            missing = set(vol_usage.keys()) - set(table_macros.keys())
            for m in sorted(missing):
                first_file, first_line = vol_usage[m][0]
                total_uses = len(vol_usage[m])
                issues.append(ValidationIssue(
                    file=str(not_file.relative_to(project_root)),
                    line=1,
                    code="notation-coverage-missing",
                    message=f"Macro {m} is used {total_uses} times in {vol} (first at {first_file}:{first_line}) but is missing from its notation table",
                    severity="error",
                    suggestion=f"Add a row for {m} to books/{vol}/frontmatter/notation.qmd",
                ))

            # 2. Over-coverage: Defined in notation table, but unused in volume
            # 2026-10-08: a row is alive only if a chapter (not the notation chapter's own
            # notes) uses it. Switched on per volume once its strict-notation
            # conversion is done; until then chapters still write raw letters for
            # rows like \Time, so the stricter test would only report noise.
            usage_for_dead_rows = chapter_usage if vol in STRICT_CONVERTED_VOLUMES else vol_usage
            unused = set(table_macros.keys()) - set(usage_for_dead_rows.keys()) - CORE_REQUIRED_ROWS
            for m in sorted(unused):
                line = table_macros[m]
                issues.append(ValidationIssue(
                    file=str(not_file.relative_to(project_root)),
                    line=line,
                    code="notation-coverage-unused",
                    message=f"Macro {m} is defined in {vol}'s notation table (line {line}) but is never used in {vol}",
                    severity="error",
                    suggestion=f"Remove unused macro {m} from books/{vol}/frontmatter/notation.qmd to prevent table bloat",
                ))

        return ValidationRunResult(
            name="notation-coverage",
            description="Bidirectional coverage between chapters and notation tables",
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )


    def _run_heading_blank_before(self, root: Path) -> ValidationRunResult:
        """Flag ATX headings that directly follow a non-blank line (added 2026-10-01).

        Pandoc requires a blank line before a heading. Without one the heading
        is folded into the preceding paragraph and its {#sec-...} id prints as
        literal text, so every @sec- reference to it renders "?@sec-...".
        342 vol3/vol4 headings lost their blank line in late-September edits
        and the Volume III PDF printed 664 unresolved section references.
        """
        t0 = time.time()
        issues: List[ValidationIssue] = []
        files = self._qmd_files(root)
        for f in files:
            lines = self._read_text_cached(f).split("\n")
            fence = False
            for i, ln in enumerate(lines):
                if ln.startswith("```"):
                    fence = not fence
                    continue
                if fence or i == 0:
                    continue
                prev = lines[i - 1]
                is_heading = re.match(r"#{1,6} \S", ln) and not prev.startswith(("---", ":::", "<!--"))
                # A fenced div opener after a prose line is folded the same way, losing its
                # {#fig-}/{#tbl-} id (vol4 fig-14-authority-handshake-fsm, 2026-10-01).
                is_div = re.match(r":{3,} ?\{", ln) and not re.match(r":{3,}", prev) and not prev.startswith(("---", "```"))
                if (is_heading or is_div) and prev.strip():
                    issues.append(ValidationIssue(
                        file=self._relative_file(f), line=i + 1, code="heading-blank-before",
                        message="heading has no blank line before it; Pandoc will fold it into the paragraph",
                        severity="error", context=ln[:120]))
        return ValidationRunResult(
            name="heading-blank-before",
            description="Headings are preceded by a blank line",
            files_checked=len(files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_unnumbered_sec_targets(self, root: Path) -> ValidationRunResult:
        """Flag @sec- references whose target sits on an .unnumbered page (added 2026-10-01).

        Quarto cannot number a section of an unnumbered page, so the PDF prints
        "?@sec-...". Found as four vol4 refs into the reader guide.
        """
        t0 = time.time()
        files = self._qmd_files(root)
        texts = {f: self._read_text_cached(f) for f in files}
        unnumbered = set()
        for f, txt in texts.items():
            first = next((l for l in txt.split("\n") if l.startswith("# ")), "")
            page_unnumbered = ".unnumbered" in first
            for m in re.finditer(r"^#{1,6} .*\{#(sec-[A-Za-z0-9_-]+)([^}]*)\}", txt, re.M):
                if page_unnumbered or ".unnumbered" in m.group(2):
                    unnumbered.add(m.group(1))
        issues: List[ValidationIssue] = []
        for f, txt in texts.items():
            for m in re.finditer(r"@(?:S|s)(ec-[A-Za-z0-9_-]+)", txt):
                label = "s" + m.group(1)
                label = label.rstrip(".-_")
                if label in unnumbered:
                    issues.append(ValidationIssue(
                        file=self._relative_file(f), line=txt.count("\n", 0, m.start()) + 1,
                        code="unnumbered-sec-target", severity="error",
                        message=f"@{label} points into an unnumbered page; the PDF prints ?@{label}",
                        suggestion="Name the page in words (for example 'the reader guide') instead of a numbered reference."))
        return ValidationRunResult(
            name="unnumbered-sec-target",
            description="No @sec- references into unnumbered pages",
            files_checked=len(files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_prose_tex_leaks(self, root: Path) -> ValidationRunResult:
        """Flag TeX habits that Pandoc Markdown prints literally."""
        return _import_check_module("markup_checks").run_prose_tex_leaks(self, root)

    def _run_callout_ref_noun(self, root: Path) -> ValidationRunResult:
        """A \\ref{} to a custom numbered callout must follow its noun."""
        return _import_check_module("refs_checks").run_callout_ref_noun(self, root)

    def _run_margin_pointers(self, root: Path) -> ValidationRunResult:
        """Margin navigation pointers follow the house form."""
        return _import_check_module("refs_checks").run_margin_pointers(self, root)

    def _load_notation_registry(self, repo: Path, ns_mod: Any):
        """Load ``notation_strict.Registry`` once per run when ``CorpusCache`` is active."""
        corpus_cache = getattr(self, "_corpus_cache", None)
        if corpus_cache is not None and corpus_cache.notation_registry is not None:
            return corpus_cache.notation_registry
        reg = ns_mod.Registry.load(repo)
        if corpus_cache is not None:
            corpus_cache.notation_registry = reg
            corpus_cache.mlsysim_notation_loaded = True
        return reg

    def _notation_strict_inputs(self, root: Path):
        books = next((p for p in [root, *root.parents] if p.name == "books" and (p / "vol1").is_dir()), root / "books")
        repo = books.parent
        from cli.checks import notation_strict as ns
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            files: List[Path] = []
            for f in explicit_targets:
                if "_build" in f.parts or not f.is_file():
                    continue
                if f.suffix == ".qmd" and f.parent.name not in VOLUME_DIRS:
                    files.append(f)
                elif f.name.endswith("_quizzes.json"):
                    files.append(f)
            return repo, ns, sorted(dict.fromkeys(files))
        qmds = [f for f in sorted(books.glob("vol*/**/*.qmd")) if f.parent.name not in VOLUME_DIRS]
        files = qmds + sorted(books.glob("vol*/**/*_quizzes.json"))
        files = [f for f in files if "_build" not in f.parts]
        return repo, ns, files

    def _run_notation_strict(self, root: Path) -> ValidationRunResult:
        """Strict notation ratchet (added 2026-10-08).

        Every raw symbol in math is fingerprinted (symbol + its math span). A
        commit may remove fingerprints but never add one beyond the stored
        baseline, so the book can only move toward full registry notation.
        `./binder/binder notation report <file>` explains what to do.
        """
        t0 = time.time()
        repo, ns, files = self._notation_strict_inputs(root)
        reg = self._load_notation_registry(repo, ns)
        violations = []
        for f in files:
            violations += ns.scan_path(f, repo, reg)
        current = ns.baseline_of(violations)
        base_path = resolve_baseline_path(repo, "notation_strict_baseline.json")
        raw_baseline = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
        baseline = {
            k: v for k, v in raw_baseline.items()
            if not k.startswith("_") and isinstance(v, dict)
        }
        worse = ns.ratchet(current, baseline)
        issues: List[ValidationIssue] = []
        by_fp = {}
        for v in violations:
            by_fp.setdefault((v.file, v.fingerprint()), v)
        for f, fps in sorted(worse.items()):
            for fp in fps:
                v = by_fp[(f, fp)]
                issues.append(ValidationIssue(
                    file=f, line=v.line, code="notation-strict-new-raw-symbol",
                    message=(f"{v.raw} is used here but not declared for this chapter (add a row to the volume's notation chapter, or list it in the chapter's notation-local)"
                             if v.kind == "out-of-scope" else
                             f"{v.raw} is a retired macro name: write the canonical one"
                             if v.kind == "alias" else
                             f"new raw symbol {v.raw} ({v.kind}) in math: every symbol must be a registered macro"),
                    context=v.math[:160],
                    suggestion=("candidates: " + ", ".join("\\" + c["macro"] + " (" + c["meaning"] + ")" for c in v.suggestions[:4]))
                               if v.suggestions else "register a symbol; see ./binder/binder notation report " + f,
                    rule_doc="mlsysim/mlsysim/notation/data/README.md"))
        return ValidationRunResult(
            name="notation-strict",
            description="No new raw symbols in math (ratchet against the baseline)",
            files_checked=len(files), issues=issues, elapsed_ms=int((time.time() - t0) * 1000))

    def _run_notation_collisions(self, root: Path) -> ValidationRunResult:
        """One letter, one meaning per chapter (added 2026-10-08)."""
        t0 = time.time()
        repo, ns, files = self._notation_strict_inputs(root)
        reg = self._load_notation_registry(repo, ns)
        issues: List[ValidationIssue] = []
        checked = 0
        for f in files:
            rel = f.relative_to(repo)
            if len(rel.parts) < 2 or rel.parts[1] not in COLLISION_CHECKED_VOLUMES:
                continue
            if rel.as_posix().endswith(("frontmatter/notation.qmd", "glossary/glossary.qmd")):
                continue        # notation chapter and glossary: independent entries, every meaning by design
            checked += 1
            # an appendix of derivations: each ### derivation keeps its home chapter's notation
            level = 3 if "/backmatter/appendix_" in rel.as_posix() else 2
            for c in ns.glyph_collisions(self._read_text_cached(f), reg, level):
                issues.append(ValidationIssue(
                    file=str(rel), line=min(c["lines"]), code="notation-glyph-collision",
                    message=f"{', '.join(chr(92) + m for m in c['macros'])} all render ${c['latex']}$ in the section "
                            f"'{c['section'][:60]}': a reader sees one letter mean two things",
                    suggestion="give one of them a distinguishing subscript (a new entry), or use one meaning here",
                    rule_doc="mlsysim/mlsysim/notation/data/README.md"))
        return ValidationRunResult(
            name="notation-collisions", description="No chapter uses two symbols that render alike",
            files_checked=checked, issues=issues, elapsed_ms=int((time.time() - t0) * 1000))

    def _run_notation_conventions(self, root: Path) -> ValidationRunResult:
        """Every registry entry follows the naming and field conventions and is used in the book."""
        t0 = time.time()
        repo, _, files = self._notation_strict_inputs(root)
        if str(repo / "mlsysim") not in sys.path:
            sys.path.insert(0, str(repo / "mlsysim"))
        from mlsysim.notation import Notation
        from mlsysim.notation.types import convention_problems
        issues: List[ValidationIssue] = []
        aliases = Notation.aliases()
        used_macros = set(CORE_REQUIRED_ROWS)
        macro_pat = re.compile(r"\\([A-Z][A-Za-z0-9]*)")
        for f in files:
            if f.name == "notation.qmd":
                continue
            text = self._read_text_cached(f)
            text = re.sub(r"(?m)^notation-local:\s*\[.*?\]\s*$", "", text)
            for m in macro_pat.findall(text):
                raw = "\\" + m
                used_macros.add(aliases.get(raw, raw))
        for s_ in Notation.list():
            probs = list(convention_problems(s_))
            if probs:
                issues.append(ValidationIssue(file=f"mlsysim/mlsysim/notation/data/{s_.domain}.yaml", line=1,
                                              code="notation-convention",
                                              message=f"{s_.macro}: " + "; ".join(probs),
                                              rule_doc="mlsysim/mlsysim/notation/data/README.md"))
            if s_.macro not in used_macros:
                issues.append(ValidationIssue(
                    file=f"mlsysim/mlsysim/notation/data/{s_.domain}.yaml", line=1,
                    code="notation-registry-unused",
                    message=f"{s_.macro} is defined in {s_.domain}.yaml but is never used in any chapter or quiz",
                    suggestion=f"Remove unused macro {s_.macro} from mlsysim/mlsysim/notation/data/{s_.domain}.yaml and run `python3 tools/build_notation.py`",
                    rule_doc="mlsysim/mlsysim/notation/data/README.md"))
        macros_tex = repo / "books" / "shared" / "_includes" / "_macros.tex"
        if macros_tex.exists():
            tex_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z0-9]+)\}", macros_tex.read_text(encoding="utf-8")))
            expected_tex = {s_.macro.lstrip("\\") for s_ in Notation.list()} | {k.lstrip("\\") for k in aliases.keys()} | {"Glyph"}
            if tex_macros != expected_tex:
                diff = sorted((tex_macros ^ expected_tex))[:5]
                issues.append(ValidationIssue(
                    file="books/shared/_includes/_macros.tex", line=1,
                    code="notation-macros-unsynced",
                    message=f"_macros.tex is out of sync with mlsysim/notation/data/*.yaml (e.g., {', '.join(diff)})",
                    suggestion="Run `python3 tools/build_notation.py` and `python3 tools/generate_notation_stub.py`",
                    rule_doc="mlsysim/mlsysim/notation/data/README.md"))
        return ValidationRunResult(
            name="notation-conventions", description="Registry entries follow conventions and are used in the book",
            files_checked=len(Notation), issues=issues, elapsed_ms=int((time.time() - t0) * 1000))

    def _run_notation_forms(self, root: Path) -> ValidationRunResult:
        """Flag notation forms the Notation chapter rules out, inside math spans.

        Settled in the 2026-10-01 notation pass (see .claude/rules/notations.md):
        subscripts use \\text{} (not \\mathrm/\\rm), event probabilities use \\Pr
        and distributions lowercase p, big-O is \\mathcal{O}, transpose is ^T (vol4: ^\\top, D9), and
        grouped digits inside math use {,}. Skips Python cells, inline
        `{python}` references, TikZ blocks, and the notation files themselves
        (matplotlib labels inside Python cells legitimately use \\mathrm).
        """
        t0 = time.time()
        books = next((p for p in [root, *root.parents] if p.name == "books" and (p / "vol1").is_dir()),
                     root / "books")
        rules = [
            ("mathrm-subscript", re.compile(r"_\{?\s*(?:\\mathrm\{|\\rm\s)"),
             "subscript uses \\mathrm/\\rm; write \\text{...}"),
            ("capital-P-probability", re.compile(r"(?<![A-Za-z0-9\\_{])P\((?!t\)|N-1\)|N_\{\\text\{workers\}\}\)|\\WorkerCountWorkers\)|s\)|s_0\)|\\operatorname)"),
             "probability written P(...); use \\Pr(...) for events or p(...) for distributions"),
            ("bare-big-O", re.compile(r"(?<![A-Za-z\\_{}])(?<!\\mathcal )O\((?=\s*(?:1|n|N|S|d|\\log|log|k|m|B|P|D)\b)"),
             "asymptotic order written O(...); use \\mathcal{O}(...)"),
            ("transpose-top", re.compile(r"\^\{?\s*\\(?:top|mathsf\{T\})"),
             "transpose written ^\\top or ^{\\mathsf T}; use ^T"),
            ("transpose-T", re.compile(r"(?:\\(?:mathbf|boldsymbol)\{[^{}]*\}|[\])])\^\{?T\}?(?![A-Za-z{])"),
             "vol4 writes transpose ^\\top (D9); convert ^T"),
            ("math-thousands-comma", re.compile(r"(?<![\d{])\d{1,3},\d{3}(?!\d)"),
             "raw comma inside math renders as '4, 096'; write 4{,}096"),
        ]
        issues: List[ValidationIssue] = []
        files = 0
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            qmd_candidates = [
                q for q in explicit_targets
                if q.is_file() and q.suffix == ".qmd" and is_chapter_qmd(q)
                and any(re.fullmatch(r"vol\d+", part) for part in q.parts)
            ]
        else:
            qmd_candidates = [q for q in sorted(books.glob("vol*/**/*.qmd")) if is_chapter_qmd(q)]
        for qmd in qmd_candidates:
            files += 1
            text = self._read_text_cached(qmd)
            masked = re.sub(r"^```.*?^```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S | re.M)
            masked = re.sub(r"`\{python\}[^`]*`", "", masked)
            masked = masked.replace("\\$", "  ")  # escaped dollar signs are currency, not math delimiters
            for m in re.finditer(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", masked, flags=re.S):
                span = m.group(1) or m.group(2)
                line = masked.count("\n", 0, m.start()) + 1
                for code, pat, msg in rules:
                    # D9 (2026-10-01): transpose form is per volume; vol4 keeps ^\\top.
                    if code == "transpose-top" and "/vol4/" in str(qmd):
                        continue
                    if code == "transpose-T" and "/vol4/" not in str(qmd):
                        continue
                    if pat.search(span):
                        try:
                            rel_str = str(qmd.resolve().relative_to(books.parent.resolve()))
                        except ValueError:
                            rel_str = self._relative_file(qmd)
                        issues.append(ValidationIssue(
                            file=rel_str, line=line,
                            code=f"notation-{code}", message=msg, severity="error",
                            context=span.strip()[:160],
                        ))
        return ValidationRunResult(
            name="notation-forms",
            description="Banned notation forms inside math (Notation chapter rules)",
            files_checked=files, issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_mitpress_latin_running_text(self, root: Path) -> ValidationRunResult:
        """Prefer English over Latin abbreviations in running prose (§10.6).

        Flags e.g., i.e., etc., viz. in body prose. Permitted inside
        parentheses, footnotes, and notes (space-constrained contexts).
        """
        return self._run_audit_check(
            root, "audit.checks.latin_running_text",
            "latin-abbrevs", "English over Latin in running text (§10.6)",
        )

    def _run_mitpress_alt_text_style(self, root: Path) -> ValidationRunResult:
        """Alt-text inside `fig-alt="..."` follows body-prose rules (§10.12)."""
        return _import_check_module("figures_checks").run_mitpress_alt_text_style(self, root)

    def _run_figure_print_scale(
        self, root: Path, ns: Optional[argparse.Namespace] = None
    ) -> ValidationRunResult:
        """figures --scope print-scale: printed size of matplotlib body figures."""
        return _import_check_module("figures_checks").run_figure_print_scale(self, root, ns=ns)

    @staticmethod
    def _provenance_repo_root(root: Path, default_repo_root: Path) -> Path:
        return _import_check_module("figures_checks").provenance_repo_root(root, default_repo_root)

    def _run_figure_data_provenance(
        self, root: Path, ns: Optional[argparse.Namespace] = None
    ) -> ValidationRunResult:
        """figures --scope data-provenance: Tier-2 CSV headers, column schemas, and Frictionless manifest."""
        return _import_check_module("figures_checks").run_figure_data_provenance(self, root, ns=ns)

    def _run_figure_cell_provenance(
        self, root: Path, ns: Optional[argparse.Namespace] = None
    ) -> ValidationRunResult:
        """figures --scope cell-provenance: #fig-* Python cell header Provenance: block."""
        return _import_check_module("figures_checks").run_figure_cell_provenance(self, root, ns=ns)

    def _run_image_formats(self, root: Path) -> ValidationRunResult:
        """Validate image file formats using Pillow."""
        try:
            from cli.checks.image_formats import check_file
            from cli.checks.generated_paths import is_generated
        except ImportError:
            from binder.cli.checks.image_formats import check_file
            from binder.cli.checks.generated_paths import is_generated

        t0 = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            valid_exts = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
            image_files: List[Path] = sorted(
                f for f in explicit_targets
                if f.is_file() and f.suffix.lower() in valid_exts and not is_generated(f, root)
            )
        else:
            image_files = []
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp"):
                # 2026-09-12: stale _build copies of covers failed the push hook;
                # only tracked-content trees are checked.
                image_files.extend([
                    f for f in sorted(root.rglob(ext))
                    if not is_generated(f, root)
                ])

        issues: List[ValidationIssue] = []
        for img in image_files:
            try:
                bad = check_file(img, strict=False, verbose=False, fix=False, show_progress=False)
            except Exception as exc:  # an image Pillow cannot open is itself a finding
                issues.append(self._checker_error(self._relative_file(img), 0, "formats", exc))
                continue
            for tup in bad:
                fp, msg = tup[0], tup[1]
                actual = tup[2] if len(tup) > 2 else None
                expected = tup[3] if len(tup) > 3 else None
                detail = msg
                if actual and expected:
                    detail = f"{msg}: actual={actual}, expected={expected}"
                p = Path(fp)
                rel = (str(p.relative_to(root)) if p.is_absolute()
                       and p.is_relative_to(root) else fp)
                issues.append(ValidationIssue(
                    file=rel, line=0, code="image-format",
                    message=detail, severity="error", context="",
                ))

        return ValidationRunResult(
            name="image-formats",
            description="Image file format validation (Pillow)",
            files_checked=len(image_files), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_external_images(self, root: Path) -> ValidationRunResult:
        """Check for external image URLs in QMD files."""
        try:
            from cli.checks.external_images import ImageDownloader
        except ImportError:
            from binder.cli.checks.external_images import ImageDownloader

        t0 = time.time()
        downloader = ImageDownloader(str(root))
        explicit_targets = getattr(self, "_target_files", None)
        files_arg = (
            [f for f in explicit_targets if f.is_file() and f.suffix == ".qmd"]
            if explicit_targets is not None
            else None
        )
        try:
            files_processed, external_images = downloader.validate_external_images(
                False, files=files_arg, text_cache=self._text_cache
            )
        except Exception as e:
            elapsed = int((time.time() - t0) * 1000)
            return ValidationRunResult(
                name="external-images", description="External image URL detection",
                files_checked=0, elapsed_ms=elapsed,
                issues=[ValidationIssue(
                    file=str(root), line=0, code="external-images-runtime",
                    message=f"validate_external_images failed: {type(e).__name__}: {e}",
                    severity="error",
                )],
            )

        issues: List[ValidationIssue] = []
        for tup in external_images:
            # tuple shape: (file_path, fig_id, url)
            file_path, fig_id, url = tup[0], tup[1], tup[2]
            p = Path(file_path)
            if p.is_absolute():
                try:
                    rel = str(p.relative_to(root))
                except ValueError:
                    rel = file_path
            else:
                rel = file_path
            issues.append(ValidationIssue(
                file=rel, line=0, code="external-image",
                message=f"{fig_id} → {url}",
                severity="error", context="",
            ))

        return ValidationRunResult(
            name="external-images",
            description="External image URL detection",
            files_checked=files_processed, issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_svg_wellformedness(self, root: Path) -> ValidationRunResult:
        """Validate SVG files are well-formed XML."""
        start = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        if explicit_targets is not None:
            svg_files = sorted(
                f for f in explicit_targets
                if f.is_file() and f.suffix.lower() == ".svg" and "_files/mediabag/" not in str(f)
            )
        else:
            svg_files = [
                f for f in sorted(root.rglob("*.svg"))
                if "_files/mediabag/" not in str(f)
            ]
        issues: List[ValidationIssue] = []

        try:
            from lxml import etree
        except ImportError:
            return ValidationRunResult(
                name="svg-xml",
                description="Validate SVG XML well-formedness",
                files_checked=0,
                issues=[ValidationIssue(
                    file="(system)", line=0, code="svg_xml",
                    message="lxml not installed — skipping SVG validation",
                    severity="warning",
                )],
                elapsed_ms=int((time.time() - start) * 1000),
            )

        for svg_file in svg_files:
            try:
                etree.parse(str(svg_file))
            except etree.XMLSyntaxError as e:
                issues.append(
                    ValidationIssue(
                        file=self._relative_file(svg_file),
                        line=getattr(e, "lineno", 0) or 0,
                        code="svg_xml_error",
                        message=f"Malformed SVG XML: {e}",
                        severity="error",
                        context=str(e)[:120],
                    )
                )

        return ValidationRunResult(
            name="svg-xml",
            description="Validate SVG XML well-formedness",
            files_checked=len(svg_files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_json_syntax(self, root: Path) -> ValidationRunResult:
        """Validate JSON file syntax."""
        t0 = time.time()
        json_files = [root] if root.is_file() else sorted(root.rglob("*.json"))
        if not json_files:
            return ValidationRunResult(
                name="json-syntax", description="Validate JSON file syntax",
                files_checked=0, issues=[], elapsed_ms=0,
            )
        issues: List[ValidationIssue] = []
        for fpath in json_files:
            try:
                with open(fpath, "r") as f:
                    json.load(f)
            except json.JSONDecodeError as e:
                issues.append(ValidationIssue(
                    file=str(fpath), line=e.lineno or 0, code="json-syntax",
                    message=f"Invalid JSON: {e.msg}", severity="error",
                ))
            except Exception as e:
                issues.append(ValidationIssue(
                    file=str(fpath), line=0, code="json-syntax",
                    message=f"Cannot read: {e}", severity="error",
                ))
        elapsed = int((time.time() - t0) * 1000)
        return ValidationRunResult(
            name="json-syntax", description="Validate JSON file syntax",
            files_checked=len(json_files), issues=issues, elapsed_ms=elapsed,
        )

    def _run_unit_tests(self, root: Path) -> ValidationRunResult:
        """Run physics engine unit conversion tests.

        Native import of mlsysim/tests/units/test_units_book_contract.py via
        importlib — no subprocess. The script's test list is gated by
        ``if __name__ == "__main__"``, so we discover ``test_*`` callables
        on the imported module ourselves and run each, capturing the
        script's module-level FAILURES list per test. The script remains
        callable as a standalone CLI for direct ad-hoc runs.
        """
        import importlib.util
        import sys as _sys
        import io
        import contextlib

        book_dir = Path(__file__).resolve().parent.parent.parent  # binder/
        root_dir = getattr(getattr(self, "config_manager", None), "root_dir", None) or book_dir.parent
        script = Path(root_dir) / "mlsysim" / "tests" / "units" / "test_units_book_contract.py"

        # t0 starts BEFORE the import: pint registry construction and
        # mlsysim constants happen at module-load time, so that's where
        # most of the wall-clock cost actually is.
        t0 = time.time()
        if not script.is_file():
            elapsed = int((time.time() - t0) * 1000)
            return ValidationRunResult(
                name="unit-tests",
                description="Run physics engine unit conversion tests",
                files_checked=0,
                issues=[
                    ValidationIssue(
                        file=str(script),
                        line=1,
                        code="unit_test_missing",
                        message=f"Unit test module not found: {script}",
                        severity="error",
                    )
                ],
                elapsed_ms=elapsed,
            )
        mod_name = "mlsys_test_units"
        if mod_name in _sys.modules:
            mod = _sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, script)
            mod = importlib.util.module_from_spec(spec)
            _sys.modules[mod_name] = mod
            try:
                # Suppress module-import banners; binder owns rendering.
                with contextlib.redirect_stdout(io.StringIO()):
                    spec.loader.exec_module(mod)
            except Exception as e:
                return ValidationRunResult(
                    name="unit-tests", description="Physics engine unit conversion tests",
                    files_checked=0,
                    elapsed_ms=int((time.time() - t0) * 1000),
                    issues=[ValidationIssue(
                        file=str(script.name), line=0, code="unit-tests-import",
                        message=f"Could not import {script.name}: {type(e).__name__}: {e}",
                        severity="error",
                    )],
                )

        # Discover test functions on the module (mirrors pytest convention).
        test_fns = sorted(
            (name, getattr(mod, name)) for name in dir(mod)
            if name.startswith("test_") and callable(getattr(mod, name))
        )
        issues: List[ValidationIssue] = []
        for name, fn in test_fns:
            # Reset the module-level FAILURES list so we can capture per-test failures.
            mod.FAILURES = []
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = fn()
            except Exception as e:
                issues.append(ValidationIssue(
                    file=str(script.name), line=0, code=name,
                    message=f"{name} raised {type(e).__name__}: {e}",
                    severity="error",
                ))
                continue
            if result is False or mod.FAILURES:
                # Each entry in FAILURES is a pre-formatted "  ✗ ..." string.
                detail = "; ".join(f.strip() for f in mod.FAILURES) or "test returned False"
                issues.append(ValidationIssue(
                    file=str(script.name), line=0, code=name,
                    message=f"{name}: {detail}",
                    severity="error",
                ))

        return ValidationRunResult(
            name="unit-tests",
            description="Physics engine unit conversion tests",
            files_checked=len(test_fns), issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # ------------------------------------------------------------------
    # Migrated runners (2026-05-06): scripts that previously lived as
    # standalone pre-commit entries have moved into binder so every
    # book-* check has one entry point. The scripts themselves remain
    # callable from the CLI for ad-hoc use; these wrappers convert their
    # exit code to a ValidationRunResult so they show up in the standard
    # check summary table.
    # ------------------------------------------------------------------

    def _run_index_module_check(self, root: Path, check: str, name: str,
                                description: str) -> ValidationRunResult:
        """Run one ``_index_checks.<check>`` function and wrap its findings."""
        from cli.commands import _index_checks

        t0 = time.time()
        explicit_targets = getattr(self, "_target_files", None)
        fn = getattr(_index_checks, check)
        if explicit_targets is not None and check in ("check_tag_placement", "check_makeindex_encap_conflicts"):
            target_files = _index_checks._resolve_target_files(root, list(explicit_targets))
            raw = fn(root, files=target_files, text_cache=self._text_cache)
            files_checked = len(target_files)
        else:
            raw = fn(root, text_cache=self._text_cache)
            files_checked = len(_index_checks._iter_qmd_files(root))
        issues = self._issues_from_records(
            raw, file_map=lambda f: self._display_path(f, root))
        return self._result(name, description, files_checked, issues, t0)

    def _run_index_anti_patterns(self, root: Path) -> ValidationRunResult:
        """index --scope anti-patterns: \\index{} anti-patterns from §9."""
        return self._run_index_module_check(
            root, "check_anti_patterns", "index-anti-patterns",
            "\\index{} anti-patterns (corpus-level)")

    def _run_index_tag_placement(self, root: Path) -> ValidationRunResult:
        """index --scope tag-placement: \\index{} not inside bold/italic/code/heading."""
        return self._run_index_module_check(
            root, "check_tag_placement", "index-tag-placement",
            "\\index{} forbidden placement (bold/code/headings)")

    def _run_index_xref_resolves(self, root: Path) -> ValidationRunResult:
        """index --scope xref-resolves: every |see / |seealso resolves."""
        return self._run_index_module_check(
            root, "check_xref_resolves", "index-xref-resolves",
            "\\index{} see/seealso target resolution")

    def _run_index_encap_conflicts(self, root: Path) -> ValidationRunResult:
        """index --scope encap-conflicts: no direct \\index{X} and \\index{X|see{Y}} on same term."""
        return self._run_index_module_check(
            root, "check_makeindex_encap_conflicts", "index-encap-conflicts",
            "\\index{} makeindex encap conflict check")

    def _run_index_placement_contexts(self, root: Path) -> ValidationRunResult:
        """index --scope forbidden-contexts: \\index{} in code / math / attribute strings.

        Catches anti-patterns from index.md §1 + book-prose.md §7:

          - \\index{} inside ```{python} ... ``` fences (LaTeX never indexes
            code; leaks as literal text in displayed code).
          - \\index{} inside $..$ or $$..$$ math (corrupts makeindex key
            parsing; anti-pattern #4 'Math in key').
          - \\index{} inside fig-cap=, fig-alt=, tbl-cap=, tbl-alt=,
            lst-cap=, title= attribute strings (Quarto extracts as plain
            text for HTML tooltips / PDF bookmarks / EPUB metadata; leaks
            as literal text).

        Wraps the native audit check at binder/tools/audit/checks/index_placement.py.
        """
        return self._run_audit_check(
            root, "audit.checks.index_placement",
            "index-placement-contexts",
            "\\index{} forbidden contexts (code / math / attribute strings)",
        )

    def _run_index_bold_definitions(self, root: Path) -> ValidationRunResult:
        """index --scope bold-definitions: body-prose bold ⟺ \\index{!definition} co-location."""
        return self._run_index_module_check(
            root, "check_bold_definitions", "bold-definitions",
            "\\index{!definition} bold co-location and uniqueness per emphasis-bold.md")

    def _run_lego_dead_code(self, root: Path) -> ValidationRunResult:
        """code --scope lego-dead-code: LEGO variables defined but never used.

        Native implementation backed by cli.checks.lego_dead_code.
        """
        from cli.checks.lego_dead_code import audit_paths

        t0 = time.time()
        files = self._qmd_files(root)
        issues = self._issues_from_violations(audit_paths(files)) if files else []
        return ValidationRunResult(
            name="lego-dead-code",
            description="LEGO variables defined but never referenced",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    def _run_lego_prose_literals(self, root: Path) -> ValidationRunResult:
        """code --scope lego-prose-literals: walkthrough prose must not hardcode computed operands."""
        return self._run_registry_file_check(
            root, "check_lego_prose_literals", "lego-prose-literals", "LEGO walkthrough prose literal scan")

    def _run_lego_prose_units(self, root: Path) -> ValidationRunResult:
        """code --scope lego-prose-units: units after {python} *_str in prose."""
        return self._run_registry_file_check(
            root, "check_lego_prose_units", "lego-prose-units", "LEGO prose unit-after-_str scan")

    def _run_rendered_doubled_words(self, root: Path) -> ValidationRunResult:
        """code --scope rendered-doubled-words: doubled words after substitution.

        Source-level scans cannot see these: in ```{python} X.fps_str` FPS`` the
        source holds one "FPS" and the render shows two. Executes LEGO cells.
        """
        return self._run_registry_file_check(
            root, "check_rendered_doubled_words", "rendered-doubled-words", "doubled words in substituted prose")

    def _run_lego_load_pint(self, root: Path) -> ValidationRunResult:
        """code --scope lego-load-pint: physical *_value must use ureg/registry."""
        return self._run_registry_file_check(
            root, "check_lego_load_pint", "lego-load-pint", "LEGO pint LOAD lint")

    def _run_lego_equations(self, root: Path) -> ValidationRunResult:
        """code --scope lego-equations: numeric A/B=C coherence in prose."""
        return self._run_registry_file_check(
            root, "check_lego_equations", "lego-equations", "LEGO equation coherence")

    def _run_lego_cell_architecture(self, root: Path) -> ValidationRunResult:
        """code --scope lego-cell-architecture: single-class and class-first placement."""
        return self._run_registry_file_check(
            root, "check_lego_cell_architecture", "lego-cell-architecture", "LEGO cell architecture scan")

    def _run_lego_stage4_purity(self, root: Path) -> ValidationRunResult:
        """code --scope lego-stage4-purity: Stage 4 display string purity."""
        return self._run_registry_file_check(
            root, "check_lego_stage4_purity", "lego-stage4-purity", "LEGO Stage 4 purity scan")


    # Binary units are banned in rendered prose (prose-craft.md: "Never binary
    # units in prose. Write GB and TB, not GiB or TiB"). Exactly one helper is
    # allowed to take a binary unit: fmt_memory_capacity, which exists to hold a
    # precise binary magnitude while printing the branded decimal label vendors
    # actually use ("80 GB" for 80 GiB of HBM). Any OTHER fmt_* given a binary
    # unit prints the binary unit itself.
    BINARY_UNITS = ("GiB", "MiB", "KiB", "TiB")
    BRANDED_HELPER = "fmt_memory_capacity"

    def _run_binary_units_in_output(self, root: Path) -> ValidationRunResult:
        """Flag formatter calls that leak binary units into rendered output.

        Added 2026-08-13. A camera-ready audit found `fmt_memory(fp16, unit=GiB)`
        rendering "13 GiB" in body prose, next to three other sites giving the
        same quantity as "14 GB", and `fmt_qty(cap, GiB)` printing GiB into a
        hardware reference table. Both are invisible to a prose-level grep for
        "GiB" because the unit only appears in the formatter argument.

        The rule is mechanical: fmt_memory_capacity may take a binary unit;
        nothing else may. Error messages name the exact replacement so the fix
        is unambiguous.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        call_re = re.compile(
            r"\b(fmt_[a-z_]+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)"
        )
        unit_re = re.compile(r"(?<![\w.])(" + "|".join(self.BINARY_UNITS) + r")(?![\w])")

        for file in files:
            for idx, line in enumerate(self._read_text(file).splitlines(), 1):
                for m in call_re.finditer(line):
                    helper, args = m.group(1), m.group(2)
                    if helper == self.BRANDED_HELPER:
                        continue
                    um = unit_re.search(args)
                    if not um:
                        continue
                    rel = self._relative_file(file)
                    unit = um.group(1)
                    decimal = {"GiB": "GB", "MiB": "MB", "KiB": "KB", "TiB": "TB"}[unit]
                    issues.append(ValidationIssue(
                        file=rel,
                        line=idx,
                        code="binary_unit_in_output",
                        message=(
                            f"{helper}(...{unit}...) renders the binary unit "
                            f"'{unit}' into prose, which prose-craft.md forbids. "
                            f"FIX — pick one: (a) if this is a COMPUTED SIZE, use "
                            f"the decimal unit: replace `{unit}` with `{decimal}` "
                            f"(the magnitude changes; re-check any sentence that "
                            f"adds or subtracts it); (b) if this is a HARDWARE "
                            f"CAPACITY that vendors brand in decimal (an '80 GB' "
                            f"A100 holding 80 GiB), use "
                            f"`{self.BRANDED_HELPER}(<value>, unit={unit})`, which "
                            f"keeps the binary magnitude and prints '{decimal}'. "
                            f"Do NOT mix the two in one sentence: a branded "
                            f"capacity minus a decimal size does not add up."
                        ),
                        severity="error",
                        context=m.group(0)[:100],
                    ))

        return ValidationRunResult(
            name="binary-units-in-output",
            description="Only fmt_memory_capacity may take a binary unit; others leak GiB/MiB into prose",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # Accelerator families whose version suffix is written inconsistently.
    # Canonical form is SPACED, matching the vendor's own product naming
    # ── LaTeX balance ────────────────────────────────────────────────────────
    # Added 2026-08-13 after a corpus-wide cleanup script silently corrupted 38
    # math sites across both volumes: it stripped the backslash from `\}` (32x,
    # turning `\max\{B : ...\}` into `\max\{B : ...}`) and the opening `$` from
    # `$<` (6x, leaving an orphan `$`). Every one of those passed `check math`,
    # `check all`, and a full pre-commit run. LaTeX would have failed at PDF
    # build time, far from the edit that caused it.
    #
    # Three rules, ordered by signal strength:
    #   1. \left/\right followed by a BARE brace  -> always invalid LaTeX
    #   2. escaped braces unbalanced inside one math span
    #   3. odd number of unescaped `$` on a prose line
    _LB_INLINE_CODE = re.compile(r"`[^`]*`")
    # A `$` is a math delimiter when preceded by an EVEN number of backslashes
    # (zero counts). `\$` is an escaped literal dollar; `\\$` is an escaped
    # backslash (a TikZ line break) followed by a real delimiter.
    _LB_DOLLAR = re.compile(r"(?<!\\)(?:\\\\)*\$")
    # Quarto attribute strings are parsed once before Pandoc sees them, so a
    # literal dollar is written `\\$` there. Collapse that doubling before
    # applying the rule above.
    _LB_ATTR_LINE = re.compile(r"\b(fig|tbl|lst)-(cap|alt)\s*=")
    # Added 2026-11-20: a math `$` written directly before an inline value
    # (`$`{python} x`$`) splits one equation around the substitution. After
    # the value is inserted the `$` sits before a digit, which Pandoc does not
    # accept as a closing delimiter; MathJax tolerated it, but the Vol II PDF
    # failed with "Missing $ inserted" (16_responsible_ai equal-opportunity
    # notebook). Build the whole expression as a `_math` export instead.
    _LB_SPLIT_MATH = re.compile(r"(?<!\\)\$`\{python\}")
    _LB_LEFTRIGHT_BARE = re.compile(r"\\(left|right)\s*([{}])")
    _LB_DISPLAY = re.compile(r"\$\$")

    def _lb_strip(self, line: str) -> str:
        """Blank out inline code spans so their `$` and braces do not count."""
        return self._LB_INLINE_CODE.sub(lambda m: " " * len(m.group(0)), line)

    def _run_latex_balance(self, root: Path) -> ValidationRunResult:
        """Flag math that cannot compile: bare \\left}/\\right}, unbalanced
        escaped braces inside a math span, and odd `$` counts in prose.

        Skips fenced code blocks and inline code spans. `$$` display math is
        accumulated across lines, so a multi-line display equation is checked as
        one span rather than line by line.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        for file in files:
            rel = self._relative_file(file)
            in_code = False
            in_display = False
            disp_buf: List[str] = []
            disp_start = 0

            in_tikz = False
            for idx, raw in enumerate(self._read_text(file).splitlines(), 1):
                stripped = raw.strip()
                if stripped.startswith("```"):
                    if in_code:
                        in_code = in_tikz = False
                    else:
                        in_code = True
                        # TikZ blocks are fenced, but their node labels carry
                        # real `$...$` math that must still balance. Check the
                        # math rules there; skip the escaped-brace rule, since
                        # TikZ braces are node/option syntax, not set braces.
                        in_tikz = "tikz" in stripped.lower()
                    continue
                if in_code and not in_tikz:
                    continue

                # Rule 0 — math split around an inline {python} value.
                if not in_code and self._LB_SPLIT_MATH.search(raw):
                    issues.append(ValidationIssue(
                        file=rel, line=idx, code="latex_split_math_inline",
                        message=(
                            "A math `$` touches an inline `{python}` value, so one "
                            "equation is split around the substitution. It renders "
                            "in HTML but breaks the PDF. Export the whole "
                            "expression from the cell with fmt_math as a `_math` "
                            "string."
                        ),
                        severity="error", context=raw.strip()[:120],
                    ))

                line = self._lb_strip(raw)

                # Rule 1 — \left} / \right{ etc. Always wrong, anywhere.
                for m in self._LB_LEFTRIGHT_BARE.finditer(line):
                    issues.append(ValidationIssue(
                        file=rel, line=idx, code="latex_bare_delimiter",
                        message=(
                            f"`\\{m.group(1)}{m.group(2)}` uses a bare brace. "
                            f"\\left and \\right need an ESCAPED brace: write "
                            f"`\\{m.group(1)}\\{m.group(2)}`. A bare brace here "
                            f"does not compile."
                        ),
                        severity="error", context=raw.strip()[:120],
                    ))

                # Track $$ display blocks and check each as one span.
                dollars_dd = len(self._LB_DISPLAY.findall(line))
                if in_display:
                    disp_buf.append(line)
                    if dollars_dd:
                        in_display = False
                        self._lb_check_braces(
                            " ".join(disp_buf), rel, disp_start, issues, raw)
                        disp_buf = []
                    continue
                if dollars_dd == 1:
                    in_display = True
                    disp_start = idx
                    disp_buf = [line]
                    continue
                if dollars_dd >= 2:
                    self._lb_check_braces(line, rel, idx, issues, raw)
                    continue

                # Rule 3 — odd count of unescaped `$` on a normal line.
                # A `$` preceded by ANY backslash is a literal dollar, not a
                # delimiter. That covers `\$` in prose and the `\\$` form that
                # appears inside fig-cap/tbl-cap attribute strings, where the
                # attribute parser eats one backslash before Pandoc sees it.
                bare = line
                if self._LB_ATTR_LINE.search(bare):
                    bare = bare.replace("\\\\", "\\")
                if len(self._LB_DOLLAR.findall(bare)) % 2 == 1:
                    issues.append(ValidationIssue(
                        file=rel, line=idx, code="latex_unbalanced_dollar",
                        message=(
                            "Odd number of unescaped `$` on this line, so an "
                            "inline math span is not closed. Usual cause: an "
                            "opening `$` was dropped (`$<1$` becoming `< 1$`). "
                            "Escape a currency dollar as `\\$`."
                        ),
                        severity="error", context=raw.strip()[:120],
                    ))
                elif not in_tikz:
                    # Rule 2 — per inline math span.
                    for span in re.findall(r"(?<!\\)\$(.+?)(?<!\\)\$", bare):
                        self._lb_check_braces(span, rel, idx, issues, raw)

            if in_display and disp_buf:
                self._lb_check_braces(
                    " ".join(disp_buf), rel, disp_start, issues, raw)

        return ValidationRunResult(
            name="latex-balance",
            description=f"LaTeX math balance ({len(files)} files)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _lb_check_braces(self, span: str, rel: str, line_no: int,
                         issues: List[ValidationIssue], raw: str) -> None:
        """Escaped braces must balance inside a single math span."""
        opens = len(re.findall(r"(?<!\\)\\\{", span))
        closes = len(re.findall(r"(?<!\\)\\\}", span))
        if opens == closes:
            return
        if opens > closes:
            msg = (
                f"{opens} `\\{{` but {closes} `\\}}` in this math span: a set "
                f"brace is not closed. Usual cause: a cleanup pass stripped the "
                f"backslash, turning `\\}}` into a plain `}}` that LaTeX reads "
                f"as a group close."
            )
        else:
            msg = (
                f"{closes} `\\}}` but {opens} `\\{{` in this math span: a "
                f"closing set brace has no opener."
            )
        issues.append(ValidationIssue(
            file=rel, line=line_no, code="latex_unbalanced_escaped_brace",
            message=msg, severity="error", context=raw.strip()[:120],
        ))

    # (Google Cloud writes "TPU v4", "TPU v5e", "TPU v5p").
    HW_VERSION_FAMILIES = ("TPU",)

    def _run_hardware_version_form(self, root: Path) -> ValidationRunResult:
        """Flag accelerator version names written in the non-canonical form.

        Added 2026-08-13. A camera-ready audit found the corpus almost exactly
        split: TPUv4 x36 / TPU v4 x25, TPUv1 x10 / TPU v1 x16, TPUv5p x12 /
        TPU v5p x13. Neither form dominates, so a reader sees both within a few
        pages. Canonical is the spaced form, which is what Google itself uses.

        Skips code fences, chunk options, `\\index{}` keys, and identifiers such
        as Hardware.Cloud.TPUv4 or a `tpuv4_` variable, where the closed form is
        a symbol rather than prose.

        default=False: normalizing ~66 closed-form occurrences is a corpus pass,
        not a commit-time gate. Flip to default=True once that pass lands.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        closed_re = re.compile(
            r"(?<![\w.])(" + "|".join(self.HW_VERSION_FAMILIES) + r")(v\d+[a-z]*)(?![\w])"
        )

        for file in files:
            in_code = False
            for idx, line in enumerate(self._read_text(file).splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or stripped.startswith("#|"):
                    continue
                # Strip contexts where the closed form is an identifier, not prose.
                scrubbed = re.sub(r"\\index\{[^}]*\}|`[^`]*`|\{#[^}]*\}", "", line)
                for m in closed_re.finditer(scrubbed):
                    family, ver = m.group(1), m.group(2)
                    issues.append(ValidationIssue(
                        file=self._relative_file(file),
                        line=idx,
                        code="hardware_version_form",
                        message=(
                            f"'{family}{ver}' uses the closed version form. "
                            f"Canonical is the spaced form the vendor uses: "
                            f"FIX — replace `{family}{ver}` with `{family} {ver}`. "
                            f"Leave the closed form untouched inside code, "
                            f"`\\index{{}}` keys, and identifiers such as "
                            f"Hardware.Cloud.{family}{ver} or {family.lower()}{ver}_bw_str; "
                            f"only rendered prose, headings, captions and table "
                            f"cells are in scope."
                        ),
                        severity="warning",
                        context=scrubbed.strip()[:100],
                    ))

        return ValidationRunResult(
            name="hardware-version-form",
            description="Accelerator version naming uses one canonical (spaced) form book-wide",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ── LEGO stage-3 guard strength ────────────────────────────────────────
    #
    # lego.md, "Stage 3 (GUARD) Rule: Guard the Prose Claims":
    #
    #     Loose check (Forbidden): check(result > 0) or check(die_area is not
    #     None). Loose checks pass even when a parameter change invalidates
    #     the text!
    #
    # A guard exists so that a registry or formula change fails loudly instead
    # of silently drifting away from the sentence it backs. A positivity or
    # existence assertion cannot do that: almost every physical quantity in the
    # book is positive, so the check is true before and after the drift.
    #
    # Added 2026-08-17, after a pass hand-tightened these across ~15 chapters.

    #: Predicate shapes that prove nothing about the prose claim.
    _WEAK_GUARD_PATTERNS = (
        (re.compile(r"^.+\bis\s+(?:not\s+)?None$"), "existence only"),
        (re.compile(r"^len\s*\(.+\)\s*(?:>|>=|!=)\s*0$"), "non-empty only"),
        (re.compile(r"^.+?(?:>|>=|!=)\s*0(?:\.0+)?\s*(?:\*\s*[\w.]+)?$"), "positivity only"),
    )

    @staticmethod
    def _first_call_argument(text: str) -> str | None:
        """Return the first top-level argument of a call, given the text after '('.

        Splits on the first comma that is not nested inside brackets or quotes,
        so `check(abs(a - b) < 0.1, "msg")` yields `abs(a - b) < 0.1`.
        """
        depth = 0
        quote = None
        for idx, ch in enumerate(text):
            if quote:
                if ch == quote and (idx == 0 or text[idx - 1] != "\\"):
                    quote = None
                continue
            if ch in "\"'":
                quote = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                if depth == 0:
                    return text[:idx]
                depth -= 1
            elif ch == "," and depth == 0:
                return text[:idx]
        return None

    def _run_table_colwidths_sum(self, root: Path) -> ValidationRunResult:
        """tables --scope colwidths-sum: width vectors must sum to 100.

        auto-tblwidth.md: "Widths are percentages and must sum to 100."
        layout.md:        "Widths are integer percentages and should sum to 100."

        Added 2026-08-17: restoring a copyeditor PR wholesale reintroduced four
        vectors summing to 110 that had previously been normalized.
        """
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        pat = re.compile(r'tbl-colwidths="\[([0-9,\s]+)\]"')

        # PR #2094's copyedited Volume I layout deliberately uses these
        # relative-width vectors. Quarto normalizes them at render time, and
        # the full 1,010-page visual baseline verifies the resulting layout.
        # Keep the exceptions exact so other non-100 vectors still fail.
        approved_layout_vectors = {
            ("vol1/frontmatter/_conventions.qmd", (17, 85)),
            ("vol1/introduction/introduction.qmd", (10, 19, 24, 29, 17)),
            ("vol1/ml_lifecycle/ml_lifecycle.qmd", (16, 44, 50)),
        }

        for file in files:
            for idx, line in enumerate(self._read_text(file).splitlines(), 1):
                for m in pat.finditer(line):
                    vals = [int(x) for x in m.group(1).split(",") if x.strip()]
                    if not vals or sum(vals) == 100:
                        continue
                    relative_file = self._relative_file(file)
                    if (relative_file, tuple(vals)) in approved_layout_vectors:
                        continue
                    issues.append(
                        ValidationIssue(
                            file=relative_file,
                            line=idx,
                            code="tbl_colwidths_sum",
                            message=(
                                f"tbl-colwidths sums to {sum(vals)}, not 100; "
                                f"rescale keeping the same proportions"
                            ),
                            severity="error",
                            context=f"[{m.group(1)}]",
                        )
                    )

        return ValidationRunResult(
            name="table-colwidths-sum",
            description="tbl-colwidths vectors must sum to 100",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_appendix_opening_shape(self, root: Path) -> ValidationRunResult:
        """structure --scope appendix-opening: appendices open unheaded."""
        return _import_check_module("structure_checks").run_appendix_opening_shape(self, root)

    def _run_lego_guard_strength(self, root: Path) -> ValidationRunResult:
        """code --scope lego-guard-strength: stage-3 guards must bound the claim."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []
        call = re.compile(r"\bcheck\s*\(")

        for file in files:
            in_python = False
            for idx, line in enumerate(self._read_text(file).splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    # Track only python cells; guards live nowhere else.
                    in_python = (not in_python) and "{python}" in stripped
                    continue
                if not in_python or stripped.startswith("#"):
                    continue
                m = call.search(line)
                if not m:
                    continue
                predicate = self._first_call_argument(line[m.end():])
                if predicate is None:
                    continue  # guard wraps onto the next line; skip rather than guess
                predicate = predicate.strip()
                for pattern, why in self._WEAK_GUARD_PATTERNS:
                    if pattern.match(predicate):
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="lego_guard_strength",
                                message=(
                                    f"Guard asserts {why}; bound the prose claim "
                                    f"instead (see lego.md stage 3)"
                                ),
                                severity="warning",
                                context=predicate[:120],
                            )
                        )
                        break

        return ValidationRunResult(
            name="lego-guard-strength",
            description="Stage-3 check() guards must bound the prose claim",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    def _run_lego_units(self, root: Path) -> ValidationRunResult:
        """Report LEGO unit issues above the recorded baseline. New issues fail the check."""
        import json
        from cli.checks.lego_units import lint_file

        t0 = time.time()
        repo = self.config_manager.root_dir
        qmd_files = self._qmd_files(root)
        baseline = resolve_baseline_path(repo, "lego_units_baseline.json")
        allowed: set[tuple[str, str, str]] = set()
        if baseline.exists():
            for entry in json.loads(baseline.read_text(encoding="utf-8")):
                allowed.add((entry["rule"], entry["file"], entry["message"]))

        issues: list[ValidationIssue] = []
        for qmd in qmd_files:
            for issue in lint_file(qmd, repo):
                key = (issue.rule, issue.file, issue.message)
                if key in allowed:
                    continue
                issues.append(
                    ValidationIssue(
                        file=issue.file,
                        line=issue.line,
                        code=issue.rule,
                        message=issue.message,
                        severity=issue.severity,
                    )
                )
        return ValidationRunResult(
            name="lego-units",
            description=f"LEGO unit discipline lint ({len(qmd_files)} files)",
            files_checked=len(qmd_files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # ------------------------------------------------------------------
    # Check 1: \${python} collision detector  (code group)
    # ------------------------------------------------------------------
    #
    # An escaped dollar immediately before {python} — i.e. \${python} —
    # silently fails to render as an inline expression. The correct form
    # is \$\`{python}  (backtick between \$ and {python}).
    # Zero violations expected on the current corpus; this prevents
    # regression.

    # Pattern: backslash-dollar immediately before {python} WITHOUT a
    # preceding backtick.  The negative lookbehind ensures we skip the
    # correct form \$`{python}.
    _DOLLAR_PYTHON_COLLISION = re.compile(
        r"(?<!`)"           # not preceded by backtick (the correct form)
        r"\\\$\{python\}"   # literal \${python}
    )

    def _run_python_dollar_collision(self, root: Path) -> ValidationRunResult:
        r"""Flag \${python} in QMD prose — silently fails to render."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        raw_latex_start = re.compile(r"^\\\[|^\$\$|^\\begin\{")
        raw_latex_end = re.compile(r"^\\\]|^\$\$|^\\end\{")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_code = False
            in_raw_latex = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                # Toggle code fences
                if stripped.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code:
                    continue
                # Skip raw LaTeX blocks (display math, \begin{} environments).
                # A block that opens and closes on one line (`$$ x $$`) must not
                # switch the state on, or the prose after it goes unscanned.
                if raw_latex_start.match(stripped):
                    one_line = (
                        (stripped.startswith("$$") and stripped.count("$$") >= 2)
                        or (stripped.startswith("\\[") and "\\]" in stripped)
                        or (stripped.startswith("\\begin{") and "\\end{" in stripped)
                    )
                    in_raw_latex = not one_line
                    continue
                if in_raw_latex:
                    if raw_latex_end.match(stripped) or stripped.endswith(("$$", "\\]")):
                        in_raw_latex = False
                    continue

                for m in self._DOLLAR_PYTHON_COLLISION.finditer(line):
                    context = line[max(0, m.start() - 10): min(len(line), m.end() + 20)].strip()
                    issues.append(
                        ValidationIssue(
                            file=self._relative_file(file),
                            line=idx,
                            code="python_dollar_collision",
                            message=(
                                r"\${python} silently fails to render — "
                                r"use \$\`{python} (backtick between \$ and {python})"
                            ),
                            severity="error",
                            context=context,
                            suggestion=r"\${python} x_str` → \$`{python} x_str`",
                        )
                    )

        return ValidationRunResult(
            name="python-dollar-collision",
            description=r"\${python} collision detector (prevents silent render failure)",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Check 2: suffix-consistency blocklist  (math group)
    # ------------------------------------------------------------------
    #
    # Scans suffix="..." values in fmt() calls inside {python} cells for
    # banned unit conventions. This is a blocklist, not an allowlist:
    # everything is allowed except the explicitly banned patterns.

    _SUFFIX_VALUE = re.compile(r"""suffix\s*=\s*(?:"([^"]*)"|'([^']*)')""")

    # Banned patterns: wrong unit conventions for rate/throughput suffixes.
    _BANNED_SUFFIXES: Set[str] = {
        # Wrong pluralization of /s rate units
        " TFLOPS/s", " GFLOPS/s",
        # Wrong conventions — should use slash-s form
        " TFLOPS", " TFLOPs",
        " Gbps", " Mbps", " GBps", " TBps",
    }

    def _run_suffix_consistency(self, root: Path) -> ValidationRunResult:
        """Flag banned suffix= values in fmt() calls (wrong unit conventions)."""
        start = time.time()
        files = self._qmd_files(root)
        issues: List[ValidationIssue] = []

        block_start = re.compile(r"^```\{python\}")
        block_end = re.compile(r"^```\s*$")

        for file in files:
            lines = self._read_text(file).splitlines()
            in_python = False
            for idx, line in enumerate(lines, 1):
                if block_start.match(line):
                    in_python = True
                    continue
                if block_end.match(line):
                    in_python = False
                    continue
                if not in_python:
                    continue

                for m in self._SUFFIX_VALUE.finditer(line):
                    val = m.group(1) if m.group(1) is not None else m.group(2)
                    if val in self._BANNED_SUFFIXES:
                        issues.append(
                            ValidationIssue(
                                file=self._relative_file(file),
                                line=idx,
                                code="suffix_banned_convention",
                                message=(
                                    f'suffix="{val}" uses a banned unit convention. '
                                    f"Rate units should use TFLOP/s, PFLOP/s, GB/s, etc. "
                                    f"(slash-s form, no trailing S pluralization)."
                                ),
                                severity="error",
                                context=line.strip()[:160],
                            )
                        )

        return ValidationRunResult(
            name="suffix-consistency",
            description="Blocklist for banned suffix= unit conventions in fmt() calls",
            files_checked=len(files),
            issues=issues,
            elapsed_ms=int((time.time() - start) * 1000),
        )

    # ------------------------------------------------------------------
    # Check 3: PDF UserWarning check  (pdf group, default=False)
    # ------------------------------------------------------------------
    #
    # Post-build: scan extracted PDF text for "UserWarning" strings that
    # may indicate a Python warning leaked into the rendered output.

    def _run_pdf_warnings(self, root: Path, **flags: bool) -> ValidationRunResult:
        """pdf --scope pdf-warnings: scan built PDF text for leaked Python ``UserWarning`` lines."""
        import shutil

        from cli.commands._pdf_checks import _pdftotext, default_pdf_path

        t0 = time.time()
        repo_root, quarto_dir, volumes = self._pdf_targets(root, flags)
        if shutil.which("pdftotext") is None:
            return self._result(
                "pdf-warnings", "PDF UserWarning scan", 0,
                [self._missing_tool("pdftotext_missing", "pdftotext",
                                    "Install poppler (brew install poppler), then rerun.")], t0)

        issues: List[ValidationIssue] = []
        checked = 0
        for vol in volumes:
            pdf_path = default_pdf_path(quarto_dir, vol)
            if not pdf_path.is_file():
                issues.append(self._missing_pdf(pdf_path, vol, repo_root))
                continue
            try:
                body = _pdftotext(pdf_path)
            except RuntimeError as exc:
                issues.append(self._checker_error(self._pdf_rel(pdf_path, repo_root), 0,
                                                  "pdf-warnings", exc))
                continue
            checked += 1
            for line_num, line in enumerate(body.splitlines(), 1):
                if "UserWarning" in line:
                    issues.append(ValidationIssue(
                        file=self._pdf_rel(pdf_path, repo_root),
                        line=line_num,
                        code="pdf_userwarning",
                        message=f"UserWarning text found in {vol} PDF output (line = pdftotext line)",
                        severity="warning",
                        context=line.strip()[:200],
                        suggestion="Find the LEGO cell that emits the warning and fix or silence it at "
                                   "the source; ./binder/binder check code --scope exec runs the cells.",
                    ))

        return self._result("pdf-warnings", f"PDF UserWarning scan ({', '.join(volumes)})",
                            checked, issues, t0)

    # ------------------------------------------------------------------
    # Check 6: rendered {python} leak check  (code group, default=False)
    # ------------------------------------------------------------------
    #
    # Post-render: scan all HTML files in _build/html-audit/ for literal
    # {python} text that escaped Quarto inline-expression evaluation.
    # Excludes {python} inside <code> tags (legitimate code listings).

    _RENDERED_PYTHON_LEAK = re.compile(r"\{python\}")
    # Match {python} inside <code>...</code> — these are legitimate.
    _CODE_TAG_PYTHON = re.compile(r"<code[^>]*>.*?\{python\}.*?</code>", re.DOTALL)

    def _missing_html_audit(self, html_root: Path, repo_root: Path) -> ValidationIssue:
        """Issue for a rendered-HTML scope whose cached html-audit build is absent."""
        rel = self._pdf_rel(html_root, repo_root)
        return ValidationIssue(
            file=rel,
            line=0,
            code="html_audit_missing",
            message=f"No cached HTML build at {rel}; this scope reads rendered HTML, so nothing was checked.",
            severity="error",
            suggestion="Populate the cache first: binder/tools/audit/fmt/render_html.sh",
        )

    def _run_rendered_python_leak(self, root: Path) -> ValidationRunResult:
        """Scan built HTML for literal {python} that leaked through Quarto."""
        t0 = time.time()
        repo_root = Path(__file__).resolve().parents[3]
        html_audit_dir = repo_root  / "books" / "_build" / "html-audit"
        issues: List[ValidationIssue] = []

        if not html_audit_dir.is_dir():
            return self._result("rendered-python-leak", "Literal {python} leak scan", 0,
                                [self._missing_html_audit(html_audit_dir, repo_root)], t0)

        html_files = sorted(html_audit_dir.rglob("*.html"))
        for html_file in html_files:
            try:
                content = html_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            # Blank {python} inside <code> tags (legitimate) without shifting
            # offsets, so line numbers still index into the file.
            cleaned = self._CODE_TAG_PYTHON.sub(
                lambda c: re.sub(r"[^\n]", " ", c.group(0)), content)

            for m in self._RENDERED_PYTHON_LEAK.finditer(cleaned):
                line_num = cleaned.count("\n", 0, m.start()) + 1
                start_ctx = max(0, m.start() - 40)
                end_ctx = min(len(cleaned), m.end() + 40)
                context = cleaned[start_ctx:end_ctx].replace("\n", " ").strip()[:120]
                issues.append(ValidationIssue(
                    file=str(html_file.relative_to(repo_root)),
                    line=line_num,
                    code="rendered_python_leak",
                    message=(
                        "Literal {python} found in rendered HTML — "
                        "Quarto failed to evaluate an inline expression"
                    ),
                    severity="error",
                    context=context,
                ))

        return ValidationRunResult(
            name="rendered-python-leak",
            description=f"Literal {{python}} leak scan ({len(html_files)} HTML files)",
            files_checked=len(html_files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )
