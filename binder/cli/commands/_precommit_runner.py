"""Single-process batched pre-commit validator orchestrator for Binder.

Provides:
  - ``CorpusCache``: per-run shared in-memory cache of discovered QMD lists,
    file text, parsed bibliography keys, and ``notation_strict.Registry``.
  - ``StagedPartition``: partitions staged file paths into exact file classes
    and escalation triggers (matching the Wave A ``books/config/binder/`` and
    ``books/vol2/15_sustainable_ai/data/`` canonical paths).
  - ``ScopeSpec`` & ``SCOPE_SPECS``: exhaustive classification of every active
    ``default=True`` scope in ``ValidateCommand.GROUPS`` plus the two opt-in
    pre-commit scopes (``figures:print-scale`` and ``figures:explore-bindings``).
  - ``PreCommitRunner``: routes each scope with exact ``FILE_LOCAL``,
    ``VOLUME_LOCAL``, or ``CORPUS_GLOBAL`` locality and escalation rules inside
    a single Python process.
"""

from __future__ import annotations

import copy
import os
import re
import subprocess
from argparse import Namespace
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

try:
    from ..core.project_config import DEFAULT_RULE_FILES
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.project_config import DEFAULT_RULE_FILES
    except ImportError:
        from binder.cli.core.project_config import DEFAULT_RULE_FILES

try:
    from ..core.qmd import GENERATED_DIRS, iter_qmd_files
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.qmd import GENERATED_DIRS, iter_qmd_files
    except ImportError:
        from binder.cli.core.qmd import GENERATED_DIRS, iter_qmd_files

try:
    from ._validation_targets import is_chapter_qmd
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from commands._validation_targets import is_chapter_qmd
    except ImportError:
        try:
            from cli.commands._validation_targets import is_chapter_qmd
        except ImportError:
            from binder.cli.commands._validation_targets import is_chapter_qmd


VOLUME_NAMES: tuple[str, ...] = ("vol1", "vol2", "vol3", "vol4")
_VOLUME_SET = frozenset(VOLUME_NAMES)
_VOL12_SET = frozenset({"vol1", "vol2"})
_RASTER_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
_DATASET_EXTS = frozenset({".csv", ".tsv", ".parquet", ".feather", ".npy", ".npz", ".pkl", ".xlsx"})
_KNOWN_RULE_FILES = frozenset(DEFAULT_RULE_FILES)
_NON_READER_JSON_NAMES = frozenset({"datapackage.json", "epoch_sustainability_manifest.json"})
_VOL_RE = re.compile(r"^vol[1-4]$")


class Locality(str, Enum):
    """Execution locality tier for a validator scope."""

    FILE_LOCAL = "FILE_LOCAL"
    VOLUME_LOCAL = "VOLUME_LOCAL"
    CORPUS_GLOBAL = "CORPUS_GLOBAL"
    SPECIALIZED_HOOK = "SPECIALIZED_HOOK"


@dataclass
class CorpusCache:
    """Per-run in-memory cache shared across all scopes in one pre-commit run."""

    repo_root: Path
    book_dir: Path
    chapter_qmds_all: list[Path] | None = None
    chapter_qmds_by_vol: dict[str, list[Path]] = field(default_factory=dict)
    all_qmds_by_vol: dict[str, list[Path]] = field(default_factory=dict)
    quiz_jsons_by_vol: dict[str, list[Path]] = field(default_factory=dict)
    text_by_path: dict[Path, str] = field(default_factory=dict)
    lines_by_path: dict[Path, list[str]] = field(default_factory=dict)
    notation_registry: Any | None = None
    mlsysim_notation_loaded: bool = False
    bib_keys_by_path: dict[Path, set[str]] = field(default_factory=dict)
    captions_baseline: dict[str, dict[str, int]] | None = None

    def read_text(self, path: Path) -> str:
        """Read UTF-8 text from *path* once and cache by resolved path."""
        try:
            key = path.resolve()
        except OSError:
            key = path
        cached = self.text_by_path.get(key)
        if cached is not None:
            return cached
        text = path.read_text(encoding="utf-8")
        self.text_by_path[key] = text
        return text

    def read_lines(self, path: Path) -> list[str]:
        """Return cached splitlines for *path*."""
        try:
            key = path.resolve()
        except OSError:
            key = path
        cached = self.lines_by_path.get(key)
        if cached is not None:
            return cached
        lines = self.read_text(path).splitlines()
        self.lines_by_path[key] = lines
        return lines

    def get_chapter_qmds_all(self) -> list[Path]:
        """Return all chapter QMD files under ``book_dir`` (computed lazily once)."""
        if self.chapter_qmds_all is None:
            self.chapter_qmds_all = [
                p for p in iter_qmd_files(self.book_dir) if is_chapter_qmd(p)
            ]
        return list(self.chapter_qmds_all)

    def get_chapter_qmds_for_volume(self, vol: str) -> list[Path]:
        """Return chapter QMD files for a single volume ``vol1``..``vol4``."""
        cached = self.chapter_qmds_by_vol.get(vol)
        if cached is None:
            vol_dir = self.book_dir / vol
            cached = (
                [p for p in iter_qmd_files(vol_dir) if is_chapter_qmd(p)]
                if vol_dir.is_dir()
                else []
            )
            self.chapter_qmds_by_vol[vol] = cached
        return list(cached)

    def get_all_qmds_for_volume(self, vol: str) -> list[Path]:
        """Return all QMD files (unfiltered by ``is_chapter_qmd``) for one volume."""
        cached = self.all_qmds_by_vol.get(vol)
        if cached is None:
            vol_dir = self.book_dir / vol
            cached = iter_qmd_files(vol_dir) if vol_dir.is_dir() else []
            self.all_qmds_by_vol[vol] = cached
        return list(cached)

    def get_quiz_jsons_for_volume(self, vol: str) -> list[Path]:
        """Return all ``*_quizzes.json`` files for one volume."""
        cached = self.quiz_jsons_by_vol.get(vol)
        if cached is None:
            vol_dir = self.book_dir / vol
            found: list[Path] = []
            if vol_dir.is_dir():
                for dirpath, dirnames, filenames in os.walk(vol_dir):
                    dirnames[:] = [
                        d for d in dirnames
                        if d not in GENERATED_DIRS and not d.endswith("_files")
                    ]
                    for fname in filenames:
                        if fname.endswith("_quizzes.json"):
                            found.append(Path(dirpath) / fname)
                found.sort()
            self.quiz_jsons_by_vol[vol] = found
            cached = found
        return list(cached)


def _volume_of(path: Path, book_dir: Path, repo_root: Path | None = None) -> str | None:
    """Return ``vol1``..``vol4`` only when *path* is anchored under ``books/<vol>``."""
    resolved = path.resolve()
    resolved_book = book_dir.resolve()
    try:
        rel = resolved.relative_to(resolved_book)
    except ValueError:
        rel = None
    if rel is not None:
        if rel.parts and rel.parts[0] in _VOLUME_SET:
            return rel.parts[0]
        if (
            len(rel.parts) >= 2
            and rel.parts[0] == "books"
            and rel.parts[1] in _VOLUME_SET
        ):
            return rel.parts[1]
        return None
    if repo_root is not None:
        try:
            rel_repo = resolved.relative_to(repo_root.resolve())
        except ValueError:
            return None
        if (
            len(rel_repo.parts) >= 2
            and rel_repo.parts[0] == "books"
            and rel_repo.parts[1] in _VOLUME_SET
        ):
            return rel_repo.parts[1]
    return None


def _rel_posix(path: Path, root: Path) -> str:
    """Return POSIX path relative to *root*, or full POSIX path when outside."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _staged_deleted_paths(repo_root: Path) -> tuple[Path, ...]:
    """Return resolved paths staged for git deletion under *repo_root*, or ()."""
    if not (repo_root / ".git").exists():
        return ()
    try:
        proc = subprocess.run(
            ["git", "diff", "--cached", "--diff-filter=D", "--name-only", "-z"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    if proc.returncode != 0 or not proc.stdout:
        return ()
    paths = [
        (repo_root / entry).resolve()
        for entry in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if entry
    ]
    return tuple(dict.fromkeys(paths))


def _expand_input_paths(
    repo_root: Path,
    raw_files: Sequence[str | Path],
    *,
    staged_deleted: set[Path] | None = None,
) -> list[Path]:
    """Resolve input files/directories into deduplicated existing file Paths.

    Raises ``ValueError`` if any explicit path does not exist on disk and is not
    a staged git deletion.
    """
    deleted_set = staged_deleted or set()
    resolved_files: list[Path] = []
    for raw in raw_files:
        p = Path(raw)
        if p.is_absolute():
            cand = p.resolve()
            if not cand.exists():
                if cand in deleted_set:
                    continue
                raise ValueError(f"Path not found: {raw}")
            p = cand
        else:
            cand_repo = (repo_root / p).resolve()
            cand_cwd = (Path.cwd() / p).resolve()
            if cand_repo.exists():
                p = cand_repo
            elif cand_cwd.exists():
                p = cand_cwd
            else:
                if cand_repo in deleted_set or cand_cwd in deleted_set:
                    continue
                raise ValueError(f"Path not found: {raw}")
        if p.is_file():
            resolved_files.append(p)
        elif p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = [
                    d for d in dirnames
                    if d not in GENERATED_DIRS and not d.endswith("_files")
                ]
                for fname in sorted(filenames):
                    resolved_files.append((Path(dirpath) / fname).resolve())
    return list(dict.fromkeys(resolved_files))


@dataclass(frozen=True)
class StagedPartition:
    """Partitioned view of staged inputs and escalation flags for pre-commit routing."""

    full_corpus: bool
    all_paths: tuple[Path, ...]
    chapter_qmds: tuple[Path, ...]
    raw_book_qmds: tuple[Path, ...]
    vol14_qmds: tuple[Path, ...]
    vol12_qmds: tuple[Path, ...]
    vol4_qmds: tuple[Path, ...]
    notation_qmds: tuple[Path, ...]
    concept_ymls: tuple[Path, ...]
    quiz_jsons: tuple[Path, ...]
    book_jsons: tuple[Path, ...]
    raster_images: tuple[Path, ...]
    svg_files: tuple[Path, ...]
    dataset_files: tuple[Path, ...]
    datapackage_or_manifest: bool
    figure_data_provenance_checker_changed: bool
    captions_baseline_changed: bool
    notation_baseline_changed: bool
    accepted_fps_changed: bool
    accepted_fps_notation_changed: bool
    scaffold_baseline_changed: bool
    lego_units_baseline_changed: bool
    registry_manifest_changed: bool
    currency_checker_changed: bool
    explore_runtime_changed: bool
    touched_volumes: tuple[str, ...]
    notation_qmd_volumes: tuple[str, ...]
    binder_yaml_changed: bool = False
    abbreviations_rule_changed: bool = False
    concept_terms_rule_changed: bool = False
    heading_rules_changed: bool = False
    footnote_caps_allowlist_changed: bool = False
    unit_token_allowlist_changed: bool = False
    mitpress_terms_rule_changed: bool = False
    index_allowlist_changed: bool = False
    spelling_prose_allowlist_changed: bool = False
    spelling_tikz_allowlist_changed: bool = False
    bib_terms_rule_changed: bool = False
    rules_changed: bool = False
    custom_numbered_blocks_changed: bool = False
    deleted_book_paths: tuple[Path, ...] = ()
    has_deleted_book_files: bool = False
    deleted_image_files: bool = False

    @classmethod
    def from_inputs(
        cls,
        repo_root: Path,
        book_dir: Path,
        raw_files: Sequence[str | Path],
        *,
        force_full: bool = False,
        staged_deleted: Sequence[Path] | None = None,
    ) -> "StagedPartition":
        """Partition raw CLI paths into typed buckets and escalation booleans."""
        resolved_repo = repo_root.resolve()
        resolved_book = book_dir.resolve()
        if staged_deleted is not None:
            deleted_all = tuple(dict.fromkeys(Path(p).resolve() for p in staged_deleted))
        elif not force_full and raw_files:
            deleted_all = _staged_deleted_paths(resolved_repo)
        else:
            deleted_all = ()
        deleted_set = set(deleted_all)

        expanded = (
            _expand_input_paths(resolved_repo, raw_files, staged_deleted=deleted_set)
            if raw_files
            else []
        )
        full_corpus = bool(force_full or not raw_files)

        chapter_qmds: list[Path] = []
        raw_book_qmds: list[Path] = []
        vol14_qmds: list[Path] = []
        vol12_qmds: list[Path] = []
        vol4_qmds: list[Path] = []
        notation_qmds: list[Path] = []
        concept_ymls: list[Path] = []
        quiz_jsons: list[Path] = []
        book_jsons: list[Path] = []
        raster_images: list[Path] = []
        svg_files: list[Path] = []
        dataset_files: list[Path] = []

        touched_vols: set[str] = set()
        notation_vols: set[str] = set()

        datapackage_or_manifest = False
        figure_data_provenance_checker_changed = False
        captions_baseline_changed = False
        notation_baseline_changed = False
        accepted_fps_changed = False
        accepted_fps_notation_changed = False
        scaffold_baseline_changed = False
        lego_units_baseline_changed = False
        registry_manifest_changed = False
        currency_checker_changed = False
        explore_runtime_changed = False
        binder_yaml_changed = False
        abbreviations_rule_changed = False
        concept_terms_rule_changed = False
        heading_rules_changed = False
        footnote_caps_allowlist_changed = False
        unit_token_allowlist_changed = False
        mitpress_terms_rule_changed = False
        index_allowlist_changed = False
        spelling_prose_allowlist_changed = False
        spelling_tikz_allowlist_changed = False
        bib_terms_rule_changed = False
        rules_changed = False
        custom_numbered_blocks_changed = False

        deleted_book_paths = tuple(
            p for p in deleted_all if resolved_book in p.parents
        )
        has_deleted_book_files = bool(deleted_book_paths)
        deleted_image_files = False
        if has_deleted_book_files:
            datapackage_or_manifest = True
            for del_p in deleted_book_paths:
                del_vol = _volume_of(del_p, resolved_book, resolved_repo)
                if del_vol in _VOLUME_SET:
                    touched_vols.add(del_vol)
                if del_p.suffix.lower() in _RASTER_EXTS or del_p.suffix.lower() == ".svg":
                    deleted_image_files = True

        for path in expanded:
            rel_repo = _rel_posix(path, resolved_repo)
            in_books = path == resolved_book or resolved_book in path.parents
            rel_book = _rel_posix(path, resolved_book) if in_books else ""
            suffix = path.suffix.lower()
            vol = _volume_of(path, resolved_book, resolved_repo) if in_books else None

            # Escalation triggers (canonical books/config/binder/ and books/ paths)
            if rel_repo == "books/config/binder/binder.yaml" or rel_book == "config/binder/binder.yaml":
                binder_yaml_changed = True
                full_corpus = True
            if (
                rel_repo == "books/config/binder/rules/abbreviations.yaml"
                or rel_book == "config/binder/rules/abbreviations.yaml"
            ):
                abbreviations_rule_changed = True
            if (
                rel_repo == "books/config/binder/rules/concept_terms.yaml"
                or rel_book == "config/binder/rules/concept_terms.yaml"
            ):
                concept_terms_rule_changed = True
            if (
                rel_repo == "books/config/binder/rules/heading_rules.yaml"
                or rel_book == "config/binder/rules/heading_rules.yaml"
            ):
                heading_rules_changed = True
            if (
                rel_repo == "books/config/binder/rules/footnote_caps_allowlist.txt"
                or rel_book == "config/binder/rules/footnote_caps_allowlist.txt"
            ):
                footnote_caps_allowlist_changed = True
            if (
                rel_repo == "books/config/binder/rules/unit_token_allowlist.txt"
                or rel_book == "config/binder/rules/unit_token_allowlist.txt"
            ):
                unit_token_allowlist_changed = True
            if (
                rel_repo == "books/config/binder/rules/mitpress_terms.yaml"
                or rel_book == "config/binder/rules/mitpress_terms.yaml"
            ):
                mitpress_terms_rule_changed = True
            if (
                rel_repo == "books/config/binder/rules/index_allowlist.yaml"
                or rel_book == "config/binder/rules/index_allowlist.yaml"
            ):
                index_allowlist_changed = True
            if (
                rel_repo == "books/config/binder/rules/spelling_prose_allowlist.txt"
                or rel_book == "config/binder/rules/spelling_prose_allowlist.txt"
            ):
                spelling_prose_allowlist_changed = True
            if (
                rel_repo == "books/config/binder/rules/spelling_tikz_allowlist.txt"
                or rel_book == "config/binder/rules/spelling_tikz_allowlist.txt"
            ):
                spelling_tikz_allowlist_changed = True
            if (
                rel_repo == "books/config/binder/rules/bib_terms.yaml"
                or rel_book == "config/binder/rules/bib_terms.yaml"
            ):
                bib_terms_rule_changed = True
            if (
                rel_repo.startswith("books/config/binder/rules/")
                or rel_book.startswith("config/binder/rules/")
            ):
                rules_changed = True
                # Fail-safe escalation: any unrecognized rule file under
                # books/config/binder/rules/ escalates to full_corpus so newly
                # added rule files never silently bypass pre-commit checks.
                rule_name = path.name
                if rule_name not in _KNOWN_RULE_FILES:
                    full_corpus = True
            if (
                rel_repo == "books/config/shared/base/custom-numbered-blocks.yml"
                or rel_book == "config/shared/base/custom-numbered-blocks.yml"
            ):
                custom_numbered_blocks_changed = True
            if rel_repo in (
                "books/datapackage.json",
                "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json",
                "binder/cli/checks/figure_data_provenance.py",
            ) or rel_book in (
                "datapackage.json",
                "vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json",
            ):
                datapackage_or_manifest = True
            if rel_repo == "binder/cli/checks/figure_data_provenance.py":
                figure_data_provenance_checker_changed = True
            if (
                rel_repo == "books/config/binder/baselines/captions_baseline.json"
                or rel_book == "config/binder/baselines/captions_baseline.json"
            ):
                captions_baseline_changed = True
            if (
                rel_repo == "books/config/binder/baselines/notation_strict_baseline.json"
                or rel_book == "config/binder/baselines/notation_strict_baseline.json"
            ):
                notation_baseline_changed = True
            if (
                rel_repo == "books/config/binder/baselines/accepted_fps.json"
                or rel_book == "config/binder/baselines/accepted_fps.json"
            ):
                accepted_fps_changed = True
            if (
                rel_repo == "books/config/binder/baselines/accepted_fps_notation.json"
                or rel_book == "config/binder/baselines/accepted_fps_notation.json"
            ):
                accepted_fps_notation_changed = True
            if (
                rel_repo == "books/config/binder/baselines/scaffold_citation_baseline.json"
                or rel_book == "config/binder/baselines/scaffold_citation_baseline.json"
            ):
                scaffold_baseline_changed = True
            if (
                rel_repo == "books/config/binder/baselines/lego_units_baseline.json"
                or rel_book == "config/binder/baselines/lego_units_baseline.json"
            ):
                lego_units_baseline_changed = True
            if (
                rel_repo == "books/config/binder/baselines/registry_migration_manifest.json"
                or rel_book == "config/binder/baselines/registry_migration_manifest.json"
            ):
                registry_manifest_changed = True
            if rel_repo == "binder/cli/checks/currency_style.py":
                currency_checker_changed = True
            if (
                rel_repo.startswith("books/_extensions/mlsysbook-ext/figure-explore/")
                or rel_book.startswith("_extensions/mlsysbook-ext/figure-explore/")
                or rel_repo in (
                    "binder/tools/scripts/compile_figure_explore.py",
                    "binder/tests/test_figure_explore_compiler.py",
                )
            ):
                explore_runtime_changed = True

            if not in_books:
                continue

            if suffix == ".qmd":
                raw_book_qmds.append(path)
                if is_chapter_qmd(path):
                    chapter_qmds.append(path)
                if vol in _VOLUME_SET:
                    touched_vols.add(vol)
                    vol14_qmds.append(path)
                if vol in _VOL12_SET:
                    vol12_qmds.append(path)
                if vol == "vol4":
                    vol4_qmds.append(path)
                if rel_book.endswith("frontmatter/notation.qmd"):
                    notation_qmds.append(path)
                    if vol in _VOLUME_SET:
                        notation_vols.add(vol)
            elif path.name.endswith("_concepts.yml") or path.name.endswith("_concepts.yaml"):
                concept_ymls.append(path)
                if vol in _VOLUME_SET:
                    touched_vols.add(vol)
            elif path.name.endswith("_quizzes.json"):
                quiz_jsons.append(path)
                if vol in _VOLUME_SET:
                    touched_vols.add(vol)
            elif suffix == ".json":
                # Exclude machine-readable manifests and books/config/ files
                if (
                    path.name not in _NON_READER_JSON_NAMES
                    and not rel_book.startswith("config/")
                    and not rel_book.startswith("_extensions/")
                ):
                    book_jsons.append(path)
            elif suffix in _RASTER_EXTS:
                raster_images.append(path)
            elif suffix == ".svg":
                svg_files.append(path)
            elif suffix in _DATASET_EXTS:
                dataset_files.append(path)

        return cls(
            full_corpus=full_corpus,
            all_paths=tuple(expanded),
            chapter_qmds=tuple(chapter_qmds),
            raw_book_qmds=tuple(raw_book_qmds),
            vol14_qmds=tuple(vol14_qmds),
            vol12_qmds=tuple(vol12_qmds),
            vol4_qmds=tuple(vol4_qmds),
            notation_qmds=tuple(notation_qmds),
            concept_ymls=tuple(concept_ymls),
            quiz_jsons=tuple(quiz_jsons),
            book_jsons=tuple(book_jsons),
            raster_images=tuple(raster_images),
            svg_files=tuple(svg_files),
            dataset_files=tuple(dataset_files),
            datapackage_or_manifest=datapackage_or_manifest,
            figure_data_provenance_checker_changed=figure_data_provenance_checker_changed,
            captions_baseline_changed=captions_baseline_changed,
            notation_baseline_changed=notation_baseline_changed,
            accepted_fps_changed=accepted_fps_changed,
            accepted_fps_notation_changed=accepted_fps_notation_changed,
            scaffold_baseline_changed=scaffold_baseline_changed,
            lego_units_baseline_changed=lego_units_baseline_changed,
            registry_manifest_changed=registry_manifest_changed,
            currency_checker_changed=currency_checker_changed,
            explore_runtime_changed=explore_runtime_changed,
            touched_volumes=tuple(sorted(touched_vols)),
            notation_qmd_volumes=tuple(sorted(notation_vols)),
            binder_yaml_changed=binder_yaml_changed,
            abbreviations_rule_changed=abbreviations_rule_changed,
            concept_terms_rule_changed=concept_terms_rule_changed,
            heading_rules_changed=heading_rules_changed,
            footnote_caps_allowlist_changed=footnote_caps_allowlist_changed,
            unit_token_allowlist_changed=unit_token_allowlist_changed,
            mitpress_terms_rule_changed=mitpress_terms_rule_changed,
            index_allowlist_changed=index_allowlist_changed,
            spelling_prose_allowlist_changed=spelling_prose_allowlist_changed,
            spelling_tikz_allowlist_changed=spelling_tikz_allowlist_changed,
            bib_terms_rule_changed=bib_terms_rule_changed,
            rules_changed=rules_changed,
            custom_numbered_blocks_changed=custom_numbered_blocks_changed,
            deleted_book_paths=deleted_book_paths,
            has_deleted_book_files=has_deleted_book_files,
            deleted_image_files=deleted_image_files,
        )


@dataclass(frozen=True)
class ScopeSpec:
    """Declarative routing specification for one ``(group, scope)`` pair."""

    group: str
    scope: str
    locality: Locality
    target_kind: str = "chapter_qmds"
    escalate_on: str | tuple[str, ...] | None = None
    opt_in_precommit: bool = False
    notes: str = ""


# Execution order mirrors `.pre-commit-config.yaml`: structural checks first,
# content/markup/code checks middle, prose/style/notation/index last.
EXECUTION_GROUP_ORDER: tuple[str, ...] = (
    "headers",
    "structure",
    "labels",
    "refs",
    "footnotes",
    "figures",
    "images",
    "tables",
    "listings",
    "markup",
    "code",
    "prose",
    "punctuation",
    "numbers",
    "math",
    "notation",
    "index",
    "sources",
    "registry",
    "units",
)


def _spec(
    group: str,
    scope: str,
    locality: Locality,
    target_kind: str = "chapter_qmds",
    *,
    escalate_on: str | tuple[str, ...] | None = None,
    opt_in_precommit: bool = False,
    notes: str = "",
) -> tuple[tuple[str, str], ScopeSpec]:
    return (
        (group, scope),
        ScopeSpec(
            group=group,
            scope=scope,
            locality=locality,
            target_kind=target_kind,
            escalate_on=escalate_on,
            opt_in_precommit=opt_in_precommit,
            notes=notes,
        ),
    )


# Exhaustive registry covering every active default=True scope in
# ValidateCommand.GROUPS plus the opt-in pre-commit scopes
# (figures:print-scale, figures:explore-bindings).
SCOPE_SPECS: dict[tuple[str, str], ScopeSpec] = dict(
    [
        # ---- SPECIALIZED_HOOK (kept in dedicated hooks / post-build) ----
        _spec("cli", "contract", Locality.SPECIALIZED_HOOK, "none"),
        _spec("cli", "volume-entrypoints", Locality.SPECIALIZED_HOOK, "none"),
        _spec("cli", "binder-canonical", Locality.SPECIALIZED_HOOK, "none"),
        _spec("cli", "boundary", Locality.SPECIALIZED_HOOK, "none"),
        _spec("bib", "hygiene", Locality.SPECIALIZED_HOOK, "none"),
        _spec("bib", "style", Locality.SPECIALIZED_HOOK, "none"),
        _spec("bib", "integrity", Locality.SPECIALIZED_HOOK, "none"),
        _spec("bib", "key-year", Locality.SPECIALIZED_HOOK, "none"),
        _spec("bib", "duplicate-keys", Locality.SPECIALIZED_HOOK, "none"),
        _spec("json", "syntax", Locality.SPECIALIZED_HOOK, "none"),
        _spec("images", "formats", Locality.SPECIALIZED_HOOK, "none"),
        _spec("images", "svg-xml", Locality.SPECIALIZED_HOOK, "none"),
        _spec("units", "physics", Locality.SPECIALIZED_HOOK, "none"),
        _spec("epub", "hygiene", Locality.SPECIALIZED_HOOK, "none"),
        _spec("pdf", "verify", Locality.SPECIALIZED_HOOK, "none"),
        _spec("pdf", "numbering", Locality.SPECIALIZED_HOOK, "none"),
        _spec("pdf", "table-spacing", Locality.SPECIALIZED_HOOK, "none"),
        _spec("registry", "tests", Locality.SPECIALIZED_HOOK, "none"),
        _spec("registry", "appendix", Locality.SPECIALIZED_HOOK, "none"),
        _spec("registry", "anchors", Locality.SPECIALIZED_HOOK, "none"),

        # ---- headers (3 scopes) ----
        _spec(
            "headers",
            "case",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="heading_rules_changed",
        ),
        _spec("headers", "blank-before", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("headers", "unnumbered-target", Locality.CORPUS_GLOBAL, "chapter_qmds"),

        # ---- structure (9 scopes) ----
        _spec("structure", "concept-maps", Locality.VOLUME_LOCAL, "concept_maps"),
        _spec("structure", "heading-levels", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("structure", "h2-landings", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("structure", "number-offset", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "structure",
            "pdf-entry-numbering",
            Locality.FILE_LOCAL,
            "raw_book_qmds",
            notes="Unfiltered raw_book_qmds so index-volN.qmd & volN/index.qmd are checked",
        ),
        _spec("structure", "parts", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("structure", "purpose-unnumbered", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("structure", "purpose-stack", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("structure", "appendix-opening", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- labels (3 scopes) ----
        _spec("labels", "duplicates", Locality.CORPUS_GLOBAL, "chapter_qmds"),
        _spec("labels", "orphans", Locality.CORPUS_GLOBAL, "chapter_qmds"),
        _spec("labels", "fig-div-comment", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- refs (17 scopes) ----
        _spec("refs", "python-syntax", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "cross-refs", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "citations", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "refs",
            "scaffold-citations",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="scaffold_baseline_changed",
        ),
        _spec("refs", "duplicate-year", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "duplicate-key", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "manual-bracket", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "principles", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "inline", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "capitalized", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "xref-case", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "callout-ref-noun", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "margin-pointers", Locality.VOLUME_LOCAL, "raw_book_qmds"),
        _spec(
            "refs",
            "callout-ref-form",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="custom_numbered_blocks_changed",
        ),
        _spec("refs", "redundant-xref-prefix", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "unlinked-prose-refs", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("refs", "cross-volume-epub-refs", Locality.CORPUS_GLOBAL, "chapter_qmds"),

        # ---- footnotes (8 scopes) ----
        _spec("footnotes", "placement", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("footnotes", "integrity", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "footnotes",
            "capitalization",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="footnote_caps_allowlist_changed",
        ),
        _spec("footnotes", "slug-taxonomy", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("footnotes", "silence-rule", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("footnotes", "physical-units", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("footnotes", "sentence-count", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("footnotes", "lead-in-capitalization", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- figures (11 scopes: 9 default + 2 opt-in pre-commit) ----
        _spec("figures", "captions", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "figures",
            "explore-bindings",
            Locality.FILE_LOCAL,
            "vol14_qmds_target_files",
            escalate_on="explore_runtime_changed",
            opt_in_precommit=True,
        ),
        _spec("figures", "caption-heads", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("figures", "div-syntax", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "figures",
            "label-required",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="captions_baseline_changed",
        ),
        _spec(
            "figures",
            "margin-caption-required",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="captions_baseline_changed",
        ),
        _spec(
            "figures",
            "files",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="deleted_image_files",
        ),
        _spec("figures", "alt-text-style", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "figures",
            "print-scale",
            Locality.FILE_LOCAL,
            "vol14_qmds_ns_files",
            opt_in_precommit=True,
        ),
        _spec(
            "figures",
            "data-provenance",
            Locality.FILE_LOCAL,
            "data_provenance_ns_files",
            escalate_on=("datapackage_or_manifest", "has_deleted_book_files"),
        ),
        _spec(
            "figures",
            "cell-provenance",
            Locality.FILE_LOCAL,
            "raw_book_qmds_ns_files",
            escalate_on="figure_data_provenance_checker_changed",
        ),

        # ---- images (2 consolidated QMD scopes; formats + svg-xml in book-check-images) ----
        _spec("images", "external", Locality.FILE_LOCAL, "raw_book_qmds"),
        _spec(
            "images",
            "missing",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="deleted_image_files",
        ),

        # ---- tables (7 scopes) ----
        _spec("tables", "grid-tables", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("tables", "content", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "tables",
            "caption-required",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="captions_baseline_changed",
        ),
        _spec("tables", "caption-position", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("tables", "caption-orphan", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("tables", "caption-detached", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("tables", "colwidths-sum", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- listings (1 scope) ----
        _spec(
            "listings",
            "caption-required",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="captions_baseline_changed",
        ),

        # ---- markup (11 scopes) ----
        _spec("markup", "patterns", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("markup", "prose-leaks", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("markup", "list-spacing", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("markup", "div-fences", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "markup",
            "callouts",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="custom_numbered_blocks_changed",
        ),
        _spec("markup", "callout-title-hygiene", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "markup",
            "callout-title-case",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="heading_rules_changed",
        ),
        _spec("markup", "unclosed-html-comments", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("markup", "cross-chapter-callout-ref", Locality.CORPUS_GLOBAL, "chapter_qmds"),
        _spec("markup", "raw-tex-inline-value", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("markup", "dropcaps", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- code (8 scopes) ----
        _spec("code", "exec", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("code", "inline-order", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("code", "python-echo", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("code", "str-latex-leak", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("code", "lego-dead-code", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("code", "lego-prose-literals", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "code",
            "lego-units",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="lego_units_baseline_changed",
        ),
        _spec("code", "python-dollar-collision", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- prose (16 scopes) ----
        _spec(
            "prose",
            "sentence-start",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="index_allowlist_changed",
        ),
        _spec("prose", "manual-et-al", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "underscore-italics", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "standalone-prose", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "contractions", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "prose",
            "spelling-dict",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="mitpress_terms_rule_changed",
        ),
        _spec("prose", "duplicate-words", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "coined-nouns", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "unblended-prose", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "above-below", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "self-referential-xref", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "acknowledgements", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("prose", "compound-prefix", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "prose",
            "concept-caps",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="concept_terms_rule_changed",
        ),
        _spec(
            "prose",
            "abbreviation-first-use",
            Locality.FILE_LOCAL,
            "vol12_qmds_target_files",
            escalate_on=("accepted_fps_changed", "abbreviations_rule_changed"),
            notes="Filtered to vol1/vol2 for exact parity with audit.scan scope='both'",
        ),
        _spec("prose", "latin-abbrevs", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- punctuation (4 scopes) ----
        _spec("punctuation", "vs-period", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("punctuation", "eg-ie-comma", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("punctuation", "hyphen-range", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("punctuation", "quotes", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- numbers (8 scopes) ----
        _spec(
            "numbers",
            "unit-spacing",
            Locality.FILE_LOCAL,
            "chapter_qmds",
            escalate_on="unit_token_allowlist_changed",
        ),
        _spec("numbers", "binary-units", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("numbers", "percent-spacing", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("numbers", "percent-word-before", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("numbers", "percent-in-captions", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("numbers", "percent-in-tables", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("numbers", "percent-in-prose", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "numbers",
            "currency",
            Locality.FILE_LOCAL,
            "currency_files",
            escalate_on="currency_checker_changed",
        ),

        # ---- math (7 scopes) ----
        _spec("math", "times-spacing", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "times-product-spacing", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "attr-leaks", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "canonical", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "prose-contract", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "suffix-consistency", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("math", "latex-balance", Locality.FILE_LOCAL, "chapter_qmds"),

        # ---- notation (7 scopes) ----
        _spec(
            "notation",
            "consistency",
            Locality.FILE_LOCAL,
            "vol12_qmds_target_files",
            escalate_on="accepted_fps_notation_changed",
            notes="Filtered to vol1/vol2 for exact parity with audit.scan scope='both'",
        ),
        _spec("notation", "registry", Locality.CORPUS_GLOBAL, "notation_qmds"),
        _spec("notation", "coverage", Locality.VOLUME_LOCAL, "raw_book_qmds"),
        _spec("notation", "forms", Locality.FILE_LOCAL, "vol14_chapter_qmds"),
        _spec(
            "notation",
            "strict",
            Locality.FILE_LOCAL,
            "notation_strict_files",
            escalate_on="notation_baseline_changed",
            notes="Escalates to VOLUME_LOCAL when frontmatter/notation.qmd changes",
        ),
        _spec("notation", "collisions", Locality.FILE_LOCAL, "notation_collision_files"),
        _spec("notation", "conventions", Locality.CORPUS_GLOBAL, "notation_conventions_files"),

        # ---- index (6 scopes) ----
        _spec("index", "placement", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec(
            "index",
            "anti-patterns",
            Locality.CORPUS_GLOBAL,
            "chapter_qmds",
            escalate_on="index_allowlist_changed",
        ),
        _spec("index", "tag-placement", Locality.FILE_LOCAL, "chapter_qmds_target_files"),
        _spec("index", "xref-resolves", Locality.VOLUME_LOCAL, "chapter_qmds"),
        _spec("index", "forbidden-contexts", Locality.FILE_LOCAL, "chapter_qmds"),
        _spec("index", "encap-conflicts", Locality.FILE_LOCAL, "chapter_qmds_target_files"),

        # ---- sources (2 scopes) ----
        _spec("sources", "citations", Locality.FILE_LOCAL, "raw_book_qmds_ns_files"),
        _spec("sources", "case-studies", Locality.FILE_LOCAL, "vol4_qmds_ns_files"),

        # ---- registry (1 consolidated scope) ----
        _spec(
            "registry",
            "sources",
            Locality.FILE_LOCAL,
            "raw_book_qmds",
            escalate_on="registry_manifest_changed",
            notes="Scans all raw book QMDs including volN/index.qmd and books/shared/_includes/*.qmd",
        ),

        # ---- units (1 consolidated scope) ----
        _spec("units", "binary-in-output", Locality.FILE_LOCAL, "chapter_qmds"),
    ]
)


def validate_scope_specs(groups: Mapping[str, Sequence[Any]]) -> None:
    """Assert that every ``default=True`` scope in ``ValidateCommand.GROUPS`` is registered."""
    live_all: set[tuple[str, str]] = set()
    live_defaults: set[tuple[str, str]] = set()
    for group_name, scopes in groups.items():
        for sc in scopes:
            key = (group_name, sc.name)
            live_all.add(key)
            if getattr(sc, "default", True):
                live_defaults.add(key)

    missing_defaults = sorted(live_defaults - set(SCOPE_SPECS))
    if missing_defaults:
        joined = ", ".join(f"{g}:{s}" for g, s in missing_defaults)
        raise RuntimeError(
            f"Unregistered default=True scope(s) missing from _precommit_runner.SCOPE_SPECS: {joined}"
        )

    stale_specs = sorted(set(SCOPE_SPECS) - live_all)
    if stale_specs:
        joined = ", ".join(f"{g}:{s}" for g, s in stale_specs)
        raise RuntimeError(
            f"Stale scope(s) in _precommit_runner.SCOPE_SPECS no longer exist in GROUPS: {joined}"
        )


def ordered_consolidated_specs(
    groups: Mapping[str, Sequence[Any]],
    *,
    selected_groups: Optional[set[str]] = None,
    selected_scopes: Optional[set[str]] = None,
) -> list[ScopeSpec]:
    """Return consolidated pre-commit specs in deterministic execution order."""
    validate_scope_specs(groups)
    ordered: list[ScopeSpec] = []
    seen_groups: set[str] = set()

    def _collect_group(group_name: str) -> None:
        if group_name in seen_groups or group_name not in groups:
            return
        seen_groups.add(group_name)
        if selected_groups is not None and group_name not in selected_groups:
            return
        for sc in groups[group_name]:
            spec = SCOPE_SPECS.get((group_name, sc.name))
            if spec is None or spec.locality is Locality.SPECIALIZED_HOOK:
                continue
            if selected_scopes is not None and spec.scope not in selected_scopes:
                continue
            ordered.append(spec)

    for group_name in EXECUTION_GROUP_ORDER:
        _collect_group(group_name)
    for group_name in groups:
        _collect_group(group_name)
    return ordered


def _is_escalated(spec: ScopeSpec, partition: StagedPartition) -> bool:
    if partition.full_corpus:
        return True
    if not spec.escalate_on:
        return False
    if isinstance(spec.escalate_on, tuple):
        return any(getattr(partition, flag, False) for flag in spec.escalate_on)
    return bool(getattr(partition, spec.escalate_on, False))


def _should_run_corpus_global(spec: ScopeSpec, partition: StagedPartition) -> bool:
    if partition.full_corpus or partition.has_deleted_book_files or _is_escalated(spec, partition):
        return True
    kind = spec.target_kind
    if kind == "chapter_qmds":
        return bool(partition.chapter_qmds)
    if kind == "notation_qmds":
        return bool(partition.notation_qmds)
    if kind == "notation_conventions_files":
        return bool(partition.raw_book_qmds or partition.quiz_jsons)
    return True


def _should_run_volume_local(spec: ScopeSpec, partition: StagedPartition) -> bool:
    if partition.full_corpus or partition.has_deleted_book_files:
        return True
    if not partition.touched_volumes:
        return False
    kind = spec.target_kind
    if kind == "concept_maps":
        return bool(partition.raw_book_qmds or partition.concept_ymls)
    if kind == "raw_book_qmds":
        return bool(partition.raw_book_qmds)
    if kind == "chapter_qmds":
        return bool(partition.chapter_qmds)
    return True


def _merge_results(results: Sequence[Any]) -> Any:
    """Merge multi-volume ValidationRunResults for one scope into a single result."""
    if len(results) == 1:
        return results[0]
    first = results[0]
    merged_issues = []
    for res in results:
        merged_issues.extend(res.issues)
    merged = copy.copy(first)
    merged.files_checked = sum(res.files_checked for res in results)
    merged.issues = merged_issues
    merged.elapsed_ms = sum(res.elapsed_ms for res in results)
    return merged


class PreCommitRunner:
    """Execute all consolidated book validators in one process with shared caching."""

    def __init__(self, validate_cmd: Any) -> None:
        self.cmd = validate_cmd
        self.repo_root = validate_cmd.config_manager.root_dir.resolve()
        self.book_dir = validate_cmd.config_manager.book_dir.resolve()

    def run(
        self,
        ns: Namespace,
        raw_files: Sequence[str | Path],
        *,
        force_full: bool = False,
        selected_groups: Optional[Iterable[str]] = None,
        selected_scopes: Optional[Iterable[str]] = None,
    ) -> list[Any]:
        """Run all applicable consolidated scopes and return ``ValidationRunResult`` list."""
        group_filter = set(selected_groups) if selected_groups else None
        scope_filter = set(selected_scopes) if selected_scopes else None

        if group_filter is not None:
            unknown = sorted(group_filter - set(self.cmd.GROUPS))
            if unknown:
                raise ValueError(
                    f"Unknown check group(s): {', '.join(unknown)}. "
                    f"Valid groups: {', '.join(sorted(self.cmd.GROUPS))}"
                )

        specs = ordered_consolidated_specs(
            self.cmd.GROUPS,
            selected_groups=group_filter,
            selected_scopes=scope_filter,
        )

        partition = StagedPartition.from_inputs(
            self.repo_root,
            self.book_dir,
            raw_files,
            force_full=force_full,
        )
        cache = CorpusCache(repo_root=self.repo_root, book_dir=self.book_dir)

        runs: list[Any] = []
        self.cmd._reset_run_caches(active=True)
        self.cmd._corpus_cache = cache
        # Unify ValidateCommand's text cache with CorpusCache.text_by_path so every
        # runner and helper module shares a single read-once backing dictionary.
        self.cmd._text_cache = cache.text_by_path
        try:
            for spec in specs:
                runs.extend(self._dispatch_spec(spec, partition, cache, ns))
        finally:
            self.cmd._batch_qmd_files = None
            self.cmd._target_files = None
            self.cmd._concept_maps_validate_taxonomy = True
            self.cmd._corpus_cache = None
            self.cmd._reset_run_caches(active=False)
        return runs

    def _clone_ns(self, ns: Namespace, *, files: Sequence[str]) -> Namespace:
        cloned = copy.copy(ns)
        cloned.files = list(files)
        return cloned

    def _run_one(
        self,
        spec: ScopeSpec,
        root: Path,
        ns: Namespace,
        *,
        batch_qmds: Optional[list[Path]] = None,
        target_files: Optional[list[Path]] = None,
        concept_maps_validate_taxonomy: bool = True,
    ) -> list[Any]:
        self.cmd._batch_qmd_files = batch_qmds
        self.cmd._target_files = target_files
        self.cmd._concept_maps_validate_taxonomy = concept_maps_validate_taxonomy
        try:
            return self.cmd._run_group(spec.group, [spec.scope], root, ns)
        finally:
            self.cmd._batch_qmd_files = None
            self.cmd._target_files = None
            self.cmd._concept_maps_validate_taxonomy = True

    def _dispatch_spec(
        self,
        spec: ScopeSpec,
        partition: StagedPartition,
        cache: CorpusCache,
        ns: Namespace,
    ) -> list[Any]:
        if spec.locality is Locality.CORPUS_GLOBAL:
            if not _should_run_corpus_global(spec, partition):
                return []
            dispatch_ns = self._clone_ns(ns, files=[])
            return self._run_one(spec, self.book_dir, dispatch_ns)

        if spec.locality is Locality.VOLUME_LOCAL:
            if not _should_run_volume_local(spec, partition):
                return []
            validate_tax = (
                spec.scope != "concept-maps"
                or partition.full_corpus
                or bool(partition.concept_ymls)
                or partition.has_deleted_book_files
            )
            dispatch_ns = self._clone_ns(ns, files=[])
            if (
                partition.full_corpus
                or len(partition.touched_volumes) == len(VOLUME_NAMES)
                or (partition.has_deleted_book_files and not partition.touched_volumes)
            ):
                return self._run_one(
                    spec,
                    self.book_dir,
                    dispatch_ns,
                    concept_maps_validate_taxonomy=validate_tax,
                )
            vol_results: list[Any] = []
            for vol in partition.touched_volumes:
                vol_dir = self.book_dir / vol
                if not vol_dir.is_dir():
                    continue
                vol_results.extend(
                    self._run_one(
                        spec,
                        vol_dir,
                        dispatch_ns,
                        concept_maps_validate_taxonomy=validate_tax,
                    )
                )
            if not vol_results:
                return []
            return [_merge_results(vol_results)]

        # FILE_LOCAL
        return self._dispatch_file_local(spec, partition, cache, ns)

    def _dispatch_file_local(
        self,
        spec: ScopeSpec,
        partition: StagedPartition,
        cache: CorpusCache,
        ns: Namespace,
    ) -> list[Any]:
        escalated = _is_escalated(spec, partition)
        kind = spec.target_kind

        if kind == "chapter_qmds":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.chapter_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                batch_qmds=list(partition.chapter_qmds),
            )

        if kind == "chapter_qmds_target_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.chapter_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.chapter_qmds),
            )

        if kind == "raw_book_qmds":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.raw_book_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.raw_book_qmds),
            )

        if kind == "vol14_qmds_target_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.vol14_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.vol14_qmds),
            )

        if kind == "vol14_qmds_ns_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.vol14_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[str(p) for p in partition.vol14_qmds]),
            )

        if kind == "raw_book_qmds_ns_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.raw_book_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[str(p) for p in partition.raw_book_qmds]),
            )

        if kind == "vol4_qmds_ns_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.vol4_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[str(p) for p in partition.vol4_qmds]),
            )

        if kind == "data_provenance_ns_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            targets = (*partition.raw_book_qmds, *partition.dataset_files)
            if not targets:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[str(p) for p in targets]),
            )

        if kind == "vol12_qmds_target_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.raw_book_qmds:
                return []
            # When only vol3/vol4 QMDs changed, pass empty target list so the
            # runner returns a 0-file pass in 0ms (exact parity with scope='both').
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.vol12_qmds),
            )

        if kind == "currency_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            targets = (
                *partition.raw_book_qmds,
                *partition.quiz_jsons,
                *partition.book_jsons,
                *partition.svg_files,
            )
            if not targets:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(targets),
            )

        if kind == "raster_images":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.raster_images:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.raster_images),
            )

        if kind == "svg_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.svg_files:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.svg_files),
            )

        if kind == "vol14_chapter_qmds":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            if not partition.chapter_qmds:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=list(partition.chapter_qmds),
            )

        if kind == "notation_strict_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            targets: list[Path] = [*partition.raw_book_qmds, *partition.quiz_jsons]
            # Escalate to VOLUME_LOCAL for any volume whose frontmatter/notation.qmd changed:
            # removing a row in notation.qmd can make sibling chapters out-of-scope.
            for vol in partition.notation_qmd_volumes:
                targets.extend(cache.get_all_qmds_for_volume(vol))
                targets.extend(cache.get_quiz_jsons_for_volume(vol))
            targets = list(dict.fromkeys(targets))
            if not targets:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=targets,
            )

        if kind == "notation_collision_files":
            if escalated:
                return self._run_one(spec, self.book_dir, self._clone_ns(ns, files=[]))
            targets = list(dict.fromkeys([*partition.raw_book_qmds, *partition.quiz_jsons]))
            if not targets:
                return []
            return self._run_one(
                spec,
                self.book_dir,
                self._clone_ns(ns, files=[]),
                target_files=targets,
            )

        raise ValueError(f"Unsupported target_kind {kind!r} for {spec.group}:{spec.scope}")
