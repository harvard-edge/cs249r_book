"""The ``binder check`` command: choose checks, run them, and print what they found.

The checks are in ``binder/topics``, one folder per subject; ``binder/topics/README.md`` says how
to add one.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from binder.cli.commands._check_args import check_parser
from binder.cli.commands._check_groups import GROUPS
from binder.cli.commands._check_report import (
    console,
    fill_suggestions,
    print_check_help,
    print_group_help,
    print_rerun_hints,
    print_status,
    print_summary,
)
from binder.cli.commands._epub import check_built, check_sources
from binder.cli.commands._references import check_references
from binder.cli.commands._validation_targets import (
    BATCH_GROUPS,
    VOLUME_FLAGS,
    check_roots,
    expand_qmd_roots,
    is_chapter_qmd,
)
from binder.cli.core.discovery import discover_volumes
from binder.cli.core.epub import newest_epubs
from binder.cli.core.pdf import default_pdf_path
from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult
from binder.topics.check import Check, run_check, run_repo_check
from binder.topics.epub import source as epub_source


class ValidateCommand:
    """The ``binder check`` command, also called ``binder validate``.

        binder check <group>                  # the group's default checks
        binder check <group> --scope <name>   # one check
        binder check <group> --all-scopes     # every check, also the opt-in ones

    Programs read the results with ``--json`` and fix the book from them, so every issue has
    the file, the line, a code that never changes, and the text to look for. ``suggestion``
    is the exact fix, as ``wrong → right``, when there is only one.
    """

    GROUPS = GROUPS

    def __init__(self, config_manager, chapter_discovery):
        """Store the config manager and chapter discovery helper used by the scopes."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery
        self._qmd_files_cache: Optional[Dict[Path, List[Path]]] = None
        self._text_cache: Optional[Dict[Path, str]] = None
        self._batch_qmd_files: Optional[List[Path]] = None
        self._target_files: Optional[List[Path]] = None
        self._corpus_cache: Optional[Any] = None
        self._concept_maps_validate_taxonomy: bool = True

    def _reset_run_caches(self, *, active: bool) -> None:
        """Clear and toggle per-run memoization caches."""
        if active:
            self._qmd_files_cache = {}
            self._text_cache = {}
            self._batch_qmd_files = None
            self._target_files = None
            self._concept_maps_validate_taxonomy = True
        else:
            self._qmd_files_cache = None
            self._text_cache = None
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
            print_check_help(self.GROUPS)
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
                print_group_help(group, self.GROUPS)
                return True

        try:
            ns = check_parser(self.GROUPS).parse_intermixed_args(args)
        except SystemExit:
            # argparse uses SystemExit(0) for --help and non-zero for parse errors.
            return ("-h" in args) or ("--help" in args)

        if not ns.subcommand:
            print_check_help(self.GROUPS)
            return True

        try:
            roots = self._check_roots(ns)
        except ValueError as exc:
            print_status(ns.json, {"status": "error", "message": str(exc)}, failed=True)
            return False

        runs: List[ValidationRunResult] = []
        if ns.subcommand == "pre-commit":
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
                print_status(ns.json, {"status": "error", "message": str(exc)}, failed=True)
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
            message = (
                f"Nothing ran. Group '{ns.subcommand}' has no default scopes. "
                f"Use --all-scopes or --scope <name> (scopes: {options})."
            )
            print_status(ns.json, {"status": "error", "message": message, "runs": []}, failed=True)
            return False

        fill_suggestions(runs)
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
            print_summary(summary, verbose=verbose, plain=plain, timing=timing)
            if any_failed and not plain:
                print_rerun_hints(runs, ns)

        return not any_failed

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
            if selected_scopes is not None:
                if scope_name not in selected_scopes:
                    continue
            elif not all_scopes and not scope_obj.default:
                # Default group invocation skips scopes flagged default=False.
                # Run them via `--scope <name>` or `--all-scopes`.
                continue
            if scope_obj.check is not None:
                result = self._run_topic_check(scope_obj.check, root, ns)
            else:
                result = check_references(self.config_manager.root_dir, vars(ns), console)
            result.group, result.scope = group, scope_name
            results.append(result)
        return results

    def _run_topic_check(
        self, check: Check, root: Path, ns: argparse.Namespace
    ) -> ValidationRunResult:
        """Run a check from ``binder/topics`` on the files it reads under *root*."""
        if check.with_options is not None:
            taxonomy = {"validate_taxonomy": self._concept_maps_validate_taxonomy}
            check = check.with_options(vars(ns) | taxonomy)
        if check.find_in_repo is not None:
            return run_repo_check(check, self.config_manager.root_dir)
        # Only chapters are read leniently; bad bytes in data files are errors.
        read_text, display_path = self._read_text_cached, self._relative_file
        if check.suffix == ".qmd":
            if root.suffix == ".bib" and root.resolve() == self._shared_bibliography().resolve():
                root = self.config_manager.book_dir  # a bibliography stands for what cites it
            elif root.name.endswith(("_concepts.yml", "_concepts.yaml")):
                root = root.parent  # a concept map stands for its chapter
            files, read_text = self._qmd_files(root), self._read_text
        elif check.suffix == ".bib":
            files = self._bib_files(root)
        elif check.suffix == ".html":
            repo_root = self.config_manager.root_dir
            built = repo_root / "books" / "_build"
            if root.suffix != ".html" and not root.resolve().is_relative_to(built.resolve()):
                root = built / "html-audit"  # the book's source stands for its built pages
                if not root.exists():
                    issue = self._missing_html_audit(root, repo_root)
                    return self._result(
                        check.report_name, check.description, 0, [issue], time.time()
                    )
            files = self._files_with_suffix(root, ".html")
            read_text = self._read_text

            def display_path(path: Path) -> str:
                return self._built_path(path, repo_root)
        elif check.suffix == ".pdf":
            return self._run_pdf_check(check, root, ns)
        elif check is epub_source.CHECK:  # every volume uses the same bibliography
            return check_sources(self.config_manager.root_dir, fix=ns.fix)
        elif check.suffix == ".epub":
            return self._run_epub_check(check, root, ns)
        else:
            targets = self._target_files if self._target_files is not None else [root]
            files = [f for target in targets for f in self._files_with_suffix(target, check.suffix)]
        return run_check(
            check,
            files,
            read_text=read_text,
            display_path=display_path,
            use_baseline=self.use_captions_baseline,
        )

    def _run_pdf_check(
        self, check: Check, root: Path, ns: argparse.Namespace
    ) -> ValidationRunResult:
        """Run a check on built PDFs: the one named by *root*, or one for each chosen volume."""
        books = self.config_manager.book_dir
        repo_root = self.config_manager.root_dir
        if root.suffix == ".pdf":
            built = {root: ""}
        else:
            volumes = self._pdf_volumes(root, ns)
            built = {default_pdf_path(books, volume): f" --{volume}" for volume in volumes}
        result = run_check(
            check,
            [pdf for pdf in built if pdf.is_file()],
            read_text=self._read_text,
            display_path=lambda path: self._built_path(path, repo_root),
        )
        for pdf, flag in built.items():
            if not pdf.is_file():
                path = self._built_path(pdf, repo_root)
                result.issues.append(
                    ValidationIssue(
                        file=path,
                        line=0,
                        code="missing-pdf",
                        message=f"PDF not found: {path}; nothing was checked.",
                        severity="error",
                        suggestion="This scope reads the rendered PDF; build it first: "
                        f"./binder/binder build pdf{flag}",
                    )
                )
        return result

    def _run_epub_check(
        self, check: Check, root: Path, ns: argparse.Namespace
    ) -> ValidationRunResult:
        """Run a check on built EPUBs: the one named by *root*, or the newest of each volume."""
        books, repo_root = self.config_manager.book_dir, self.config_manager.root_dir
        volumes = [flag for flag in VOLUME_FLAGS if getattr(ns, flag, False)]
        if not volumes and root.name in discover_volumes(books):
            volumes = [root.name]
        if root.suffix == ".epub":
            epubs = [root]
        else:
            epubs = newest_epubs(books, volumes or None)
        result = check_built(check, epubs, repo_root, quiet=ns.json)
        found = {epub.parent.name for epub in epubs}
        missing = [volume for volume in volumes if f"epub-{volume}" not in found]
        if root.suffix != ".epub" and (missing or not epubs):
            for volume in missing or ["vol*"]:
                folder = f"books/_build/epub-{volume}/"
                result.issues.append(
                    ValidationIssue(
                        file=folder,
                        line=0,
                        code="epub_missing",
                        message=f"No built EPUB found under {folder}; nothing was checked.",
                        severity="error",
                        suggestion="Build it first: ./binder/binder build epub "
                        f"--{volume.replace('*', '1')}",
                    )
                )
        return result

    def _pdf_volumes(self, root: Path, ns: argparse.Namespace) -> List[str]:
        """Return the volumes whose PDFs to check: by flag, by path, or else I and II."""
        chosen = [flag for flag in VOLUME_FLAGS if getattr(ns, flag, False)]
        if chosen:
            return chosen
        if root.name in discover_volumes(self.config_manager.book_dir):
            return [root.name]
        return ["vol1", "vol2"]

    @staticmethod
    def _built_path(path: Path, repo_root: Path) -> str:
        """Display path of a built file, relative to the repo when possible."""
        try:
            return str(path.relative_to(repo_root))
        except ValueError:
            return str(path)

    def _check_roots(self, ns: argparse.Namespace) -> List[Path]:
        """Reject unknown check scopes before resolving the manuscript selection."""
        if ns.scope:
            if ns.subcommand == "all":
                raise ValueError("Select a check group when using --scope")
            if ns.subcommand == "pre-commit":
                from binder.cli.commands._precommit_runner import ordered_consolidated_specs

                selected_groups = getattr(ns, "group", None) or list(self.GROUPS.keys())
                valid_set = {
                    entry.name for g in selected_groups for entry in self.GROUPS.get(g, [])
                }
                can_run = {
                    spec.scope
                    for spec in ordered_consolidated_specs(
                        self.GROUPS, selected_groups=set(selected_groups)
                    )
                }
                requested = [ns.scope] if isinstance(ns.scope, str) else list(ns.scope)
                for scope_name in requested:
                    if scope_name not in valid_set:
                        raise ValueError(f"Unknown scope '{scope_name}' for 'pre-commit'")
                    if scope_name not in can_run:
                        raise ValueError(
                            f"'pre-commit' does not run scope '{scope_name}'. "
                            f"Use `./binder/binder check <group> --scope {scope_name}`."
                        )
            else:
                valid = [entry.name for entry in self.GROUPS[ns.subcommand]]
                requested = [ns.scope] if isinstance(ns.scope, str) else list(ns.scope)
                for scope_name in requested:
                    if scope_name not in valid:
                        raise ValueError(
                            f"Unknown scope '{scope_name}' for '{ns.subcommand}'. Valid scopes: {', '.join(valid)}"
                        )

        return check_roots(self.config_manager.book_dir, ns)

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
            result = sorted(p for p in root.rglob("*.qmd") if is_chapter_qmd(p))
        if cache is not None:
            cache[key] = list(result)
        return result

    @staticmethod
    def _files_with_suffix(root: Path, suffix: Union[str, Tuple[str, ...]]) -> List[Path]:
        """Return the file itself, or the sorted files under a directory, that end in *suffix*."""
        files = [root] if root.is_file() else sorted(root.rglob("*.*"))
        return [file for file in files if file.name.endswith(suffix) and file.is_file()]

    def _shared_bibliography(self) -> Path:
        """Return the bibliography that every volume cites."""
        return Path(self.config_manager.book_dir) / "references.bib"

    def _bib_files(self, root: Path) -> List[Path]:
        """Return the ``.bib`` file itself, or those under a directory.

        A volume has none of its own, so it stands for the bibliography that all of them share.
        """
        shared = self._shared_bibliography()
        found = {
            file.resolve(): file
            for file in reversed(self._files_with_suffix(root, ".bib"))  # the first link wins
            if "_build" not in file.parts and "inbox" not in file.stem
        }
        if not found and root.is_dir() and shared.is_file():
            return [shared]
        return sorted(found.values())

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

    @staticmethod
    def _result(
        name: str,
        description: str,
        files_checked: int,
        issues: List[ValidationIssue],
        started: float,
    ) -> ValidationRunResult:
        """Build a ValidationRunResult, timing it from ``started`` (a ``time.time()`` value)."""
        return ValidationRunResult(
            name=name,
            description=description,
            files_checked=files_checked,
            issues=issues,
            elapsed_ms=int((time.time() - started) * 1000),
        )

    # The baseline generator sets this to False to count every violation.
    use_captions_baseline = True

    def _missing_html_audit(self, html_root: Path, repo_root: Path) -> ValidationIssue:
        """Issue for a rendered-HTML scope whose cached html-audit build is absent."""
        rel = self._built_path(html_root, repo_root)
        return ValidationIssue(
            file=rel,
            line=0,
            code="html_audit_missing",
            message=f"No cached HTML build at {rel}; this scope reads rendered HTML, so nothing was checked.",
            severity="error",
            suggestion="Populate the cache first: binder/tools/audit/fmt/render_html.sh",
        )
