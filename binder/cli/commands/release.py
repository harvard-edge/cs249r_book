"""Release orchestration for Binder.

`binder release` is the high-level release gate: it runs the checks that a
human release audit currently remembers by hand, classifies build/layout
outcomes, and writes one structured report for follow-up fixes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.commands.layout import PURPOSE_FITS
from binder.cli.core.cli_args import (
    add_volume_flags,
    parse_exit_ok,
    selected_volumes,
)
from binder.cli.core.discovery import format_volume_display_name

console = Console()

SCHEMA_VERSION = "binder-release/v1"
DEFAULT_TIMEOUT_SECONDS = 1800
DEFAULT_OUTPUT_LIMIT = 5000
NETWORK_TIMEOUT_SECONDS = 900

STATUS_STYLES = {
    "passed": ("green", "PASS"),
    "passed_with_advisory": ("yellow", "PASS+ADVISORY"),
    "failed": ("red", "FAIL"),
    "planned": ("cyan", "PLAN"),
    "skipped": ("dim", "SKIP"),
}


@dataclass(frozen=True)
class ReleaseStage:
    """One planned Binder invocation in the release workflow.

    ``severity`` is ``"required"`` or ``"advisory"``. The boolean flags drive
    filtering and classification: ``network`` stages run only with
    ``--include-network``, ``artifact_stage`` stages are dropped by
    ``--source-only``, ``build_stage`` stages are dropped by ``--skip-build``,
    and ``allow_layout_advisory`` lets a layout-planner exit be downgraded to
    ``passed_with_advisory``.
    """

    id: str
    title: str
    category: str
    severity: str
    argv: tuple[str, ...]
    timeout_seconds: int | None = None
    network: bool = False
    build_stage: bool = False
    artifact_stage: bool = False
    allow_layout_advisory: bool = False


@dataclass
class StageResult:
    """Outcome of one release stage.

    ``exit_code`` is ``None`` when the stage was only planned or timed out;
    ``skipped_reason`` carries the timeout message in that case.
    """

    stage: ReleaseStage
    status: str
    exit_code: int | None
    elapsed_ms: int
    output_excerpt: str = ""
    skipped_reason: str = ""

    @property
    def blocking_failed(self) -> bool:
        """True when a required stage failed, which fails the release gate."""
        return self.stage.severity == "required" and self.status == "failed"

    @property
    def advisory_failed(self) -> bool:
        """True when an advisory stage failed (fatal only with ``--fail-on-advisory``)."""
        return self.stage.severity == "advisory" and self.status == "failed"

    def to_dict(self, binder_label: str) -> dict[str, Any]:
        """Serialize the result for the JSON report.

        The ``command`` entry is ``binder_label`` followed by the stage argv.
        ``output_excerpt`` and ``skipped_reason`` are included only when non-empty.
        """
        payload = {
            "id": self.stage.id,
            "title": self.stage.title,
            "category": self.stage.category,
            "severity": self.stage.severity,
            "status": self.status,
            "command": [binder_label, *self.stage.argv],
            "exit_code": self.exit_code,
            "elapsed_ms": self.elapsed_ms,
        }
        if self.output_excerpt:
            payload["output_excerpt"] = self.output_excerpt
        if self.skipped_reason:
            payload["skipped_reason"] = self.skipped_reason
        return payload


def _stage(
    stage_id: str,
    title: str,
    category: str,
    severity: str,
    argv: Iterable[str],
    *,
    timeout_seconds: int | None = None,
    network: bool = False,
    build_stage: bool = False,
    artifact_stage: bool = False,
    allow_layout_advisory: bool = False,
) -> ReleaseStage:
    """Create a release stage with a stable ID and exact Binder argv."""
    return ReleaseStage(
        id=stage_id,
        title=title,
        category=category,
        severity=severity,
        argv=tuple(argv),
        timeout_seconds=timeout_seconds,
        network=network,
        build_stage=build_stage,
        artifact_stage=artifact_stage,
        allow_layout_advisory=allow_layout_advisory,
    )


SOURCE_STAGES: tuple[ReleaseStage, ...] = (
    _stage(
        "refs-inline",
        "Inline cross-reference hygiene",
        "source",
        "required",
        ("check", "refs", "--scope", "inline", "--quiet"),
    ),
    _stage(
        "refs-self-ref",
        "Self-referential prose audit",
        "source",
        "required",
        ("check", "refs", "--scope", "self-ref", "--quiet"),
    ),
    _stage(
        "sources-citations",
        "Source citation patterns",
        "source",
        "required",
        ("check", "sources", "--scope", "citations", "--quiet"),
    ),
    _stage(
        "prose-abbreviations",
        "Abbreviation first-use audit",
        "prose",
        "required",
        ("check", "prose", "--scope", "abbreviation-first-use", "--quiet"),
    ),
    _stage(
        "footnotes-cross-chapter",
        "Cross-chapter footnote audit",
        "objects",
        "required",
        ("check", "footnotes", "--scope", "cross-chapter", "--quiet"),
    ),
    _stage(
        "figures-flow",
        "Figure/object flow audit",
        "objects",
        # Advisory while the copyeditor owns print placement. The source
        # heuristic intentionally conflicts with page-balancing moves; the
        # rendered PDF and sign-off catalog are the authoritative layout gate.
        "advisory",
        ("check", "figures", "--scope", "flow", "--quiet"),
    ),
    _stage(
        "lego-prose-units",
        "LEGO prose unit contract",
        "lego",
        "required",
        ("check", "code", "--scope", "lego-prose-units", "--quiet"),
    ),
    _stage(
        "lego-load-pint",
        "LEGO physical values load registry/Pint values",
        "lego",
        "required",
        ("check", "code", "--scope", "lego-load-pint", "--quiet"),
    ),
    _stage(
        "lego-equations",
        "LEGO equation/prose consistency",
        "lego",
        "required",
        ("check", "code", "--scope", "lego-equations", "--quiet"),
    ),
    _stage(
        "math-multiplier-style",
        "Multiplier prose style",
        "math",
        "required",
        ("check", "math", "--scope", "multiplier-style", "--quiet"),
    ),
    _stage(
        "math-suffix-semantics",
        "Typed suffix semantics",
        "math",
        "required",
        ("check", "math", "--scope", "suffix-semantics", "--quiet"),
    ),
    _stage(
        "content-tree",
        "Content tree schema",
        "infrastructure",
        "advisory",
        ("check", "content", "--scope", "tree", "--quiet"),
    ),
)

ARTIFACT_ADVISORY_STAGES: tuple[ReleaseStage, ...] = (
    _stage(
        "rendered-python-leak",
        "Rendered Python leak audit",
        "lego",
        "advisory",
        ("check", "code", "--scope", "rendered-python-leak", "--quiet"),
        artifact_stage=True,
    ),
)

NETWORK_ADVISORY_STAGES: tuple[ReleaseStage, ...] = (
    _stage(
        "bib-links",
        "Bibliography DOI/URL liveness",
        "network",
        "advisory",
        ("check", "bib", "--scope", "links", "--quiet"),
        network=True,
        timeout_seconds=NETWORK_TIMEOUT_SECONDS,
    ),
    _stage(
        "references-hallucinator",
        "Academic reference validation sample",
        "network",
        "advisory",
        (
            "check",
            "references",
            "--scope",
            "hallucinator",
            "--limit",
            "50",
            "--skip-verified",
            "--quiet",
        ),
        network=True,
        timeout_seconds=NETWORK_TIMEOUT_SECONDS,
    ),
)

PDF_VERIFY_SCOPES: tuple[tuple[str, str, str], ...] = (
    ("verify", "Verify {volume} PDF", "verify"),
    ("numbering", "Verify {volume} PDF numbering", "numbering"),
    ("table-spacing", "Verify {volume} table spacing", "table-spacing"),
)


class ReleaseCommand:
    """Run the Binder-native release workflow.

    Report contract:
        - stdout is pure JSON when --json is set.
        - every stage has a stable `id`, exact Binder `command`, `severity`,
          `status`, `exit_code`, and bounded `output_excerpt`.
        - required stages fail the command only when status == "failed";
          layout-planner rows after a successful PDF validation are classified
          as "passed_with_advisory".
    """

    def __init__(self, config_manager, chapter_discovery):
        """Store shared managers and resolve the repo root and ``binder/binder`` script."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery
        self.repo_root = self.config_manager.root_dir
        self.binder = self.repo_root / "binder" / "binder"

    def run(self, args: list[str]) -> bool:
        """Parse ``binder release`` arguments, run the stage plan, and emit the report.

        With ``--dry-run`` every stage is reported as ``planned`` and nothing
        runs. Otherwise stages run sequentially as subprocesses and a JSON
        report is written (see ``_emit_report``). Returns False when a required
        stage failed, or an advisory stage failed under ``--fail-on-advisory``.
        An argparse error returns False; ``-h``/``--help`` returns True.
        """
        parser = argparse.ArgumentParser(
            prog="binder release",
            description=(
                "Run the release gate: curated source checks, volume PDF builds, "
                "PDF verification, and optional network advisory checks."
            ),
        )
        book_dir = getattr(self.config_manager, "book_dir", None)
        add_volume_flags(
            parser,
            book_dir=book_dir,
            include_all=True,
            help_template="Run {label} release stages",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the ordered workflow without running stages.",
        )
        parser.add_argument(
            "--json", action="store_true", help="Emit a structured JSON report to stdout."
        )
        parser.add_argument(
            "--output",
            help="Write JSON report to this path. Defaults under books/_build/release/.",
        )
        parser.add_argument(
            "--source-only",
            action="store_true",
            help="Run source checks only; skip builds and PDF artifact checks.",
        )
        parser.add_argument(
            "--skip-build",
            action="store_true",
            help="Skip PDF builds but still verify existing PDF artifacts.",
        )
        parser.add_argument(
            "--no-layout",
            action="store_true",
            help="Build PDFs without running the layout planner.",
        )
        parser.add_argument(
            "--include-network", action="store_true", help="Include network-bound advisory checks."
        )
        parser.add_argument(
            "--fail-on-advisory",
            action="store_true",
            help="Return nonzero for advisory-stage failures.",
        )
        parser.add_argument(
            "--timeout",
            type=int,
            default=DEFAULT_TIMEOUT_SECONDS,
            help=f"Per-stage timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
        )
        parser.add_argument(
            "--output-limit",
            type=int,
            default=DEFAULT_OUTPUT_LIMIT,
            help="Maximum output excerpt chars per stage in the JSON report.",
        )

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        volumes = self._selected_volumes(ns)
        stages = self._build_stage_plan(volumes, include_layout=not ns.no_layout)
        stages = self._filter_stages(stages, ns)

        if ns.dry_run:
            results = [
                StageResult(stage=s, status="planned", exit_code=None, elapsed_ms=0) for s in stages
            ]
            payload = self._build_report(ns, volumes, results, status="planned")
            self._emit_report(payload, ns)
            return True

        results: list[StageResult] = []
        for index, stage in enumerate(stages, start=1):
            if not ns.json:
                console.print(
                    f"[cyan]release[/cyan] [{index}/{len(stages)}] "
                    f"{stage.id}: {stage.title}"
                )
            result = self._run_stage(stage, ns)
            results.append(result)
            if not ns.json:
                self._print_stage_result(result)

        required_failed = any(result.blocking_failed for result in results)
        advisory_failed = any(result.advisory_failed for result in results)
        failed = required_failed or (ns.fail_on_advisory and advisory_failed)
        status = "failed" if failed else "passed"
        payload = self._build_report(ns, volumes, results, status=status)
        self._emit_report(payload, ns)
        return not failed

    def _selected_volumes(self, ns: argparse.Namespace) -> list[str]:
        """Return the volumes chosen by CLI flags, defaulting to all book volumes."""
        book_dir = getattr(self.config_manager, "book_dir", None)
        return selected_volumes(ns, default_all=True, book_dir=book_dir)

    def _label_stages(self, volumes: list[str]) -> list[ReleaseStage]:
        """Create per-volume ``check labels`` stages for each selected volume."""
        return [
            _stage(
                f"labels-{volume}",
                f"{format_volume_display_name(volume)} object labels",
                "source",
                "required",
                ("check", "labels", "--all-types", f"--{volume}", "--quiet"),
            )
            for volume in volumes
        ]

    def _build_stage_plan(self, volumes: list[str], *, include_layout: bool) -> list[ReleaseStage]:
        """Assemble the full ordered stage list before option filtering.

        Order: per-volume label stages, volume-neutral source stages, artifact
        advisory stages, then per volume a PDF build followed by its PDF verify
        stages, the final ``check all`` stage, and finally the network advisory
        stages.
        """
        stages = self._label_stages(volumes)
        stages.extend(SOURCE_STAGES)
        stages.extend(ARTIFACT_ADVISORY_STAGES)
        for volume in volumes:
            stages.append(self._build_pdf_stage(volume, include_layout=include_layout))
            stages.extend(self._pdf_verify_stages(volume))
        stages.append(self._final_check_stage(volumes))
        stages.extend(NETWORK_ADVISORY_STAGES)
        return stages

    def _build_pdf_stage(self, volume: str, *, include_layout: bool) -> ReleaseStage:
        """Create the required ``build pdf`` stage for a volume.

        When ``include_layout`` is set the build runs with ``--layout`` and the
        stage may be classified as ``passed_with_advisory``.
        """
        argv = ("build", "pdf", f"--{volume}")
        if include_layout:
            argv = (*argv, "--layout")
        return _stage(
            f"build-{volume}-pdf",
            f"Build {format_volume_display_name(volume)} PDF",
            "artifact",
            "required",
            argv,
            build_stage=True,
            artifact_stage=True,
            allow_layout_advisory=include_layout,
        )

    def _pdf_verify_stages(self, volume: str) -> list[ReleaseStage]:
        """Create one required ``check pdf --scope`` stage per ``PDF_VERIFY_SCOPES`` entry."""
        volume_label = format_volume_display_name(volume)
        return [
            _stage(
                f"pdf-{volume}-{stage_id}",
                title.format(volume=volume_label),
                "artifact",
                "required",
                ("check", "pdf", "--scope", scope, f"--{volume}", "--quiet"),
                artifact_stage=True,
            )
            for scope, title, stage_id in PDF_VERIFY_SCOPES
        ]

    def _final_check_stage(self, volumes: list[str]) -> ReleaseStage:
        """Create the closing ``check all`` stage, scoped to a volume when only one is selected."""
        argv = ["check", "all", "--quiet"]
        if len(volumes) == 1:
            argv.insert(2, f"--{volumes[0]}")
        return _stage(
            "final-check-all",
            "Curated full check after artifacts exist",
            "final",
            "required",
            argv,
            artifact_stage=True,
        )

    def _filter_stages(
        self, stages: list[ReleaseStage], ns: argparse.Namespace
    ) -> list[ReleaseStage]:
        """Drop network, artifact, or build stages according to the parsed options."""
        filtered = []
        for stage in stages:
            if stage.network and not ns.include_network:
                continue
            if ns.source_only and stage.artifact_stage:
                continue
            if ns.skip_build and stage.build_stage:
                continue
            filtered.append(stage)
        return filtered

    def _run_stage(self, stage: ReleaseStage, ns: argparse.Namespace) -> StageResult:
        """Run one stage as a ``binder`` subprocess from the repo root.

        Stdout and stderr are merged and truncated to ``--output-limit`` chars.
        The stage's own timeout wins over ``--timeout``. A timeout yields a
        ``failed`` result with no exit code and a ``skipped_reason`` message.
        """
        started = time.time()
        timeout = stage.timeout_seconds or ns.timeout
        command = [sys.executable, str(self.binder), *stage.argv]
        env = os.environ.copy()
        env.update({"PYTHONUNBUFFERED": "1"})
        try:
            completed = subprocess.run(
                command,
                cwd=self.repo_root,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            output = completed.stdout or ""
            status = self._classify_status(stage, completed.returncode, output)
            return StageResult(
                stage=stage,
                status=status,
                exit_code=completed.returncode,
                elapsed_ms=int((time.time() - started) * 1000),
                output_excerpt=self._excerpt(output, ns.output_limit),
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):  # even with text=True
                output = output.decode("utf-8", errors="replace")
            return StageResult(
                stage=stage,
                status="failed",
                exit_code=None,
                elapsed_ms=int((time.time() - started) * 1000),
                output_excerpt=self._excerpt(output, ns.output_limit),
                skipped_reason=f"timed out after {timeout}s",
            )

    def _classify_status(self, stage: ReleaseStage, exit_code: int, output: str) -> str:
        """Map a stage's exit code and output to a report status.

        Exit 0 is ``passed``. A rendered-Python-leak stage whose output reports
        ``html_audit_missing`` is ``skipped``. A layout-enabled build that exits
        1 with only layout-advisory output is ``passed_with_advisory``. Anything
        else is ``failed``.
        """
        if exit_code == 0:
            return "passed"
        normalized = self._normalize_output(output)
        if stage.id == "rendered-python-leak" and "html_audit_missing" in normalized:
            return "skipped"
        if stage.allow_layout_advisory and exit_code == 1:
            if self._is_layout_advisory_only(normalized):
                return "passed_with_advisory"
        return "failed"

    @staticmethod
    def _normalize_output(output: str) -> str:
        """Collapse all whitespace runs to single spaces so marker matching ignores wrapping."""
        return " ".join(output.split())

    @staticmethod
    def _is_layout_advisory_only(output: str) -> bool:
        """Return True when a build log shows a clean PDF with only layout-planner findings.

        Requires the build-completed, clean-text, Auto Layout Plan, and
        Purpose-fits markers, and the absence of any PDF-validation failure.
        """
        return (
            "PDF validation failed" not in output
            and "Build artifact written but PDF validation failed" not in output
            and "PDF build completed" in output
            and "no unresolved refs or render errors in text" in output
            and "Auto Layout Plan" in output
            and PURPOSE_FITS in output
        )

    def _print_stage_result(self, result: StageResult) -> None:
        """Print a one-line status, exit code, and elapsed time for a finished stage."""
        style, label = STATUS_STYLES.get(result.status, ("white", result.status.upper()))
        console.print(
            f"  [{style}]{label}[/{style}] "
            f"exit={result.exit_code if result.exit_code is not None else '-'} "
            f"elapsed={result.elapsed_ms}ms"
        )

    def _build_report(
        self,
        ns: argparse.Namespace,
        volumes: list[str],
        results: list[StageResult],
        *,
        status: str,
    ) -> dict[str, Any]:
        """Build the ``binder-release/v1`` report payload.

        Includes the generation time, overall status, git branch and short HEAD
        (empty strings if git is unavailable), the effective options, per-status
        counts, required/advisory failure totals, and every stage result.
        """
        binder_label = "binder"
        counts: dict[str, int] = {}
        for result in results:
            counts[result.status] = counts.get(result.status, 0) + 1
        head = self._git(["rev-parse", "--short=10", "HEAD"])
        branch = self._git(["branch", "--show-current"])
        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "repo": {
                "root": str(self.repo_root),
                "branch": branch,
                "head": head,
            },
            "options": {
                "volumes": volumes,
                "source_only": ns.source_only,
                "skip_build": ns.skip_build,
                "layout": not ns.no_layout,
                "include_network": ns.include_network,
                "fail_on_advisory": ns.fail_on_advisory,
                "dry_run": ns.dry_run,
            },
            "summary": {
                "total": len(results),
                "counts": counts,
                "required_failures": sum(1 for result in results if result.blocking_failed),
                "advisory_failures": sum(1 for result in results if result.advisory_failed),
            },
            "stages": [result.to_dict(binder_label) for result in results],
        }

    def _emit_report(self, payload: dict[str, Any], ns: argparse.Namespace) -> None:
        """Write the JSON report to disk and print it or a summary panel.

        The report goes to ``--output`` (resolved against the repo root when
        relative) or, for real runs, to a timestamped file under
        ``books/_build/release/``; dry runs without ``--output`` write nothing.
        The chosen path is added to the payload as ``report_path``. With
        ``--json`` the payload is printed to stdout; otherwise a status-count
        table and a pass/fail/planned message are printed.
        """
        report_path = None
        if ns.output:
            report_path = Path(ns.output)
            if not report_path.is_absolute():
                report_path = self.repo_root / report_path
        elif not ns.dry_run:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            report_path = (
                self.config_manager.book_dir
                / "_build"
                / "release"
                / f"release-{stamp}.json"
            )

        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            payload["report_path"] = str(report_path)
            report_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        if ns.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return

        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Status", width=16)
        table.add_column("Count", justify="right")
        for key in ("passed", "passed_with_advisory", "failed", "planned", "skipped"):
            value = payload["summary"]["counts"].get(key, 0)
            if value:
                table.add_row(key, str(value))
        console.print(Panel(table, title="binder release summary", border_style="cyan"))
        if report_path is not None:
            console.print(f"[dim]JSON report: {report_path}[/dim]")
        if payload["status"] == "failed":
            console.print(
                "[red]Release gate failed. Inspect failed stage output in the JSON report.[/red]"
            )
        elif payload["status"] == "planned":
            console.print("[green]Release plan generated. No stages were run.[/green]")
        else:
            console.print("[green]Release gate passed.[/green]")

    def _git(self, args: Iterable[str]) -> str:
        """Run a git command in the repo root and return stripped stdout, or "" on any failure."""
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=self.repo_root,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return completed.stdout.strip() if completed.returncode == 0 else ""

    def _excerpt(self, text: str, limit: int) -> str:
        """Return the last ``limit`` characters, where a stage says what went wrong."""
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(cleaned) <= limit:
            return cleaned
        return "[truncated] ...\n" + cleaned[len(cleaned) - limit :]
