"""``binder build --parallel``: build several targets at once, each in its own worktree."""

from __future__ import annotations

import json
import re
import sys
import time

from rich.markup import escape as _rich_escape

from binder.cli.core.discovery import VOLUME_DIRS


def run_parallel_build(
    cli, args, workers, keep_workspaces, each_chapter, json_output, status_console
):
    """Run a ``binder build`` request with the worktree runner.

    The request becomes one job per format, volume, and chapter, and each
    job builds in its own disposable git worktree of the working tree (see
    ``cli.core.parallel``). Formats may be comma-separated, several volume
    flags may be given, and ``--all`` selects every volume. Logs and output
    are collected under ``books/_build/parallel/<run-id>/``.

    Args:
        cli: ``MLSysBookCLI`` instance providing ``chapter_discovery`` and ``config_manager``.
        args: Build arguments with the parallel flags already removed.
        workers: Maximum number of builds running at once.
        keep_workspaces: Leave the worktrees on disk for inspection.
        each_chapter: Build every chapter of each selected volume on its own.
        json_output: Print a JSON summary on stdout.
        status_console: Console for progress output.

    Returns:
        True when every job succeeded.
    """
    from binder.cli.core.parallel import (
        new_run_id,
        plan_build_jobs,
        results_table,
        run_jobs,
    )

    formats, volumes, chapter_words, extra_args, volume_pdf_args = [], [], [], [], []
    for arg in args:
        lower = arg.lower()
        volume_match = re.match(r"^(?:--|-)?vol(\d+)$", lower) or re.match(r"^-(\d+)$", lower)
        if lower and all(part in ("html", "pdf", "epub") for part in lower.split(",")):
            formats.extend(lower.split(","))
        elif volume_match:
            volumes.append(f"vol{volume_match.group(1)}")
        elif lower == "--all":
            volumes.extend(VOLUME_DIRS)
        elif lower in ("--skip-hygiene", "--skip-validate"):
            extra_args.append(lower)
        elif lower in ("--no-cover", "--print-marks"):
            volume_pdf_args.append(lower)
        elif lower == "--json":
            continue
        elif lower.startswith("-"):
            status_console.print(
                f"[red]❌ {_rich_escape(arg)} is not supported with --parallel[/red]"
            )
            return False
        else:
            chapter_words.append(arg)
    chapters = [name.strip() for name in " ".join(chapter_words).split(",") if name.strip()]

    try:
        jobs = plan_build_jobs(
            cli.chapter_discovery,
            formats or ["html"],
            volumes,
            chapters,
            each_chapter=each_chapter,
            extra_args=extra_args,
            volume_pdf_args=volume_pdf_args,
        )
    except Exception as error:
        status_console.print(f"[red]❌ {_rich_escape(str(error))}[/red]")
        return False

    run_dir = cli.config_manager.book_dir / "_build" / "parallel" / new_run_id()
    status_console.print(
        f"[green]🏗️ {len(jobs)} build(s), up to {min(workers, len(jobs))} at a time, "
        f"each in its own worktree[/green]"
    )
    status_console.print(f"[dim]Logs and output: {run_dir}[/dim]")

    def started(job):
        """Print a dim line naming a parallel job as it starts."""
        status_console.print(f"[dim]▶ {_rich_escape(job.name)}[/dim]")

    def finished(result):
        """Print a pass or fail mark, job name, duration, and failure note."""
        mark = "[green]✓[/green]" if result.ok else "[red]✗[/red]"
        detail = "" if result.ok else f" [dim]{_rich_escape(result.note)}[/dim]"
        status_console.print(
            f"{mark} {_rich_escape(result.job.name)} ({result.seconds:.0f}s){detail}"
        )

    started_at = time.time()
    try:
        results = run_jobs(
            cli.config_manager.book_dir.parent,
            jobs,
            run_dir,
            workers=workers,
            keep_workspaces=keep_workspaces,
            on_start=started,
            on_finish=finished,
        )
    except KeyboardInterrupt:
        status_console.print(
            "[yellow]Parallel build interrupted; running builds were stopped.[/yellow]"
        )
        return False

    status_console.print(results_table(results))
    ok = all(result.ok for result in results)
    if json_output:
        payload = {
            "success": ok,
            "elapsed_seconds": round(time.time() - started_at, 2),
            "run_dir": str(run_dir),
            "jobs": [result.to_dict() for result in results],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        sys.stdout.flush()
    return ok
