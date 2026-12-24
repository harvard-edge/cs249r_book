"""Authoring primitives: new, edit, rm, restore, renumber.

Phase-1 minimal implementations. Each command performs the core operation with
validation and typed-confirmation safety; advanced flags (batch mode, editor
multi-file) are Phase-1.x follow-ups.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console

from vault_cli.exit_codes import ExitCode
from vault_cli.loader import load_all
from vault_cli.models import Level, Question, Track, Zone
from vault_cli.paths import path_for_question
from vault_cli.yaml_io import dump_str, load_file

console = Console()

REGISTRY_PATH = Path("staffml/vault/id-registry.yaml")

# Markup-convention templates for `vault new`. The bold markers are
# enforced on published questions by `vault check --strict`. See
# staffml/vault/AUTHORING.md "Markup conventions" for the rationale.
COMMON_MISTAKE_TEMPLATE = (
    "**The Pitfall:** <TODO: the wrong intuition or shortcut a candidate takes>\n"
    "**The Rationale:** <TODO: why that intuition is wrong, in one sentence>\n"
    "**The Consequence:** <TODO: the operational symptom — latency, cost, failure mode>\n"
)
NAPKIN_MATH_TEMPLATE = (
    "**Assumptions & Constraints:**\n"
    "- <TODO: assumption 1>\n\n"
    "**Calculations:**\n"
    "- <TODO: calc step 1 with units>\n\n"
    "**Conclusion:** <TODO: one-sentence interpretation of the result>\n"
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _topic_areas(vault_dir: Path) -> dict[str, str]:
    """Map each topic in schema/taxonomy_data.yaml to its competency area."""
    taxonomy = load_file(vault_dir / "schema" / "taxonomy_data.yaml")
    return {topic["id"]: topic["area"] for topic in taxonomy["topics"]}


def _new_question_id(track: str, vault_dir: Path) -> str:
    """Return the next free ``<track>-<NNNN>`` ID (see docs/ID_SCHEMES.md).

    Counts IDs in both the registry and the question files, so the ID of a
    deleted question is never used again.
    """
    used = [p.stem for p in (vault_dir / "questions").rglob("*.yaml")]
    if REGISTRY_PATH.exists():
        used += re.findall(r"\bid: ([\w.-]+)", REGISTRY_PATH.read_text(encoding="utf-8"))
    numbers = [int(m[1]) for m in (re.fullmatch(rf"{track}-(\d+)", i) for i in used) if m]
    return f"{track}-{max(numbers, default=0) + 1:04d}"


def _git_user_email() -> str | None:
    """Resolve the committer identity for auto-populating ``authors:``."""
    try:
        res = subprocess.run(
            ["git", "config", "user.email"], capture_output=True, text=True, check=True
        )
        email = res.stdout.strip()
        return email or None
    except subprocess.CalledProcessError:
        return None


def _append_registry(entry: dict) -> None:
    """Append a single ``{id, created_at, created_by}`` line to id-registry.yaml
    (append-only)."""
    line = (
        f"  - {{id: {entry['id']}, created_at: {entry['created_at']}, "
        f"created_by: {entry['created_by']}}}\n"
    )
    if not REGISTRY_PATH.exists():
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY_PATH.write_text(
            "# id-registry.yaml — APPEND-ONLY log. Never rewrite.\nentries:\n" + line,
            encoding="utf-8",
        )
        return
    with REGISTRY_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


def _inject_validation_error_comment(path: Path, error: str) -> None:
    """Prepend a YAML comment block describing the validation error so the next
    ``vault edit`` opens the file with the error visible inline."""
    existing = path.read_text(encoding="utf-8")
    header = "# ─── VALIDATION FAILURE ──────────────────────────────────────\n"
    body_lines = [f"# {line}" for line in error.splitlines()]
    marker = "# ─────────────────────────────────────────────────────────────\n"
    # Strip any previous error block to avoid accretion.
    stripped_lines: list[str] = []
    in_block = False
    for raw in existing.splitlines(keepends=True):
        if raw.startswith("# ─── VALIDATION FAILURE"):
            in_block = True
            continue
        if in_block:
            if raw.startswith("# ────"):
                in_block = False
            continue
        stripped_lines.append(raw)
    stripped = "".join(stripped_lines)
    path.write_text(header + "\n".join(body_lines) + "\n" + marker + stripped, encoding="utf-8")


def _open_editor(path: Path) -> int:
    editor = os.environ.get("EDITOR", "vi")
    return subprocess.run([editor, str(path)], check=False).returncode


def register(app: typer.Typer) -> None:
    @app.command("new")
    def new_cmd(
        title: str = typer.Option(..., "--title", "-t", help="Question title."),
        topic: str = typer.Option(..., "--topic", help="Topic (must exist in schema/taxonomy_data.yaml)."),
        track: Track = typer.Option(..., "--track"),
        level: Level = typer.Option(..., "--level"),
        zone: Zone = typer.Option(..., "--zone"),
        area: str | None = typer.Option(
            None, "--area", help="Competency area. Defaults to the topic's area.",
        ),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
        no_edit: bool = typer.Option(False, "--no-edit", help="Skip $EDITOR."),
        skip_rebase: bool = typer.Option(
            False, "--skip-rebase",
            help="Skip the `git pull --rebase` pre-check. Use only for offline dev.",
        ),
    ) -> None:
        """Create a new draft question with the next free ID.

        Appends to ``id-registry.yaml`` (append-only) and auto-populates
        ``authors`` from ``git config user.email``.
        Runs ``git pull --rebase`` on the registry first to reduce collision
        rate.
        """
        # Classification lives in the YAML; the path is <track>/<area>/<id>.yaml.
        areas = _topic_areas(vault_dir)
        if topic not in areas:
            console.print(f"[red]error[/red]: unknown topic: {topic}")
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        area = area or areas[topic]
        if area not in areas.values():
            console.print(f"[red]error[/red]: unknown area: {area}")
            raise typer.Exit(code=ExitCode.USAGE_ERROR)

        # git pull --rebase on the registry before allocation.
        if not skip_rebase:
            import contextlib
            with contextlib.suppress(FileNotFoundError):
                # FileNotFoundError means git isn't installed — fine for offline dev.
                subprocess.run(
                    ["git", "pull", "--rebase", "--autostash", "origin"],
                    check=False, capture_output=True,
                )

        qid = _new_question_id(track.value, vault_dir)
        now = _now()

        author = _git_user_email()
        # v1.0: classification lives in the YAML body, not the path.
        payload: dict = {
            "schema_version": "1.0",
            "id": qid,
            "track": track.value,
            "level": level.value,
            "zone": zone.value,
            "topic": topic,
            "competency_area": area,
            "title": title,
            "status": "draft",
            "created_at": now,
            "last_modified": now,
            "provenance": "human",
        }
        if author:
            payload["authors"] = [author]
        # Scaffold the prose body. The `common_mistake` and `napkin_math`
        # blocks are pre-templated with the canonical bold markers
        # (Pitfall/Rationale/Consequence and Assumptions/Calculations/Conclusion);
        # the author fills the content between markers. See
        # staffml/vault/AUTHORING.md "Markup conventions" for the
        # rationale. Templates are module-level constants so they're
        # testable.
        payload.update({
            "scenario": "<TODO: describe the scenario in plaintext>",
            "details": {
                "realistic_solution": "<TODO: canonical answer>",
                "common_mistake": COMMON_MISTAKE_TEMPLATE,
                "napkin_math": NAPKIN_MATH_TEMPLATE,
            },
        })

        candidate = path_for_question(
            vault_dir, track.value, f"{qid}.yaml", competency_area=area
        )
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(dump_str(payload), encoding="utf-8")
        _append_registry({"id": qid, "created_at": now, "created_by": author or "unknown"})
        console.print(f"created [cyan]{candidate}[/cyan] (id={qid})")
        if author:
            console.print(f"  authors: [dim]{author}[/dim]")

        if not no_edit and os.environ.get("EDITOR"):
            _open_editor(candidate)

    @app.command("edit")
    def edit_cmd(
        question_id: str = typer.Argument(..., metavar="ID"),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
        retries: int = typer.Option(
            3, "--retries",
            help="Max re-open attempts on validation failure.",
        ),
    ) -> None:
        """Open an existing question in $EDITOR. On validation failure, inject
        an error-comment block at the top of the file and re-open for iteration
        — preserving the authoring flow instead of raising a terminal error.
        """
        # Path may not exist if we're editing a file that failed to load (e.g.,
        # because it has an injected error block). Look by both loaded-match and
        # by parsing each candidate's ``id:`` field directly.
        loaded, _ = load_all(vault_dir)
        match = next((lq for lq in loaded if lq.id == question_id), None)
        if match:
            target_path = match.path
        else:
            # Parse each YAML's `id:` field for an EXACT match
            # rather than substring-matching the file body (which could open the
            # wrong file if the id appears in a chain reference elsewhere).
            # Strip any prior validation-error header comments so bypassed
            # files still parse.
            target_path = None
            import re as _re
            id_re = _re.compile(r"^\s*id:\s*['\"]?([A-Za-z0-9._-]+)['\"]?\s*$", _re.MULTILINE)
            for p in (vault_dir / "questions").rglob("*.yaml"):
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                m = id_re.search(text)
                if m and m.group(1) == question_id:
                    target_path = p
                    break
            if target_path is None:
                console.print(f"[red]error[/red]: id not found: {question_id}")
                raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        attempts = 0
        while attempts < retries:
            rc = _open_editor(target_path)
            if rc != 0:
                console.print(f"[yellow]editor exited non-zero ({rc}) — aborting[/yellow]")
                raise typer.Exit(code=ExitCode.USER_ABORTED)
            try:
                Question.model_validate(load_file(target_path))
                console.print("[green]✓ validates[/green]")
                return
            except (ValidationError, Exception) as exc:  # noqa: BLE001
                attempts += 1
                msg = str(exc)
                console.print(f"[red]validation failed[/red] (attempt {attempts}/{retries}): "
                              f"injecting error block at top of file")
                _inject_validation_error_comment(target_path, msg)
                if attempts >= retries:
                    console.print(f"[red]giving up after {retries} attempts[/red]; "
                                  f"fix the YAML and re-run `vault edit {question_id}`")
                    raise typer.Exit(code=ExitCode.VALIDATION_FAILURE) from exc

    @app.command("rm")
    def rm_cmd(
        question_id: str = typer.Argument(..., metavar="ID"),
        hard: bool = typer.Option(False, "--hard"),
        force: bool = typer.Option(False, "--force"),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
    ) -> None:
        """Soft-delete (status=deprecated) by default; --hard removes the file."""
        loaded, _ = load_all(vault_dir)
        match = next((lq for lq in loaded if lq.id == question_id), None)
        if not match:
            console.print(f"[red]error[/red]: id not found: {question_id}")
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        if not hard:
            data = load_file(match.path)
            data["status"] = "deprecated"
            data["last_modified"] = _now()
            match.path.write_text(dump_str(data), encoding="utf-8")
            console.print(f"[yellow]deprecated[/yellow] {match.path}")
            return

        if bool(match.question.chains) and not force:
            console.print(f"[red]refusing[/red]: {question_id} is in chain {', '.join(chain.id for chain in match.question.chains or [])!r}; "
                          "pass --force if you really mean it")
            raise typer.Exit(code=ExitCode.USER_ABORTED)

        title = match.question.title
        confirm = typer.prompt(f"Type the full title to confirm hard delete of {question_id}")
        if confirm.strip() != title.strip():
            console.print("[yellow]aborted[/yellow]: title mismatch")
            raise typer.Exit(code=ExitCode.USER_ABORTED)
        match.path.unlink()
        console.print(f"[red]removed[/red] {match.path}")

    @app.command("restore")
    def restore_cmd(
        question_id: str = typer.Argument(..., metavar="ID"),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
    ) -> None:
        """Restore a deprecated question to status=published."""
        loaded, _ = load_all(vault_dir)
        match = next((lq for lq in loaded if lq.id == question_id), None)
        if not match:
            console.print(f"[red]error[/red]: id not found: {question_id}")
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)
        data = load_file(match.path)
        data["status"] = "published"
        data["last_modified"] = _now()
        match.path.write_text(dump_str(data), encoding="utf-8")
        console.print(f"[green]restored[/green] {match.path}")

    @app.command("renumber")
    def renumber_cmd(
        path: Path = typer.Argument(..., help="Question file whose ID is already taken."),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
    ) -> None:
        """Give a new question the next free ID after a clash with another branch.

        Takes a file path because both questions have the same ID. Only drafts
        can be renumbered; published IDs are permanent.
        """
        data = load_file(path)
        if data.get("status") != "draft":
            console.print("[red]refusing[/red]: only drafts can be renumbered.")
            raise typer.Exit(code=ExitCode.USER_ABORTED)
        old_id, new_id = data["id"], _new_question_id(data["track"], vault_dir)
        now = _now()
        data["id"] = new_id
        data["last_modified"] = now
        new_path = path.with_name(f"{new_id}.yaml")
        new_path.write_text(dump_str(data), encoding="utf-8")
        path.unlink()
        _append_registry({
            "id": new_id, "created_at": now, "created_by": _git_user_email() or "unknown",
        })
        console.print(f"[green]renumbered[/green] {old_id} → {new_id}")
        console.print(f"  [cyan]{new_path}[/cyan]")

    @app.command("mark-exemplar")
    def mark_exemplar_cmd(
        question_id: str = typer.Argument(..., metavar="ID"),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
    ) -> None:
        """Promote a question to the curated exemplar pool.

        Refuses unless provenance is ``human`` or
        ``llm-then-human-edited`` with a verified ``human_reviewed`` record. For external PRs, CI gates on a
        maintainer-approval label ``exemplar-approved``.
        """
        loaded, _ = load_all(vault_dir)
        match = next((lq for lq in loaded if lq.id == question_id), None)
        if not match:
            console.print(f"[red]error[/red]: id not found: {question_id}")
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        prov = match.question.provenance
        if prov == "human":
            pass  # eligible
        elif prov == "llm-then-human-edited":
            review = match.question.human_reviewed
            if review is None or review.status != "verified" or not review.by or not review.date:
                console.print(
                    "[red]refusing[/red]: llm-then-human-edited requires "
                    "human_reviewed to record verified status, reviewer, and date."
                )
                raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)
        else:
            console.print(
                f"[red]refusing[/red]: provenance={prov!r} is not exemplar-eligible "
                "(must be 'human' or 'llm-then-human-edited' with a verified human review)."
            )
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        exemplars_root = vault_dir / "exemplars"
        rel = match.path.relative_to(vault_dir / "questions")
        target = exemplars_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)

        result = subprocess.run(
            ["git", "mv", str(match.path), str(target)], check=False, capture_output=True,
        )
        if result.returncode != 0:
            shutil.move(str(match.path), str(target))
        console.print(f"[green]marked as exemplar[/green]: {target}")
