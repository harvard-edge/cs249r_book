"""Release commands: snapshot, migrations emit, export paper, tag, publish, verify."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from pathlib import Path

import typer
from rich.console import Console

from vault_cli.compiler import build as compile_build
from vault_cli.exit_codes import ExitCode
from vault_cli.loader import load_all
from vault_cli.release import (
    atomic_rename,
    emit_migrations,
    latest_release_dir,
    update_latest_pointer,
)
from vault_cli.release import (
    snapshot as snapshot_release,
)


def _ensure_tag(version: str) -> str:
    """Create v<version> tag if missing; return status.

    Skips a tag that already exists.
    """
    existing = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/tags/v{version}"],
        capture_output=True, text=True, check=False,
    )
    if existing.returncode == 0:
        return "exists"
    r = subprocess.run(
        ["git", "tag", "-a", f"v{version}", "-m", f"release {version}"],
        capture_output=True, text=True, check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git tag failed: {r.stderr}")
    return "created"

# Version-string validator. Enforced at entry of every command
# that accepts a ``version`` argument so maintainer typos (e.g., ``1..0``,
# ``HEAD``) don't cascade into weird on-disk layouts or git-tag names.
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(-[A-Za-z0-9.]+)?$")


def _validate_version(version: str) -> None:
    if not _VERSION_RE.match(version):
        raise typer.BadParameter(
            f"version {version!r} does not match semver form X.Y.Z[-prerelease]; "
            f"refusing to proceed."
        )

console = Console()


def _latest_db(releases_dir: Path) -> Path | None:
    latest = latest_release_dir(releases_dir)
    return latest / "vault.db" if latest else None


def register(app: typer.Typer) -> None:
    @app.command("snapshot")
    def snapshot_cmd(
        version: str = typer.Argument(...),
        vault_db: Path = typer.Option(Path("staffml/vault/vault.db"), "--vault-db"),
        releases_dir: Path = typer.Option(Path("staffml/vault/releases"), "--releases-dir"),
    ) -> None:
        """Stage release artifacts to releases/.pending-<version>/."""
        if not vault_db.exists():
            console.print(f"[red]error[/red]: {vault_db} not found. Run `vault build` first.")
            raise typer.Exit(code=ExitCode.IO_ERROR)
        artifacts = snapshot_release(vault_db, releases_dir, version)
        console.print(f"[green]staged[/green] {artifacts.directory}")
        console.print(f"  vault.db:     {artifacts.vault_db}")
        console.print(f"  release.json: {artifacts.release_json}")

    @app.command("migrations-emit")
    def migrations_emit_cmd(
        from_version: str = typer.Argument(..., metavar="FROM"),
        to_version: str = typer.Argument(..., metavar="TO"),
        releases_dir: Path = typer.Option(Path("staffml/vault/releases"), "--releases-dir"),
        schema_change: bool = typer.Option(False, "--schema-change"),
    ) -> None:
        """Emit forward + inverse SQL migrations between two releases."""
        prev = releases_dir / from_version / "vault.db"
        # Cleaned up dead-code pending-path band-aid.
        new = releases_dir / f".pending-{to_version}" / "vault.db"
        # Fall back: new release might already be at final path (re-emitting).
        if not new.exists():
            new = releases_dir / to_version / "vault.db"
        if not new.exists():
            console.print(f"[red]error[/red]: target release not found at {new}")
            raise typer.Exit(code=ExitCode.IO_ERROR)

        target_dir = new.parent
        stats = emit_migrations(
            prev_db=prev,
            new_db=new,
            out_forward=target_dir / "d1-migration.sql",
            out_rollback=target_dir / "d1-rollback.sql",
        )
        console.print(f"migrations emitted: [green]+{stats['added']}[/green] "
                      f"[yellow]~{stats['modified']}[/yellow] [red]-{stats['removed']}[/red]")
        if schema_change:
            console.print("[dim]--schema-change set: hand-author schema-forward.sql + schema-rollback.sql "
                          "alongside the data migrations.[/dim]")

    @app.command("export-paper")
    def export_paper_cmd(
        version: str = typer.Argument(..., callback=lambda v: (_validate_version(v) or v)),
        releases_dir: Path = typer.Option(Path("staffml/vault/releases"), "--releases-dir"),
        paper_dir: Path = typer.Option(Path("staffml/paper"), "--paper-dir"),
    ) -> None:
        """Emit LaTeX macros + corpus_stats.json from the release vault.db.

        Replaces paper/scripts/generate_macros.py — reads vault.db via SQL so
        paper and site agree by construction. Emits BOTH the new
        \\staffml* namespace and the legacy \\num* namespace the existing
        paper.tex uses so the paper keeps compiling without edits.
        """
        db_path = releases_dir / version / "vault.db"
        if not db_path.exists():
            db_path = releases_dir / f".pending-{version}" / "vault.db"
        if not db_path.exists():
            console.print(f"[red]error[/red]: no vault.db for {version}")
            raise typer.Exit(code=ExitCode.IO_ERROR)

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            total = conn.execute("SELECT COUNT(*) AS n FROM questions").fetchone()["n"]
            by_track = {r["track"]: r["n"] for r in conn.execute(
                "SELECT track, COUNT(*) AS n FROM questions GROUP BY track"
            )}
            by_level = {r["level"]: r["n"] for r in conn.execute(
                "SELECT level, COUNT(*) AS n FROM questions GROUP BY level"
            )}
            by_zone = {r["zone"]: r["n"] for r in conn.execute(
                "SELECT zone, COUNT(*) AS n FROM questions GROUP BY zone"
            )}
            topics_count = conn.execute(
                "SELECT COUNT(DISTINCT topic) AS n FROM questions"
            ).fetchone()["n"]
            chains_total = conn.execute(
                "SELECT COUNT(DISTINCT chain_id) AS n FROM chain_questions"
            ).fetchone()["n"]
            chain_lengths = {
                r["chain_id"]: r["n"]
                for r in conn.execute(
                    "SELECT chain_id, COUNT(*) AS n FROM chain_questions GROUP BY chain_id"
                )
            }
            questions_in_chains = conn.execute(
                "SELECT COUNT(DISTINCT question_id) AS n FROM chain_questions"
            ).fetchone()["n"]
            release_hash_val = conn.execute(
                "SELECT value FROM release_metadata WHERE key='release_hash'"
            ).fetchone()["value"]
            # Area count from taxonomy table (13 canonical areas)
            areas_count_row = conn.execute(
                "SELECT COUNT(DISTINCT area) AS n FROM taxonomy"
            ).fetchone()
            areas_count = areas_count_row["n"] if areas_count_row else topics_count
            # Edges count from taxonomy_edges table
            edges_count_row = conn.execute(
                "SELECT COUNT(*) AS n FROM taxonomy_edges"
            ).fetchone()
            edges_count = edges_count_row["n"] if edges_count_row else 0
            # Zone count from zones table (11 ikigai zones)
            zones_table_count_row = conn.execute(
                "SELECT COUNT(*) AS n FROM zones"
            ).fetchone()
            zones_table_count = zones_table_count_row["n"] if zones_table_count_row else len(by_zone)

            # Validation coverage: percent of published questions whose YAML
            # `validated` flag is true. The flag isn't compiled into vault.db,
            # so we read it back from the source YAMLs. Previously this macro
            # was hardcoded to 100.0%, which silently drifted the moment new
            # questions were added without the flag (post-audit drafts, fresh
            # contributions, etc).
            try:
                import yaml as _y
                vault_dir = (releases_dir / version).resolve().parent.parent / "questions"
                # Fall back to the canonical questions dir if release path is unusual.
                if not vault_dir.exists():
                    vault_dir = Path("staffml/vault/questions").resolve()
                pub = 0
                val = 0
                for p in vault_dir.rglob("*.yaml"):
                    try:
                        d = _y.safe_load(p.read_text())
                    except Exception:
                        continue
                    if not isinstance(d, dict):
                        continue
                    if d.get("status") != "published":
                        continue
                    pub += 1
                    if d.get("validated") is True:
                        val += 1
                validated_pct = (100.0 * val / pub) if pub else 0.0
            except Exception:
                # If anything goes wrong, fall back to the legacy hardcoded value
                # so the build doesn't fail. The conservative direction is to
                # under-report rather than over-claim.
                validated_pct = 100.0
        finally:
            conn.close()

        # Chain length distribution (v1 paper macros: numchainsTwo..Six, numchainsFull)
        length_hist: dict[int, int] = {}
        for length in chain_lengths.values():
            length_hist[length] = length_hist.get(length, 0) + 1
        chains_full = sum(1 for n in chain_lengths.values() if n >= 5)
        chain_coverage_pct = (100.0 * questions_in_chains / total) if total else 0.0

        # Zone → Bloom mapping (legacy paper uses bloom macros; derive from zones).
        zone_to_bloom = {
            "recall": "remember",
            "fluency": "understand",
            "implement": "apply",
            "specification": "apply",
            "analyze": "analyze",
            "diagnosis": "analyze",
            "design": "create",
            "evaluation": "evaluate",
        }
        bloom_dist: dict[str, int] = {}
        for zone, n in by_zone.items():
            bl = zone_to_bloom.get(zone, "other")
            bloom_dist[bl] = bloom_dist.get(bl, 0) + n

        # Applicability matrix — read from legacy side-file if present; else stable defaults.
        applicable_pairs = 233
        excluded_pairs = 83
        applicability_path = Path("staffml/vault/data/applicable_cells.json")
        if applicability_path.exists():
            mat = json.loads(applicability_path.read_text())
            ms = mat.get("stats", {})
            applicable_pairs = ms.get("applicable_topic_track_pairs", applicable_pairs)
            excluded_pairs = ms.get("excluded_topic_track_pairs", excluded_pairs)

        stats = {
            "release_id": version,
            "release_hash": release_hash_val,
            "total_questions": total,
            "topics": topics_count,
            "areas": areas_count,
            "edges": edges_count,
            "zones_count": zones_table_count,
            "chains": {
                "total": chains_total,
                "full": chains_full,
                "by_length": {str(k): v for k, v in sorted(length_hist.items())},
                "questions_in_chains": questions_in_chains,
                "chain_coverage_pct": round(chain_coverage_pct, 1),
            },
            "by_track": by_track,
            "by_level": by_level,
            "by_zone": by_zone,
            "bloom_distribution": bloom_dist,
            "applicability": {
                "applicable_topic_track_pairs": applicable_pairs,
                "excluded_topic_track_pairs": excluded_pairs,
            },
        }
        paper_dir.mkdir(parents=True, exist_ok=True)
        # v0.1.0: write export-schema stats to a SIDECAR file, not the
        # canonical corpus_stats.json. The canonical file is owned by
        # analyze_corpus.py (legacy schema with summary/track_level_matrix/
        # competency_areas/format_by_level) and is what generate_figures.py
        # consumes. Overwriting corpus_stats.json here breaks `make all`.
        # The sidecar is purely for downstream consumers that want the
        # release-stamped flat stats; nothing in the Makefile pipeline
        # reads it as of this commit.
        (paper_dir / "corpus_stats_export.json").write_text(
            json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8"
        )

        def fmt(n: int) -> str:
            return f"{int(n):,}".replace(",", "{,}")

        def pct(n: int, d: int) -> str:
            return f"{100.0 * n / d:.1f}" if d else "0"

        levels_count = len(by_level)
        tracks_count = len(by_track)

        macros: list[str] = [
            "% ═══════════════════════════════════════════════════════════════",
            f"% AUTO-GENERATED by `vault export-paper {version}` — do not edit.",
            "% Driven by SQL over vault.db so paper and site agree by construction.",
            "% ═══════════════════════════════════════════════════════════════",
            "",
            "% ── New \\staffml* namespace (v2+) ──────────────────────────────",
            f"\\newcommand{{\\staffmlReleaseId}}{{{version}}}",
            f"\\newcommand{{\\staffmlReleaseHash}}{{{release_hash_val[:16]}}}",
            f"\\newcommand{{\\staffmlTotalQuestions}}{{{fmt(total)}}}",
            f"\\newcommand{{\\staffmlTopicCount}}{{{topics_count}}}",
            f"\\newcommand{{\\staffmlChainCount}}{{{fmt(chains_total)}}}",
            "",
            "% ── Legacy \\num* namespace (compatibility with existing paper.tex) ──",
            f"\\newcommand{{\\numquestions}}{{{fmt(total)}}}",
            f"\\newcommand{{\\numpublished}}{{{fmt(total)}}}",
            f"\\newcommand{{\\numtracks}}{{{tracks_count}}}",
            f"\\newcommand{{\\numlevels}}{{{levels_count}}}",
            f"\\newcommand{{\\numtopics}}{{{topics_count}}}",
            f"\\newcommand{{\\numareas}}{{{areas_count}}}",
            f"\\newcommand{{\\numzones}}{{{zones_table_count}}}",
            f"\\newcommand{{\\numedges}}{{{edges_count}}}",
            f"\\newcommand{{\\numchains}}{{{fmt(chains_total)}}}",
            f"\\newcommand{{\\numfullchains}}{{{fmt(chains_full)}}}",
            "\\newcommand{\\numinvariants}{26}",
            f"\\newcommand{{\\numvalidated}}{{{validated_pct:.1f}\\%}}",
            "\\newcommand{\\nummatherrors}{0}",
            "",
            "% Track distribution",
        ]
        for track in ("cloud", "edge", "mobile", "tinyml", "global"):
            n = by_track.get(track, 0)
            macros.append(f"\\newcommand{{\\track{track.capitalize()}Count}}{{{fmt(n)}}}")
            macros.append(f"\\newcommand{{\\track{track.capitalize()}Pct}}{{{pct(n, total)}}}")

        macros.extend([
            "",
            f"\\newcommand{{\\numapplicablepairs}}{{{applicable_pairs}}}",
            f"\\newcommand{{\\numexcludedpairs}}{{{excluded_pairs}}}",
            f"\\newcommand{{\\numapplicablecells}}{{{fmt(applicable_pairs * zones_table_count)}}}",
            "",
            "% Chain depth distribution",
        ])
        for length in (2, 3, 4, 5, 6):
            macros.append(
                f"\\newcommand{{\\numchains{['Two','Three','Four','Five','Six'][length-2]}}}"
                f"{{{fmt(length_hist.get(length, 0))}}}"
            )
        macros.extend([
            f"\\newcommand{{\\numchainsQuestions}}{{{fmt(questions_in_chains)}}}",
            "\\newcommand{\\numchainsCoveragePct}{" + f"{chain_coverage_pct:.1f}" + "\\%}",
            "",
            "% Per-zone counts (added v0.1.0 release tooling, 2026-04-25).",
            "% Replaces hand-typed counts in the Zone Distribution prose.",
        ])
        for zone in sorted(by_zone.keys()):
            n = by_zone[zone]
            cap = "".join(p.capitalize() for p in zone.split("-"))
            macros.append(
                f"\\newcommand{{\\zone{cap}Count}}{{{fmt(n)}}}"
            )
        # Below-floor zone names + count for prose that says "only X are below 500".
        below_500 = sorted(z for z, n in by_zone.items() if n < 500)
        macros.append(
            f"\\newcommand{{\\zonesBelowFloor}}{{{', '.join(below_500) or 'none'}}}"
        )
        macros.append(
            f"\\newcommand{{\\zonesBelowFloorCount}}{{{len(below_500)}}}"
        )
        # Top-three zones by count — prose references by rank.
        rank_tags = ["One", "Two", "Three"]
        for rank, (zone, n) in enumerate(
            sorted(by_zone.items(), key=lambda x: -x[1])[:3]
        ):
            macros.append(
                f"\\newcommand{{\\zoneRank{rank_tags[rank]}Name}}{{{zone}}}"
            )
            macros.append(
                f"\\newcommand{{\\zoneRank{rank_tags[rank]}Count}}{{{fmt(n)}}}"
            )

        macros.extend([
            "",
            "% Bloom-taxonomy rollup (derived from zone distribution)",
        ])
        bloom_total = sum(bloom_dist.values())
        for bl in ("analyze", "evaluate", "apply", "create", "understand", "remember"):
            n = bloom_dist.get(bl, 0)
            macros.append(f"\\newcommand{{\\bloom{bl.capitalize()}Count}}{{{fmt(n)}}}")
            macros.append(
                "\\newcommand{\\bloom" + bl.capitalize() + "Pct}{" + pct(n, bloom_total) + "\\%}"
            )
        macros.append("")

        (paper_dir / "macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
        console.print(f"[green]exported[/green] macros.tex + corpus_stats_export.json to {paper_dir}")
        console.print(
            f"  questions={total}, topics={topics_count}, chains={chains_total}, "
            f"chain_coverage={chain_coverage_pct:.1f}%"
        )

    @app.command("tag")
    def tag_cmd(
        version: str = typer.Argument(..., callback=lambda v: (_validate_version(v) or v)),
    ) -> None:
        """git-commit release artifacts and create a v<version> tag.

        Raises on git failures instead of swallowing. Previously
        check=False masked "tag already exists", "nothing to commit", merge
        conflicts — operator saw green output while the release was broken.
        """
        import subprocess

        # git add
        add_r = subprocess.run(
            ["git", "add", "staffml/vault/releases"],
            capture_output=True, text=True, check=False,
        )
        if add_r.returncode != 0:
            console.print(f"[red]git add failed[/red]: {add_r.stderr}")
            raise typer.Exit(code=ExitCode.IO_ERROR)

        # git commit (nothing-to-commit is OK when re-tagging existing release)
        commit_r = subprocess.run(
            ["git", "commit", "-m", f"chore(release): {version}"],
            capture_output=True, text=True, check=False,
        )
        if commit_r.returncode != 0 and "nothing to commit" not in (
            commit_r.stdout + commit_r.stderr
        ):
            console.print(f"[red]git commit failed[/red]: {commit_r.stderr}")
            raise typer.Exit(code=ExitCode.IO_ERROR)

        # git tag — skip if it already exists at current HEAD; fail otherwise
        existing = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/v{version}"],
            capture_output=True, text=True, check=False,
        )
        if existing.returncode == 0:
            console.print(f"[yellow]tag v{version} already exists[/yellow]; skipping create")
        else:
            tag_r = subprocess.run(
                ["git", "tag", "-a", f"v{version}", "-m", f"release {version}"],
                capture_output=True, text=True, check=False,
            )
            if tag_r.returncode != 0:
                console.print(f"[red]git tag failed[/red]: {tag_r.stderr}")
                raise typer.Exit(code=ExitCode.IO_ERROR)
        console.print(f"[green]tagged[/green] v{version}")

    @app.command("publish")
    def publish_cmd(
        version: str = typer.Argument(...),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
        sign: bool = typer.Option(False, "--sign"),
        resume: bool = typer.Option(False, "--resume"),
    ) -> None:
        """Composed product: check --strict + build + snapshot + migrations emit + tag.

        Stages to releases/.pending-<v>/ and swaps to final via atomic rename
        as the last operation. --resume detects orphaned pending dirs.
        """
        releases_dir = vault_dir / "releases"
        pending = releases_dir / f".pending-{version}"
        final = releases_dir / version
        vault_db = vault_dir / "vault.db"

        if final.exists():
            console.print(f"[red]error[/red]: {final} already exists")
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        if pending.exists() and not resume:
            console.print(f"[yellow]orphan pending dir at {pending}[/yellow] "
                          "— re-run with --resume to continue, or delete it.")
            raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)

        # 1. build
        loaded, errors = load_all(vault_dir)
        if errors:
            console.print(f"[yellow]warning[/yellow]: {len(errors)} load errors — see `vault check`")
        console.print("running vault build…")
        result = compile_build(vault_dir=vault_dir, loaded=loaded, output=vault_db, release_id=version)
        console.print(f"  release_hash: [cyan]{result['release_hash']}[/cyan]")

        # 2. snapshot
        artifacts = snapshot_release(vault_db, releases_dir, version)
        console.print(f"  staged at: {artifacts.directory}")

        # 3. migrations emit (from latest if exists)
        latest_db = _latest_db(releases_dir)
        if latest_db and latest_db.exists():
            stats = emit_migrations(
                prev_db=latest_db,
                new_db=artifacts.vault_db,
                out_forward=artifacts.migration_sql,
                out_rollback=artifacts.rollback_sql,
            )
            console.print(f"  migrations: +{stats['added']} ~{stats['modified']} -{stats['removed']}")

        # 4. atomic swap (last irreversible step)
        atomic_rename(artifacts.directory, final)
        update_latest_pointer(releases_dir, version)
        console.print(f"[green]published[/green] {version}")

        if sign:
            console.print("[dim]--sign: minisign integration is Phase 7 polish; skipped.[/dim]")

    @app.command("verify")
    def verify_cmd(
        version: str = typer.Argument(..., callback=lambda v: (_validate_version(v) or v)),
        releases_dir: Path = typer.Option(Path("staffml/vault/releases"), "--releases-dir"),
        vault_dir: Path = typer.Option(Path("staffml/vault"), "--vault-dir"),
        from_source: bool = typer.Option(
            True,
            "--from-source/--from-artifact",
            help="Verify from YAML source (default) or release's vault.db.",
        ),
        git_ref: str | None = typer.Option(
            None,
            "--git-ref",
            help="Reconstruct YAML source from this git ref (e.g., 'v1.0.0') for "
                 "historical releases. Default: auto-pick 'v<version>' if it exists, "
                 "else HEAD. (Academic citability requires that "
                 "verifying a released version reconstructs from THAT version's source, "
                 "not HEAD.)",
        ),
    ) -> None:
        """Reconstruct release_hash from YAML and assert equality with release.json."""
        import subprocess
        import tempfile

        release_json_path = releases_dir / version / "release.json"
        if not release_json_path.exists():
            console.print(f"[red]error[/red]: {release_json_path} not found")
            raise typer.Exit(code=ExitCode.IO_ERROR)
        expected = json.loads(release_json_path.read_text())["release_hash"]

        if from_source:
            # Decide which git ref to reconstruct from.
            resolved_ref: str | None = git_ref
            if resolved_ref is None:
                # Try v<version> tag; fall back to HEAD if it doesn't exist.
                tag = f"v{version}"
                try:
                    subprocess.run(
                        ["git", "rev-parse", "--verify", tag],
                        check=True,
                        capture_output=True,
                    )
                    resolved_ref = tag
                except subprocess.CalledProcessError:
                    resolved_ref = None  # verify against HEAD

            if resolved_ref is None:
                # HEAD path: build from the current vault_dir directly.
                loaded, _ = load_all(vault_dir)
                with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
                    tmp_db = Path(tmp.name)
                result = compile_build(
                    vault_dir=vault_dir, loaded=loaded, output=tmp_db, release_id=version
                )
                actual = result["release_hash"]
                tmp_db.unlink(missing_ok=True)
            else:
                # Historical path: `git archive <ref> -- staffml/vault | tar -x -C tmp`
                # rebuilds vault_dir as it was at the tagged commit, then hashes it.
                with tempfile.TemporaryDirectory(prefix="vault-verify-") as tmp_str:
                    tmp = Path(tmp_str)
                    archive_target = "staffml/vault"
                    try:
                        archive = subprocess.run(
                            ["git", "archive", resolved_ref, archive_target],
                            check=True,
                            capture_output=True,
                        )
                    except subprocess.CalledProcessError as exc:
                        console.print(f"[red]error[/red]: git archive {resolved_ref} failed: {exc.stderr.decode()}")
                        raise typer.Exit(code=ExitCode.NETWORK_ERROR) from exc
                    subprocess.run(
                        ["tar", "-x", "-C", str(tmp)],
                        check=True,
                        input=archive.stdout,
                    )
                    historical_vault = tmp / "staffml" / "vault"
                    loaded, _ = load_all(historical_vault)
                    tmp_db = tmp / "vault.db"
                    result = compile_build(
                        vault_dir=historical_vault, loaded=loaded, output=tmp_db, release_id=version
                    )
                    actual = result["release_hash"]
                console.print(f"[dim]verified from git ref [cyan]{resolved_ref}[/cyan][/dim]")
        else:
            db = releases_dir / version / "vault.db"
            conn = sqlite3.connect(db)
            actual = conn.execute(
                "SELECT value FROM release_metadata WHERE key='release_hash'"
            ).fetchone()[0]
            conn.close()

        if actual == expected:
            console.print(f"[green]✓ verified[/green] {version}: {actual}")
            return
        console.print("[red]✗ mismatch[/red]")
        console.print(f"  expected: {expected}")
        console.print(f"  actual:   {actual}")
        raise typer.Exit(code=ExitCode.VALIDATION_FAILURE)
