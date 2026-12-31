"""
TinyTorch Update Command

Check for updates using GitHub API and perform in-place updates.
Uses tinytorch-v* tags to determine latest version.

IMPORTANT: This command preserves student work during updates:
- modules/          (student notebooks in progress)
- tinytorch/core/   (student implementations)
- .tito/            (progress tracking)
- .venv/            (virtual environment)
"""

from __future__ import annotations

from rich.markup import escape
import subprocess
from ...core import timeouts
import shutil
import tempfile
import json
import os
import sys
import re
from datetime import datetime
from pathlib import Path
from argparse import ArgumentParser, Namespace
from typing import Optional, Tuple, List, Dict, Any

from ..base import BaseCommand


def not_a_tinytorch_install(root: Path) -> Optional[str]:
    """Why ``root`` is not a TinyTorch install `tito system update` may modify, or None.

    The project root is simply the nearest folder with a pyproject.toml, so
    run from inside some other project it would be that project, and the
    update would replace its src/ and tests/. Identity comes from
    pyproject.toml's project name, read with a TOML parser (without one, tito
    refuses rather than guess). A name other than tinytorch is final. When
    the file gives no name (missing, invalid, empty, or cut off by an
    interrupted update), only an update in progress may vouch for the
    folder: its marker, saying tinytorch. An old install.json stamp is not
    enough, since it may predate whatever the folder holds now. The tito/ and
    tinytorch/ folders must exist either way.
    """
    from ...core.safe_io import read_json
    from ...core.version import pyproject_identity, toml_parser
    root = Path(root)
    if toml_parser() is None:
        return "tito cannot read pyproject.toml on this Python; run: pip install tomli"
    _, name = pyproject_identity(root / "pyproject.toml")
    if name is not None and name != "tinytorch":
        return f"its pyproject.toml belongs to the project {name!r}"
    if name is None:
        marker, _ = read_json(root / ".tito" / UpdateCommand.IN_PROGRESS_MARKER)
        if not (isinstance(marker, dict) and marker.get("project") == "tinytorch"):
            return ("its pyproject.toml names no project, and no TinyTorch update is in progress "
                    "(restore pyproject.toml, or reinstall)")
    missing = [d for d in ("tito", "tinytorch") if not (root / d).is_dir()]
    if missing:
        return f"it has no {' or '.join(d + '/' for d in missing)} folder"
    return None


class UpdateCommand(BaseCommand):
    """Check for and install TinyTorch updates."""

    REPO = "harvard-edge/cs249r_book"
    REPO_URL = f"https://github.com/{REPO}.git"
    TAGS_API = f"https://api.github.com/repos/{REPO}/tags?per_page=100"
    TAG_PREFIX = "tinytorch-v"
    BRANCH = "main"
    SPARSE_PATH = "tinytorch"

    # Directories/files to UPDATE (overwrite with new version)
    UPDATE_DIRS = [
        "src",           # Module source notebooks
        "tito",          # CLI tool
        "tests",         # Test suites
        "milestones",    # Milestone scripts
        "datasets",      # Sample datasets
        "bin",           # Entry point scripts
    ]
    # Files that say which version is installed. They must be in the download
    # (checked before anything changes) and are copied after every other file.
    VERSION_FILES = [
        "pyproject.toml",
        "tinytorch/__init__.py",
    ]
    UPDATE_FILES = [
        "requirements.txt",
        "settings.ini",
        "README.md",
        "LICENSE",
    ]

    # Directories/files to PRESERVE (never overwrite)
    PRESERVE_DIRS = [
        "modules",       # Student work in progress
        ".venv",         # Virtual environment
        ".tito",         # Progress tracking
    ]
    PRESERVE_FILES = [
        "progress.json",  # Legacy progress file
    ]

    # Special handling for tinytorch/ package
    # We update __init__.py but preserve core/*.py (student implementations)

    # Written to .tito/ before the first file of the install changes, and
    # removed only after every step, pip included, has succeeded. While it
    # exists the install counts as not up to date whatever its version files
    # say, so a failed or interrupted update is finished by running
    # `tito system update` again.
    IN_PROGRESS_MARKER = "update-in-progress.json"
    # Held (via safe_io.locked) for a whole update, so two updates never
    # interleave or clear each other's marker. Never the marker itself.
    UPDATE_LOCK = "system-update"

    # _run_update outcomes
    UPDATED, FAILED, CLEANUP_FAILED = "updated", "failed", "cleanup-failed"

    @property
    def name(self) -> str:
        return "update"

    @property
    def description(self) -> str:
        return "Check for and install updates"

    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add update subcommands."""
        parser.add_argument(
            '--check',
            action='store_true',
            help='Only check for updates, do not install'
        )
        parser.add_argument(
            '--yes', '-y',
            action='store_true',
            help='Skip confirmation prompt'
        )

    @staticmethod
    def _parse_version_tuple(v: str) -> Tuple[int, ...]:
        """Extract numeric components for semver comparison, e.g. '0.1.13' -> (0, 1, 13)."""
        nums = re.findall(r'\d+', v)
        return tuple(int(n) for n in nums) if nums else (0,)

    def _get_current_version(self) -> str:
        """The installed version, read from text: importing tinytorch would run the
        student's code, and a bug there must not stop the update that repairs it."""
        from ...core.version import tinytorch_version
        return tinytorch_version(self.config.project_root) or "unknown"

    def _extract_best_tag(self, tags: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
        """Find the semver-highest tinytorch-v* tag from a tag list."""
        candidates = []
        for tag in tags:
            tag_name = tag.get('name', '')
            if tag_name.startswith(self.TAG_PREFIX):
                version = tag_name[len(self.TAG_PREFIX):]
                parsed = self._parse_version_tuple(version)
                if parsed != (0,):
                    candidates.append((parsed, version, tag_name))

        if not candidates:
            return None, None

        # Sort descending by parsed version tuple
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2]

    def _get_latest_version(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Fetch the latest tinytorch-v* tag from GitHub API.
        Returns (version_string, tag_name) or (None, None) on error.
        Uses curl for reliability across platforms (avoids SSL issues).
        """
        try:
            # Use curl for reliability (handles SSL better than urllib on macOS)
            result = subprocess.run(
                ['curl', '-fsSL', '--max-time', '10', self.TAGS_API],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=timeouts.QUICK
            )

            if result.returncode != 0:
                return self._get_latest_version_urllib()

            tags = json.loads(result.stdout)
            if not isinstance(tags, list):
                return self._get_latest_version_urllib()

            return self._extract_best_tag(tags)

        except json.JSONDecodeError:
            return None, None
        except FileNotFoundError:
            # curl not found, fall back to urllib
            return self._get_latest_version_urllib()
        except Exception as e:
            self.console.print(f"[dim]Error checking updates: {escape(str(e))}[/dim]")
            return None, None

    def _get_latest_version_urllib(self) -> Tuple[Optional[str], Optional[str]]:
        """Fallback using urllib if curl is not available."""
        import urllib.request
        import ssl

        try:
            # Always verify TLS. certifi's CA bundle fixes the macOS
            # python.org-installer case (no system certs) without ever
            # disabling verification; on failure we report that the update
            # check could not run instead of trusting an unverified server.
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()

            req = urllib.request.Request(
                self.TAGS_API,
                headers={'User-Agent': 'TinyTorch-CLI'}
            )

            with urllib.request.urlopen(req, timeout=10, context=ctx) as response:
                tags = json.loads(response.read().decode('utf-8'))

            if not isinstance(tags, list):
                return None, None

            return self._extract_best_tag(tags)
        except Exception as e:
            self.console.print(f"[dim]Couldn't check for updates: {escape(str(e))}[/dim]")
            return None, None

    def _compare_versions(self, current: str, latest: str) -> int:
        """
        Compare version strings.
        Returns: -1 if current < latest, 0 if equal, 1 if current > latest
        """
        try:
            current_parts = self._parse_version_tuple(current)
            latest_parts = self._parse_version_tuple(latest)

            if current_parts < latest_parts:
                return -1
            elif current_parts > latest_parts:
                return 1
            return 0
        except (ValueError, AttributeError):
            # If parsing fails, assume update needed if versions differ
            return -1 if current != latest else 0

    def _create_backup(self) -> Optional[Path]:
        """Create timestamped backup of student progress and work before updating."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_root = self.config.project_root / ".tito" / "backups" / f"pre_update_{timestamp}"
            backup_root.mkdir(parents=True, exist_ok=True)

            # Backup .tito state (progress, milestones, config)
            tito_dir = self.config.project_root / ".tito"
            for state_file in ["progress.json", "milestones.json", "config.json", "exports.json", "install.json"]:
                src_file = tito_dir / state_file
                if src_file.exists():
                    shutil.copy2(src_file, backup_root / state_file)

            # Backup student modules
            student_modules = self.config.project_root / "modules"
            if student_modules.exists():
                shutil.copytree(student_modules, backup_root / "modules", dirs_exist_ok=True)

            # Backup student exported core
            student_core = self.config.project_root / "tinytorch" / "core"
            if student_core.exists():
                shutil.copytree(student_core, backup_root / "core", dirs_exist_ok=True)

            # Module 20 exports to a single file beside the packages
            olympics = self.config.project_root / "tinytorch" / "olympics.py"
            if olympics.exists():
                shutil.copy2(olympics, backup_root / "olympics.py")

            # Backup the exported Modules 14-19 (perf), and the shipped package
            # folders the update copies over, in case the student edited them
            for subpkg in ["perf", "extensions", "models"]:
                shipped = self.config.project_root / "tinytorch" / subpkg
                if shipped.exists():
                    shutil.copytree(shipped, backup_root / subpkg, dirs_exist_ok=True)

            try:
                rel_path = backup_root.relative_to(self.config.project_root)
                self.console.print(f"[dim]  ✓ Snapshot created at: {rel_path}[/dim]")
            except ValueError:
                self.console.print(f"[dim]  ✓ Snapshot created at: {backup_root}[/dim]")
            return backup_root
        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Could not create backup: {escape(str(e))}[/yellow]")
            return None

    def _download_latest(self, temp_dir: Path, tag_name: Optional[str] = None) -> bool:
        """
        Download latest TinyTorch to temp directory using git sparse checkout.
        Uses tag_name if provided, otherwise falls back to self.BRANCH.
        Returns True on success, False on failure.
        """
        try:
            repo_dir = temp_dir / "repo"
            clone_ref = tag_name or self.BRANCH

            # Clone with sparse checkout (minimal download)
            self.console.print(f"[dim]  Cloning repository (ref: {clone_ref})...[/dim]")
            result = subprocess.run(
                [
                    'git', 'clone',
                    '--depth', '1',
                    '--filter=blob:none',
                    '--sparse',
                    '--branch', clone_ref,
                    self.REPO_URL,
                    str(repo_dir)
                ],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=timeouts.NETWORK
            )

            if result.returncode != 0 and clone_ref != self.BRANCH:
                # If clone by tag ref failed, try fallback to self.BRANCH
                self.console.print(f"[dim]  Ref clone failed, falling back to {self.BRANCH}...[/dim]")
                result = subprocess.run(
                    [
                        'git', 'clone',
                        '--depth', '1',
                        '--filter=blob:none',
                        '--sparse',
                        '--branch', self.BRANCH,
                        self.REPO_URL,
                        str(repo_dir)
                    ],
                    capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=timeouts.NETWORK
                )

            if result.returncode != 0:
                self.console.print(f"[red]Git clone failed: {escape(str(result.stderr))}[/red]")
                return False

            # Set sparse checkout to only get tinytorch/
            self.console.print("[dim]  Fetching tinytorch files...[/dim]")
            result = subprocess.run(
                ['git', 'sparse-checkout', 'set', self.SPARSE_PATH],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                cwd=repo_dir,
                timeout=timeouts.NETWORK
            )

            if result.returncode != 0:
                self.console.print(f"[red]Sparse checkout failed: {escape(str(result.stderr))}[/red]")
                return False

            return True

        except subprocess.TimeoutExpired:
            self.console.print(f"[red]Download timed out after {timeouts.NETWORK}s. Nothing was changed.[/red]")
            self.console.print("[dim]Try again, or raise the limit: TITO_TIMEOUT_NETWORK=600[/dim]")
            return False
        except FileNotFoundError:
            self.console.print("[red]Error: git not found[/red]")
            return False
        except Exception as e:
            self.console.print(f"[red]Download error: {escape(str(e))}[/red]")
            return False

    def _update_directory(self, src: Path, dst: Path, name: str) -> bool:
        """Update a directory safely with staging and rollback support."""
        try:
            if not src.exists():
                return True

            if name == "tito":
                # Do not delete the running CLI package directory; overwrite in-place
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
                self.console.print(f"[dim]  ✓ Updated {name}/[/dim]")
                return True

            temp_backup = None
            if dst.exists():
                temp_backup = dst.with_name(f".{name}.bak_{os.getpid()}")
                if temp_backup.exists():
                    shutil.rmtree(temp_backup)
                dst.rename(temp_backup)

            try:
                shutil.copytree(src, dst)
                if temp_backup and temp_backup.exists():
                    shutil.rmtree(temp_backup)
                self.console.print(f"[dim]  ✓ Updated {name}/[/dim]")
                return True
            except Exception as copy_err:
                if temp_backup and temp_backup.exists():
                    if dst.exists():
                        shutil.rmtree(dst)
                    temp_backup.rename(dst)
                raise copy_err

        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Could not update {name}/: {escape(str(e))}[/yellow]")
            return False

    def _update_file(self, src: Path, dst: Path, name: str) -> bool:
        """Update a single file."""
        try:
            if src.exists():
                shutil.copy2(src, dst)
                self.console.print(f"[dim]  ✓ Updated {name}[/dim]")
            return True
        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Could not update {name}: {escape(str(e))}[/yellow]")
            return False

    def _update_tinytorch_package(self, src_pkg: Path, dst_pkg: Path) -> bool:
        """
        Update tinytorch/ package while preserving student implementations in core/.

        Updates:
        - core/__init__.py and perf/__init__.py
        - extensions/ and models/ (shipped, hand-written code)

        Preserves:
        - core/*.py (student implementations)
        """
        try:
            # tinytorch/__init__.py carries the version, so _commit_version
            # copies it at the end, only after everything else succeeded.

            # Update core/__init__.py and perf/__init__.py but NOT exported implementation files
            for subpkg in ["core", "perf"]:
                src_sub = src_pkg / subpkg
                dst_sub = dst_pkg / subpkg
                if src_sub.exists() and dst_sub.exists():
                    src_sub_init = src_sub / "__init__.py"
                    dst_sub_init = dst_sub / "__init__.py"
                    if src_sub_init.exists():
                        shutil.copy2(src_sub_init, dst_sub_init)
                        self.console.print(f"[dim]  ✓ Updated tinytorch/{subpkg}/__init__.py[/dim]")

            # Not exports: copy over the shipped files and keep any the student added.
            for subpkg in ["extensions", "models"]:
                if (src_pkg / subpkg).exists():
                    shutil.copytree(src_pkg / subpkg, dst_pkg / subpkg, dirs_exist_ok=True)
                    self.console.print(f"[dim]  ✓ Updated tinytorch/{subpkg}/[/dim]")

            return True
        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Could not update tinytorch package: {escape(str(e))}[/yellow]")
            return False

    def _reinstall_package(self) -> bool:
        """Reinstall the TinyTorch package in editable mode after update."""
        try:
            self.console.print("[dim]  Reinstalling TinyTorch in development mode...[/dim]")
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-e", "."],
                cwd=self.config.project_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeouts.INSTALL
            )
            if result.returncode == 0:
                self.console.print("[dim]  ✓ Reinstalled TinyTorch package[/dim]")
                return True
            else:
                self.console.print(
                    f"[yellow]  ⚠ Warning: Package reinstall returned code {result.returncode}: {result.stderr.strip()}[/yellow]"
                )
                return False
        except subprocess.TimeoutExpired:
            self.console.print(
                f"[yellow]  ⚠ pip did not finish within {timeouts.INSTALL}s and was stopped "
                "(raise the limit with TITO_TIMEOUT_INSTALL)[/yellow]")
            return False
        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Warning: Could not reinstall package: {escape(str(e))}[/yellow]")
            return False

    def _verify_completed_modules(self) -> None:
        """Verify student's completed modules still import cleanly after an update."""
        from ...core.progress import read_progress

        if not read_progress(self.config.project_root)[0]["completed_modules"]:
            return
        try:
            res = subprocess.run(
                [sys.executable, "-c", "import tinytorch; from tinytorch.core import *"],
                cwd=self.config.project_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15
            )
            if res.returncode != 0:
                self.console.print()
                self.console.print("[yellow]⚠️  Notice: Student core code may need inspection after this update.[/yellow]")
                self.console.print("[dim]Run 'tito module status' to review your modules.[/dim]")
            else:
                self.console.print("[dim]  ✓ Verified core package imports[/dim]")
        except Exception:
            pass

    def _marker_path(self) -> Path:
        return self.config.project_root / ".tito" / self.IN_PROGRESS_MARKER

    def _update_unfinished(self) -> bool:
        """True if an earlier update started changing files and never finished."""
        return self._marker_path().exists()

    def _missing_from_download(self, src_root: Path) -> List[str]:
        """Version files the download lacks. Checked before anything is changed."""
        return [rel for rel in self.VERSION_FILES if not (src_root / rel).is_file()]

    def _commit_version(self, src_root: Path, project_root: Path, version: Optional[str]) -> bool:
        """Copy the version-bearing files and stamp .tito/install.json.

        Run after every other file step succeeded. A failure part-way leaves
        the in-progress marker in place, so the next update redoes all of it.
        """
        from ...core.safe_io import atomic_copy, atomic_write_json
        try:
            for rel in self.VERSION_FILES:
                # Atomic: an interruption leaves the old file, never a truncated one.
                atomic_copy(src_root / rel, project_root / rel)
            atomic_write_json(project_root / ".tito" / "install.json", {
                "project": "tinytorch",
                "version": version,
                "updated_at": datetime.now().isoformat(),
            })
            self.console.print("[dim]  ✓ Version updated[/dim]")
            return True
        except Exception as e:
            self.console.print(f"[yellow]  ⚠ Could not record the new version: {escape(str(e))}[/yellow]")
            return False

    def _say_unfinished(self) -> None:
        self.console.print()
        self.console.print(
            "[yellow]The update did not finish. Your modules/, tinytorch/core/ and progress "
            "were not touched (a backup is in .tito/backups/). Fix the problem above and run "
            "`tito system update` again: it will finish the update.[/yellow]")

    def _run_update(self, tag_name: Optional[str] = None, latest_version: Optional[str] = None) -> str:
        """
        Perform in-place update while preserving student work.

        1. Download the new version to a temp directory and check it is complete
        2. Create a backup snapshot (no backup, no update)
        3. Write the in-progress marker
        4. Copy updateable directories/files and the tinytorch/ package files
        5. Copy the version files and stamp install.json
        6. Reinstall the pip package
        7. Remove the marker, then verify completed modules

        Steps 1-3 change nothing in the install, so a failure there needs no
        repair. From step 4 on, any failure stops the update with the marker
        left in place, and the next `tito system update` runs it again.

        Returns UPDATED, FAILED, or CLEANUP_FAILED (everything installed, but
        the marker could not be removed).
        """
        from ...core.safe_io import atomic_write_json
        project_root = self.config.project_root

        # Create temp directory for download
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Step 1: Download latest and check it before touching anything
            self.console.print()
            self.console.print("[bold]Downloading latest version...[/bold]")
            if not self._download_latest(temp_path, tag_name=tag_name):
                return self.FAILED

            # Source is the downloaded tinytorch/ subdirectory
            src_root = temp_path / "repo" / self.SPARSE_PATH

            if not src_root.exists():
                self.console.print("[red]Error: Downloaded files not found. Nothing was changed.[/red]")
                return self.FAILED
            missing = self._missing_from_download(src_root)
            if missing:
                self.console.print(
                    f"[red]Error: the download is incomplete (missing {', '.join(missing)}). "
                    "Nothing was changed.[/red]")
                return self.FAILED

            # Step 2: Create backup snapshot. Without one, the update does not start.
            self.console.print()
            self.console.print("[bold]Creating backup snapshot...[/bold]")
            if self._create_backup() is None:
                self.console.print("[red]Without a backup the update did not start. Nothing was changed.[/red]")
                return self.FAILED

            # Step 3: From here on the install changes; mark it in progress first.
            try:
                atomic_write_json(self._marker_path(), {
                    "project": "tinytorch",  # lets a retry recognize this install (see not_a_tinytorch_install)
                    "target_version": latest_version,
                    "started_at": datetime.now().isoformat(),
                })
            except OSError as e:
                self.console.print(f"[red]Could not write to .tito/ ({escape(str(e))}). Nothing was changed.[/red]")
                return self.FAILED

            # Step 4: Update directories, individual files, and the tinytorch/ package
            self.console.print()
            self.console.print("[bold]Updating files...[/bold]")
            success = True

            for dir_name in self.UPDATE_DIRS:
                src_dir = src_root / dir_name
                dst_dir = project_root / dir_name
                if not self._update_directory(src_dir, dst_dir, dir_name):
                    success = False

            for file_name in self.UPDATE_FILES:
                src_file = src_root / file_name
                dst_file = project_root / file_name
                if not self._update_file(src_file, dst_file, file_name):
                    success = False

            src_pkg = src_root / "tinytorch"
            dst_pkg = project_root / "tinytorch"
            if not self._update_tinytorch_package(src_pkg, dst_pkg):
                success = False

            # Steps 5-6: version files, then pip. Each runs only if everything
            # before it worked; any failure leaves the marker for the retry.
            if not success or not self._commit_version(src_root, project_root, latest_version):
                self._say_unfinished()
                return self.FAILED

            self.console.print()
            self.console.print("[bold]Reinstalling dependencies...[/bold]")
            if not self._reinstall_package():
                self._say_unfinished()
                return self.FAILED

            # Step 7: Every step worked; only now is the update finished.
            marker = self._marker_path()
            try:
                marker.unlink(missing_ok=True)
            except OSError as e:
                # The install is complete, but while the marker exists every
                # later check reports an unfinished update. Say exactly that.
                self.console.print()
                self.console.print(
                    f"[yellow]The new version is installed, but tito could not remove its "
                    f"update-in-progress marker ({escape(str(e))}).[/yellow]\n"
                    f"[yellow]Delete this file yourself: {marker}[/yellow]\n"
                    "[dim]Until it is gone, `tito system update` will keep reinstalling.[/dim]")
                return self.CLEANUP_FAILED

            self._verify_completed_modules()

        return self.UPDATED

    def _not_a_tinytorch_install(self) -> Optional[str]:
        return not_a_tinytorch_install(self.config.project_root)

    def run(self, args: Namespace) -> int:
        """Execute update command."""
        from contextlib import ExitStack
        from rich.panel import Panel
        from ...core.safe_io import locked

        self.console.print()
        self.console.print("[bold]🔄 Tiny🔥Torch Update[/bold]")
        self.console.print()

        problem = self._not_a_tinytorch_install()
        if problem:
            self.console.print(Panel(
                f"[red]❌ Not updating {self.config.project_root}[/red]\n\n"
                f"This folder is not a TinyTorch install: {escape(str(problem))}.\n"
                "Nothing was changed.\n\n"
                "[dim]Run `tito system update` from inside your TinyTorch folder.[/dim]",
                border_style="red"
            ))
            return 1

        # Check for updates (network only; nothing local is read yet)
        self.console.print("[dim]Checking for updates...[/dim]")
        latest_version, tag_name = self._get_latest_version()

        if not latest_version:
            self.console.print()
            self.console.print("[red]❌ Could not check for updates[/red]")
            self.console.print("[dim]Check your internet connection and try again.[/dim]")
            return 1

        # Everything from reading the install's state to finishing the update
        # happens under one lock, so another update cannot change the marker
        # or the version files between our reading them and acting on them.
        # (A second update started meanwhile just waits, even at the prompt.)
        with ExitStack() as hold:
            try:
                hold.enter_context(locked(self.config.project_root / ".tito" / self.UPDATE_LOCK))
            except OSError as e:
                self.console.print()
                self.console.print(f"[red]Could not start the update: another update may be running ({escape(str(e))}).[/red]")
                self.console.print("[dim]Wait for it to finish, then run `tito system update` again.[/dim]")
                return 1

            # An unfinished earlier update means the version files cannot be
            # trusted, so it always counts as "update available".
            unfinished = self._update_unfinished()
            current_version = self._get_current_version()
            self.console.print(f"[dim]Current version: v{current_version}[/dim]")
            comparison = self._compare_versions(current_version, latest_version)

            if comparison >= 0 and not unfinished:
                # Up to date or ahead
                self.console.print()
                self.console.print(Panel(
                    f"[green]✅ You're on the latest version[/green]\n\n"
                    f"Version: [cyan]v{current_version}[/cyan]",
                    border_style="green"
                ))
                return 0

            # Update available (or an earlier one to finish)
            headline = ("[yellow]⚠️  A previous update did not finish[/yellow]" if unfinished
                        else "[yellow]⬆️  Update available[/yellow]")
            self.console.print()
            self.console.print(Panel(
                f"{headline}\n\n"
                f"Current: [dim]v{current_version}[/dim]\n"
                f"Latest:  [green]v{latest_version}[/green]",
                border_style="yellow"
            ))

            # If check-only mode, show install command and exit
            if args.check:
                self.console.print()
                self.console.print("To update, run:")
                self.console.print("  [cyan]tito system update[/cyan]")
                return 0

            # Confirm update (unless --yes)
            if not args.yes:
                self.console.print()
                self.console.print(Panel(
                    "[bold]This will update TinyTorch while preserving your work.[/bold]\n\n"
                    "[green]Preserved:[/green] modules/, tinytorch/core/, progress\n"
                    "[yellow]Replaced (files you added or edited here are deleted):[/yellow]\n"
                    "  src/, tests/, milestones/, datasets/, bin/\n"
                    "[yellow]Updated in place:[/yellow] tito/, tinytorch/extensions/, tinytorch/models/",
                    title="Warning",
                    border_style="yellow"
                ))
                self.console.print()
                try:
                    response = input("Install update? [y/N] ").strip().lower()
                    if response not in ('y', 'yes'):
                        self.console.print("[dim]Update cancelled.[/dim]")
                        return 0
                except (EOFError, KeyboardInterrupt):
                    self.console.print()
                    self.console.print("[dim]Update cancelled.[/dim]")
                    return 0

            outcome = self._run_update(tag_name=tag_name, latest_version=latest_version)

        if outcome == self.CLEANUP_FAILED:
            return 1
        if outcome == self.UPDATED:
            self.console.print()
            self.console.print(Panel(
                f"[green]✅ TinyTorch updated successfully[/green]\n\n"
                f"Now at version: [cyan]v{latest_version}[/cyan]\n\n"
                f"[dim]Your work in modules/ was preserved.[/dim]",
                border_style="green"
            ))
            return 0
        else:
            self.console.print()
            self.console.print(Panel(
                "[yellow]⚠️  Update did not finish[/yellow]\n\n"
                "[dim]Check the messages above, then run `tito system update` again.[/dim]",
                border_style="yellow"
            ))
            return 1
