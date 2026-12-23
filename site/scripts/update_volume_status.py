#!/usr/bin/env python3
"""Update per-volume status badge JSON files based on GitHub Actions matrix results.

Reads job outcomes for the current workflow run and generates Shields.io endpoint
badge JSON files for each volume under `site/status/vol{1,2,3,4}.json`.
Optionally publishes them to `status/` on the `gh-pages` branch.

Every push that changes a book input builds all four volumes (see
book_scope.py), so each badge is evaluated from this run's own jobs; nothing
is carried over from an earlier run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_scope  # noqa: E402  (sibling module, not an installed package)

REPO_ROOT = Path(__file__).resolve().parents[2]
STATUS_DIR = REPO_ROOT / "site" / "status"

VOLUMES = [
    {"key": "vol1", "marker": "Vol I (", "label": "Vol I: Foundations"},
    {"key": "vol2", "marker": "Vol II (", "label": "Vol II: Scaling"},
    {"key": "vol3", "marker": "Vol III (", "label": "Vol III: Agentic"},
    {"key": "vol4", "marker": "Vol IV (", "label": "Vol IV: Physical AI"},
]


def fetch_workflow_jobs(repo: str, run_id: str, token: str) -> list[dict]:
    """Fetch all jobs for a given workflow run using the GitHub API."""
    jobs: list[dict] = []
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&page={page}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "volume-status-updater",
            },
        )
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                page_jobs = data.get("jobs", [])
                jobs.extend(page_jobs)
                if len(page_jobs) < 100:
                    break
                page += 1
        except Exception as e:
            print(f"⚠️ Warning: Could not fetch jobs from GitHub API: {e}", file=sys.stderr)
            raise RuntimeError("Cannot establish complete workflow job evidence") from e
    return jobs


def evaluate_volume_status(volume: dict, jobs: list[dict]) -> dict:
    """Determine the badge JSON for a volume based on its matrix build jobs."""
    vol_marker = volume["marker"]
    vol_jobs = [j for j in jobs if vol_marker in j.get("name", "")]

    def badge(message: str, color: str) -> dict:
        return {"schemaVersion": 1, "label": volume["label"], "message": message, "color": color}

    shared_markers = ("Pre-commit Checks", "Collect Results", "EPUB validate")
    shared_gates = [j for j in jobs if any(
        marker in j.get("name", "")
        for marker in shared_markers
    )]
    if any(j.get("conclusion") in {"failure", "timed_out", "action_required", "startup_failure"}
           for j in shared_gates):
        return badge("failing", "red")

    # 2026-11-05: absent, skipped, or unfinished jobs are not success evidence.
    # Never reuse an older green badge when this run has no successful build.
    if not vol_jobs:
        return badge("not validated", "lightgrey")
    if any(j.get("conclusion") in {"failure", "timed_out", "action_required", "stale", "startup_failure"}
           for j in vol_jobs):
        return badge("failing", "red")
    if any(j.get("status") != "completed" for j in vol_jobs):
        return badge("building", "yellow")
    if any(j.get("conclusion") == "cancelled" for j in vol_jobs):
        return badge("cancelled", "orange")
    if any(j.get("conclusion") != "success" for j in vol_jobs):
        return badge("not validated", "lightgrey")
    if any(not any(marker in j.get("name", "") for j in shared_gates)
           for marker in shared_markers):
        return badge("not validated", "lightgrey")
    if any(j.get("status") != "completed" for j in shared_gates):
        return badge("building", "yellow")
    if any(j.get("conclusion") == "cancelled" for j in shared_gates):
        return badge("cancelled", "orange")
    if any(j.get("conclusion") != "success" for j in shared_gates):
        return badge("not validated", "lightgrey")
    # Disabled matrix entries finish successfully after a skip step. Require
    # executed build steps for every published format, not just green job headers.
    for format_name in ("HTML", "PDF", "EPUB"):
        if not any(f"Build {format_name}" in step.get("name", "")
                   and step.get("status") == "completed" and step.get("conclusion") == "success"
                   for job in vol_jobs for step in job.get("steps", [])):
            return badge("not validated", "lightgrey")
    return badge("passing", "brightgreen")


def update_status_files(jobs: list[dict], status_dir: Path = STATUS_DIR) -> list[str]:
    """Write every volume's badge into `status_dir`; return the file names."""
    status_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for vol in VOLUMES:
        badge_data = evaluate_volume_status(vol, jobs)
        out_path = status_dir / f"{vol['key']}.json"
        out_path.write_text(json.dumps(badge_data, indent=2) + "\n", encoding="utf-8")
        names.append(out_path.name)
        print(f"📊 {vol['key']}: {badge_data['message']} ({badge_data['color']}) -> {out_path}")
    return names


def clone_gh_pages(repo: str, token: str, dest: Path) -> None:
    if dest.exists():
        subprocess.run(["rm", "-rf", str(dest)], check=False)
    subprocess.run(
        ["git", "clone", "--depth=1", "--branch=gh-pages",
         f"https://x-access-token:{token}@github.com/{repo}.git", str(dest)],
        check=True, capture_output=True,
    )


def commit_status(repo_dir: Path, names: list[str]) -> bool:
    """Stage and commit the status files in the clone; False if nothing changed."""
    git = lambda *args, **kw: subprocess.run(["git", *args], cwd=str(repo_dir), **kw)  # noqa: E731
    git("config", "user.name", "github-actions[bot]", check=True)
    git("config", "user.email", "github-actions[bot]@users.noreply.github.com", check=True)
    git("add", *[f"status/{name}" for name in names], check=True)
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return False
    git("commit", "-m", "🏷️ Update per-volume status badges", check=True)
    return True


def push_status(repo_dir: Path) -> bool:
    return subprocess.run(["git", "push", "origin", "gh-pages"], cwd=str(repo_dir), check=False).returncode == 0


def publish_to_gh_pages(jobs: list[dict], head_sha: str, branch: str, repo: str, token: str,
                        attempts: int = 3) -> bool:
    """Publish this run's badges to gh-pages; True when done.

    2026-12-18: the run must still be the book state of `branch`, checked
    right before each push, so a re-run of an older run (or one overtaken
    while publishing) never overwrites newer results; it stops without
    writing and counts as done. A rejected push means another run published
    first: retry from a fresh clone. False, failing the step, if freshness
    cannot be checked or no push lands (it used to report success).
    """
    print("🚀 Publishing per-volume status files to gh-pages...")
    repo_dir = REPO_ROOT / "_temp_gh_pages_status"
    try:
        for attempt in range(1, attempts + 1):
            clone_gh_pages(repo, token, repo_dir)
            if not commit_status(repo_dir, update_status_files(jobs, repo_dir / "status")):
                print("🟡 No changes in volume status files; skipping push.")
                return True
            current = book_scope.is_still_current(head_sha, branch)
            if current is None:
                print(f"❌ Could not compare {head_sha[:10]} with origin/{branch}", file=sys.stderr)
                return False
            if not current:
                print(f"⏭️ {head_sha[:10]} is no longer the book state of {branch}; not publishing")
                return True
            if push_status(repo_dir):
                print(f"✅ Volume status badges published (attempt {attempt})")
                return True
            print(f"⚠️ gh-pages moved during attempt {attempt}; retrying from a fresh clone")
        return False
    finally:
        if repo_dir.exists():
            subprocess.run(["rm", "-rf", str(repo_dir)], check=False)


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "harvard-edge/cs249r_book")
    run_id = os.environ.get("GITHUB_RUN_ID", "")

    jobs = []
    if token and run_id:
        print(f"🔎 Fetching job results for run {run_id} in {repo}...")
        jobs = fetch_workflow_jobs(repo, run_id, token)
        print(f"  Found {len(jobs)} total jobs in run.")

    if not ("--publish-gh-pages" in sys.argv and token and repo):
        update_status_files(jobs)
        return 0
    head_sha = os.environ.get("GITHUB_SHA", "")
    branch = os.environ.get("GITHUB_REF_NAME", "dev")
    if not publish_to_gh_pages(jobs, head_sha, branch, repo, token):
        print("❌ Could not publish volume status badges", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
