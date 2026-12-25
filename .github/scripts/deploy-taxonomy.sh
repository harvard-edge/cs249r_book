#!/usr/bin/env bash
# =============================================================================
# deploy-taxonomy.sh — Publish taxonomy/ subtree with checksum & archive guards
# =============================================================================
#
# Called by:
#   - .github/workflows/taxonomy-preview-dev.yml (`main`)
#   - .github/workflows/taxonomy-publish-live.yml (`gh-pages`)
#   - .github/scripts/test_taxonomy_delivery.py (integration tests)
#
# Args / Env:
#   - $1 (<branch>): target branch ("main" for dev mirror, "gh-pages" for live)
#   - GITHUB_WORKSPACE (required): workspace containing dist/ and destination/
#   - GITHUB_SHA (required for commit message): source commit SHA
#
# Writes / Exit:
#   - Validates standalone-site.zip checksum and edition content_revision parity,
#     retains prior taxonomy archives, rsyncs dist/ into destination/taxonomy/,
#     commits, and pushes with up to 3 reset-and-retry attempts
#   - Exit 0 on deploy or no-op; exit 1 on validation/push failure or bad args
#
# Rationale:
#   Both publishers use a fresh destination checkout. Only taxonomy/ is staged.
#   Recheck archives after a contested push to keep releases added concurrently.
# =============================================================================
set -euo pipefail
branch=${1:?Expected main for the dev mirror or gh-pages for production}
case "$branch" in main|gh-pages) ;; *) echo "Unexpected branch: $branch" >&2; exit 1 ;; esac

workspace=${GITHUB_WORKSPACE:?Expected a GitHub Actions workspace}
site="$workspace/dist"
target="$workspace/destination"
for file in index.html volume-maps.html downloads/manifest.json standalone-site.zip standalone-site.zip.sha256; do
  test -s "$site/$file" || { echo "Missing $file" >&2; exit 1; }
done
# The editions intentionally have different teaching links. Their vocabulary
# must match, and the checksum must cover this exact ZIP before publication.
python3 - "$site" <<'PYTHON'
import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

site = Path(sys.argv[1])
archive = site / "standalone-site.zip"
expected = sha256(archive.read_bytes()).hexdigest() + "  standalone-site.zip"
if (site / "standalone-site.zip.sha256").read_text().strip() != expected:
    raise SystemExit("Invalid standalone site checksum")


def check_downloads(read):
    manifest = json.loads(read("downloads/manifest.json"))
    if "mlsys-taxonomy.json" not in manifest["files"]:
        raise SystemExit("Missing taxonomy release in manifest")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or sha256(read("downloads/" + name)).hexdigest() != digest:
            raise SystemExit(f"Invalid download checksum for {name}")
    return manifest


with ZipFile(archive) as bundle:
    if "index.html" not in bundle.namelist() or not bundle.read("index.html").strip():
        raise SystemExit("Missing standalone explorer entry page")
    portable = check_downloads(bundle.read)
book = check_downloads(lambda name: (site / name).read_bytes())
if not book.get("content_revision") or portable["content_revision"] != book["content_revision"]:
    raise SystemExit("The two editions have different vocabulary revisions")
PYTHON

cd "$target"
# Never reset the source checkout or a preexisting working tree.
[[ "$(git rev-parse --show-toplevel)" == "$(pwd -P)" && ! -L "$target" ]]
[[ "$(git branch --show-current)" == "$branch" && -z "$(git status --porcelain)" ]]
git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"

for attempt in 1 2 3; do
  [[ ! -L taxonomy ]]
  python3 "$workspace/site/scripts/retain_taxonomy_archives.py" taxonomy "$site"
  rsync -a --delete "$site/" taxonomy/
  git add -A -- taxonomy
  if git diff --cached --quiet; then
    echo "No changes under taxonomy/"
    exit 0
  fi
  git commit -q -m "Deploy taxonomy from $GITHUB_SHA"
  if git push origin "HEAD:refs/heads/$branch"; then
    exit 0
  fi
  echo "Push $attempt failed. Refreshing the destination checkout."
  git fetch --depth=1 origin "refs/heads/$branch"
  git reset --hard FETCH_HEAD
done
echo "Unable to publish taxonomy/" >&2
exit 1
