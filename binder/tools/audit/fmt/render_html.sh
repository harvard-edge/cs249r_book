#!/usr/bin/env bash
# Render chapters sequentially and scan archived HTML for spurious .0
#
# Usage (from repo root):
#   ./binder/tools/audit/fmt/render_html.sh vol1
#   ./binder/tools/audit/fmt/render_html.sh vol2
#   ./binder/tools/audit/fmt/render_html.sh vol3
#   ./binder/tools/audit/fmt/render_html.sh vol4
#   ./binder/tools/audit/fmt/render_html.sh vol1 --list
#
# Each chapter HTML is copied to books/_build/html-audit/<vol>/<chapter>.html
# before the next build overwrites the fast-build output directory.
set -euo pipefail

VOL="${1:-vol1}"
LIST_ONLY=0
if [[ "${2:-}" == "--list" ]]; then
  LIST_ONLY=1
fi

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"

AUDIT_PY="binder/tools/audit/fmt/audit_html.py"
ARCHIVE_DIR="books/_build/html-audit/${VOL}"
BUILD_ROOT="books/_build/html-${VOL}"

# Dynamically validate volume name and discover chapters + appendices from books/<vol>
DISCOVERED="$(
  python3 - "$ROOT" "$VOL" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
vol = sys.argv[2]
sys.path.insert(0, str(root))

from binder.cli.core.discovery import ChapterDiscovery
from binder.cli.core.project_config import resolve_books_dir, resolve_volume_names

valid_vols = resolve_volume_names(root)
if vol not in valid_vols:
    print(f"Unknown volume: {vol} (expected one of: {', '.join(valid_vols)})", file=sys.stderr)
    sys.exit(2)

books_dir = resolve_books_dir(root)
vol_dir = books_dir / vol
if not vol_dir.is_dir():
    print(f"Volume directory not found: {vol_dir}", file=sys.stderr)
    sys.exit(2)

disc = ChapterDiscovery(books_dir)
for ch in disc.get_all_chapters(volume=vol):
    rel = ch["path"].relative_to(vol_dir).with_suffix("").as_posix()
    top = rel.split("/", 1)[0]
    if re.match(r"^\d+_", top) or rel.startswith("backmatter/appendix_"):
        print(rel)
PY
)" || exit $?

CHAPTERS=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CHAPTERS+=("$line")
done <<< "$DISCOVERED"

if [[ ${#CHAPTERS[@]} -eq 0 ]]; then
  echo "No chapters discovered for ${VOL}" >&2
  exit 1
fi

if [[ "$LIST_ONLY" -eq 1 ]]; then
  printf '%s\n' "${CHAPTERS[@]}"
  exit 0
fi

mkdir -p "$ARCHIVE_DIR"

echo "$(echo "$VOL" | tr '[:lower:]' '[:upper:]') HTML RENDER + AUDIT"
echo "========================"
FAIL=0
for ch in "${CHAPTERS[@]}"; do
  name="${ch##*/}"
  binder_ch="${VOL}/${name}"
  printf "%-36s " "$name"
  if ! ./binder/binder build html "--${VOL}" "$binder_ch" --skip-hygiene --skip-validate >"/tmp/render_${VOL}_${name}.log" 2>&1; then
    echo "BUILD FAIL (see /tmp/render_${VOL}_${name}.log)"
    FAIL=$((FAIL + 1))
    continue
  fi
  # Selective single-chapter builds write to books/_build/html-<vol>/chapters/<name>/<vol>/<ch>.html.
  # Fall back to the full-volume layout if a build wrote directly under html-<vol>/<vol>/.
  html="${BUILD_ROOT}/chapters/${name}/${VOL}/${ch}.html"
  if [[ ! -f "$html" ]]; then
    html="${BUILD_ROOT}/${VOL}/${ch}.html"
  fi
  archive="${ARCHIVE_DIR}/${name}.html"
  if [[ ! -f "$html" ]]; then
    echo "HTML MISSING (checked ${BUILD_ROOT}/chapters/${name}/${VOL}/${ch}.html)"
    FAIL=$((FAIL + 1))
    continue
  fi
  cp "$html" "$archive"
  result=$(python3 "$AUDIT_PY" "$archive" 2>&1 || true)
  if [[ "$result" == "CLEAN" ]]; then
    echo "OK + CLEAN"
  else
    echo "OK + HTML FLAGS"
    echo "$result" | head -5
    FAIL=$((FAIL + 1))
  fi
done
echo "========================"
echo "Failed: $FAIL / ${#CHAPTERS[@]}"
echo "Archived HTML: ${ARCHIVE_DIR}/"
exit $(( FAIL > 0 ? 1 : 0 ))
