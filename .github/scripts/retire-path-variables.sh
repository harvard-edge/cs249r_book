#!/usr/bin/env bash
# =============================================================================
# retire-path-variables.sh — Delete retired repository variables (paths & toolchains)
# =============================================================================
#
# Called by:
#   - Manual operator run (after dev -> main publish carries literal paths)
#
# Args / Env:
#   - [--apply]: delete retired vars (without flag, runs dry-run check only)
#   - GITHUB_REPOSITORY (optional): owner/repo slug (defaults to `gh repo view`)
#   - Requires `gh` CLI authenticated with repository variable write access
#
# Writes / Exit:
#   - Fetches origin/main and origin/dev, checks for remaining `vars.<NAME>`
#     references, and deletes unused variables via `gh variable delete` when
#     --apply is given
#   - Exit 0 on dry-run or successful deletion; exit 1 if --apply is blocked
#     by active workflow references; exit 2 on invalid arguments
#
# Rationale:
#   Workflows write repository paths literally (docs/CI-VARIABLES.md explains why).
#   These variables remain only while a branch on GitHub still has workflows
#   that read them. Run this after the next dev -> main publish carries dev's
#   workflows to main.
# =============================================================================

set -euo pipefail

# owner/name from the checkout's remote, so a repository rename needs no edit here.
REPO="${GITHUB_REPOSITORY:-$(gh repo view --json nameWithOwner -q .nameWithOwner)}"
VARS=(
  PYTHON_VERSION NODE_VERSION
  BOOK_ROOT BOOK_QUARTO BOOK_TOOLS BOOK_DOCKER BOOK_DEPS
  TINYTORCH_ROOT TINYTORCH_SITE TINYTORCH_SRC TINYTORCH_TESTS
  MLSYSIM_ROOT MLSYSIM_DOCS SLIDES_ROOT INSTRUCTORS_ROOT
  STAFFML_ROOT VAULT_DIR VAULT_CLI_DIR
  KITS_ROOT KITS_DOCS LABS_ROOT LABS_DOCS
)

APPLY=0
case "${1:-}" in
  "") ;;
  --apply) APPLY=1 ;;
  *) echo "Usage: $0 [--apply]" >&2; exit 2 ;;
esac

cd "$(git rev-parse --show-toplevel)"
git fetch --quiet origin main dev

names=$(IFS='|'; echo "${VARS[*]}")
pattern="vars\\.(${names})([^A-Za-z0-9_]|\$)"

blocked=0
for ref in origin/main origin/dev; do
  hits=$(git grep -nE "$pattern" "$ref" -- .github/workflows .github/actions || true)
  if [ -n "$hits" ]; then
    count=$(printf '%s\n' "$hits" | wc -l | tr -d ' ')
    echo "✗ $ref: $count workflow lines still read retired path variables, for example:"
    printf '%s\n' "$hits" | head -5 | sed 's/^/    /'
    blocked=1
  else
    echo "✓ $ref: no workflow reads a retired path variable"
  fi
done

existing=$(gh variable list -R "$REPO" --json name --jq '.[].name')
to_delete=()
for v in "${VARS[@]}"; do
  if printf '%s\n' "$existing" | grep -qx "$v"; then
    to_delete+=("$v")
  fi
done

if [ "${#to_delete[@]}" -eq 0 ]; then
  echo "Nothing to delete: none of the retired variables are set."
  exit 0
fi
echo "Still set on $REPO (${#to_delete[@]}): ${to_delete[*]}"

if [ "$APPLY" -eq 0 ]; then
  echo "Dry run. Re-run with --apply to delete them."
  exit 0
fi
if [ "$blocked" -ne 0 ]; then
  echo "Refusing to delete while a branch still reads them. Publish dev to main first." >&2
  exit 1
fi
for v in "${to_delete[@]}"; do
  gh variable delete "$v" -R "$REPO"
  echo "deleted $v"
done
