#!/usr/bin/env bash
# release_guard.sh BRANCH [FOLDER]: stop a run that BRANCH has overtaken.
# Validation takes a while, and a newer commit may hold a fix or have switched
# the gateway off. Without FOLDER, GITHUB_SHA must be the branch's newest
# commit. With FOLDER, newer commits are fine if they leave its files alone.
set -euo pipefail

branch=${1:?Name the branch}
folder=${2:-}
stop() {
  echo "::error::$1"
  exit 1
}

if [[ -z "$folder" ]]; then
  ours=$GITHUB_SHA
  latest=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$branch" | jq -er '.object.sha') ||
    stop "Could not read the tip of $branch."
else
  files() { gh api "repos/$GITHUB_REPOSITORY/contents/$folder?ref=$1" | jq -er 'map("\(.name) \(.sha)") | join("\n")'; }
  ours=$(files "$GITHUB_SHA") || stop "Could not read $folder at $GITHUB_SHA."
  latest=$(files "$branch") || stop "Could not read $folder on $branch."
fi
[[ -n "$ours" && "$ours" == "$latest" ]] ||
  stop "$branch advanced during validation. Run this again from the current revision."
