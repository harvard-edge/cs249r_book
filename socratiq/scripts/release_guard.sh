#!/usr/bin/env bash
# release_guard.sh BRANCH: require GITHUB_SHA to be the branch's newest commit.
# Validation takes a while, and a newer commit may hold a fix or have switched
# the gateway off. Both live release workflows run this just before deploying.
set -euo pipefail

branch=${1:?Name the branch}
tip=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$branch" | jq -er '.object.sha') || {
  echo "::error::Could not read the tip of $branch."
  exit 1
}
if [[ "$tip" != "$GITHUB_SHA" ]]; then
  echo "::error::$branch advanced during validation. Dispatch again from the current revision."
  exit 1
fi
