#!/usr/bin/env bash
# Checks shared by the live browser and gateway release workflows.
#
#   release_guard.sh approval ENVIRONMENT  Require an independent reviewer.
#   release_guard.sh current BRANCH        Require GITHUB_SHA to be its tip.
#
# GitHub creates a missing environment without protection when a job first
# names it, so `approval` must pass before the job that deploys is scheduled.
set -euo pipefail

command=${1:?Name a check: approval or current}
target=${2:?Name the environment or branch}

stop() {
  echo "::error::$1"
  exit 1
}

case "$command" in
  approval)
    gh api "repos/$GITHUB_REPOSITORY/environments/$target" |
      jq -e 'any(.protection_rules[]?;
        .type == "required_reviewers" and .prevent_self_review == true and (.reviewers | length) > 0)
        and .deployment_branch_policy != null' >/dev/null ||
      stop "Configure the $target environment with independent reviewers and branch rules before releasing."
    ;;
  current)
    tip=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$target" | jq -er '.object.sha') ||
      stop "Could not read the tip of $target."
    [[ "$tip" == "$GITHUB_SHA" ]] ||
      stop "$target advanced during validation or approval. Dispatch again from the current revision."
    ;;
  *) stop "Unknown check: $command" ;;
esac
