#!/usr/bin/env bash
# Checks shared by the live browser and gateway release workflows.
#
#   release_guard.sh approval ENVIRONMENT  Require an independent reviewer
#                                          and a main-only branch rule.
#   release_guard.sh current BRANCH        Require GITHUB_SHA to be its tip.
#
# GitHub creates a missing environment without protection when a job first
# names it, so `approval` must pass before the job that deploys is scheduled.
# Run both again just before deploying: approval can take days. A change in
# the seconds between the last check and the deployment is not detected.
# This catches missing or weak setup. It cannot stop an administrator, who can
# change the rules at any time.
set -euo pipefail

command=${1:?Name a check: approval or current}
target=${2:?Name the environment or branch}

stop() {
  echo "::error::$1"
  exit 1
}

case "$command" in
  approval)
    environment="repos/$GITHUB_REPOSITORY/environments/$target"
    gh api "$environment" |
      jq -e 'any(.protection_rules[]?;
        .type == "required_reviewers" and .prevent_self_review == true and (.reviewers | length) > 0)
        and .deployment_branch_policy.custom_branch_policies == true' >/dev/null ||
      stop "Configure the $target environment with independent reviewers and a branch rule before releasing."
    gh api "$environment/deployment-branch-policies" |
      jq -e '[.branch_policies[] | [.type, .name]] == [["branch", "main"]]' >/dev/null ||
      stop "Limit the $target environment to the main branch, with no other branches or tags."
    ;;
  current)
    tip=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$target" | jq -er '.object.sha') ||
      stop "Could not read the tip of $target."
    [[ "$tip" == "$GITHUB_SHA" ]] ||
      stop "$target advanced during validation or approval. Dispatch again from the current revision."
    ;;
  *) stop "Unknown check: $command" ;;
esac
