#!/usr/bin/env bash
# Only used after deploy_component.py has checked all staged paths and bytes.
set -euo pipefail
branch=${1:?Expected the mirror main branch or live gh-pages}
case "$branch" in main|gh-pages) ;; *) exit 1 ;; esac
cd destination
[[ "$(git branch --show-current)" == "$branch" && "$(git rev-parse --show-toplevel)" == "$(pwd -P)" ]]
before=$(git rev-parse HEAD)
if ! git diff --cached --quiet; then
  git -c user.name='github-actions[bot]' -c user.email='github-actions[bot]@users.noreply.github.com' \
    commit -m "Deploy SocratiQ browser $VERSION from $GITHUB_SHA"
  # Competing releases fail closed. A retry must revalidate the destination.
  git push origin "HEAD:refs/heads/$branch"
fi
{
  echo "## SocratiQ browser $VERSION staged on $branch"
  echo "Source $GITHUB_SHA"
  echo "Destination $before → $(git rev-parse HEAD)"
  echo "See the following verification step for public delivery status."
} >> "$GITHUB_STEP_SUMMARY"
