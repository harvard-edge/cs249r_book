#!/usr/bin/env bash
# Run from any directory. Optional argument points at a standalone copy.
set -euo pipefail
cd "$(dirname "$0")/../../.."
game="${1:-$PWD/site/assets/games/copper-valley.html}"
python3 -B site/tensorworks/build.py --check
cmp "$game" site/assets/games/copper-valley.html
shasum -a 256 "$game"
(cd site/tensorworks && python3 -B -m unittest discover -s tests)
node --test site/scripts/test_copper_valley.mjs site/scripts/test_tensorworks.mjs site/tensorworks/tests/*.test.mjs
PYTHONPATH=mlsysim "${MLSYS_PYTHON:-python3}" -B site/tensorworks/tests/reference_check.py
node site/tensorworks/tests/navigation.mjs "$game"
node site/tensorworks/tests/browser.mjs "$game"
node site/tensorworks/tests/campaign.mjs "$game"
