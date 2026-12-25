# Unified Site (`site/`)

This directory is the **Quarto source** for the public **landing and community** experience at [mlsysbook.ai](https://mlsysbook.ai): home, about, community, newsletter sync, study sheets, concept explorer, and interactive games (paired with shared assets under [`../shared/`](../shared/README.md)).

<!-- EARLY-RELEASE-CALLOUT:START -->
> [!NOTE]
> **📌 Early release (2026)**
>
> The unified site shipped with the **2026** MLSysBook refresh. Information architecture, copy, newsletter wiring, and styling are **actively iterated** as the book and sibling projects evolve.
>
> **Feedback:** [GitHub issues](https://github.com/harvard-edge/cs249r_book/issues) or pull requests.
>
> [![dev branch](https://img.shields.io/badge/branch-dev-orange?logo=git&logoColor=white)](https://github.com/harvard-edge/cs249r_book/tree/dev) [![live site](https://img.shields.io/badge/live_site-mlsysbook.ai-blue?logo=safari&logoColor=white)](https://mlsysbook.ai)
<!-- EARLY-RELEASE-CALLOUT:END -->

## Quick Start & Common Commands

| Task | Command | Notes |
|---|---|---|
| Preview locally | `cd site && quarto preview` | Live-reloads pages into `site/_build/` |
| Build full site | `cd site && quarto render` | Runs pre/post-render builders and renders HTML to `site/_build/` |
| Run offline unit tests | `python3 -m pytest site/scripts/test_*.py -q` | Exercises `build_stats`, `build_adopters`, `course_search`, `book_scope`, `volume_status`, and redirects offline |
| Check study-sheet catalog parity | `python3 site/scripts/build_studysheets.py --check` | Verifies `site/studysheets/_sheets.md` matches [`../studysheets/`](../studysheets/README.md) |
| Check staged taxonomy output | `python3 site/scripts/build_concept_explorer.py --check-staged` | Validates concept explorer staging in `site/_build/taxonomy/` after render |
| Refresh stats & adopters JSON | `python3 site/scripts/refresh_site_data.py --output-dir <dir>` | Writes `stats.json` and `adopters.json` without rendering Quarto pages |

For CI build and deploy details, see [`.github/workflows/site-validate-dev.yml`](../.github/workflows/site-validate-dev.yml) and [`.github/workflows/site-publish-live.yml`](../.github/workflows/site-publish-live.yml).

## Directory Map

| Path | Purpose |
|---|---|
| `_quarto.yml` | Quarto website configuration; pulls `../shared/config/` and `../shared/styles/` |
| `index.qmd`, `404.qmd`, `plans.qmd` | Landing page, custom 404, and series plans overview |
| `about/` | Mission, people (`people.yml`), contributors (`contributors.json`), and license pages |
| `community/` | Adopters (`adopters.yml`), courses, events (`events.yml`), and partners (`partners.yml`) |
| `studysheets/` | Study-sheets index (`index.qmd`) and generated catalog (`_sheets.md`) fed from top-level [`../studysheets/`](../studysheets/README.md) |
| `explore/` | Concept explorer, field map, and volume maps backed by top-level [`../taxonomy/`](../taxonomy/README.md) |
| `games/` | Interactive ML systems mini-games (`roofline.qmd`, `kvcache.qmd`, `allreduce.qmd`, `moe.qmd`, etc.) |
| `newsletter/` | Buttondown newsletter sync CLI, posts, and archive index |
| `config/` | Committed fallback caches (`stats-cache.json`, `adopters-cache.json`, `adopters-geo.json`, `adopters-icons.json`) and `announcement.yml` |
| `scripts/` | Pre/post-render builders (`build_stats.py`, `build_adopters.py`, `build_courses.py`, `build_studysheets.py`, `build_concept_explorer.py`, `fingerprint_assets.py`) and offline unit tests |
| `assets/`, `covers/`, `status/`, `git/`, `pdf/` | Site images, hardcover/teaser covers, per-volume status JSON, `/git` redirect fallback, and PDF route |

## Stats & Reader Health Contract

Site stats use the current GA4 report, including downward corrections to reader
and country counts. Older, higher estimates are never substituted for fresh
readings. Live publishing and scheduled refreshes set `REQUIRE_GA4=1`: missing
credentials or missing/malformed `readers`, `countries`, or `readers_monthly`
metrics block publication. Offline development and validation may retain cached
fields, with `diag_ga4_status` marked stale; `diag_ga4_last_success` records the
last complete report rather than the cache file's regeneration time.
When `PUBLISHED_STATS_URL` is configured in required mode, that endpoint must
also supply a valid baseline, including any existing reader-health counters.
An unavailable or malformed baseline blocks before changing the cache, so an
older checkout cannot erase published evidence. A first deployment without a
configured baseline URL can initialize from a fresh report.

Reader figures leave out the screen sizes in `BOT_SCREEN_SIZES`, which automated
browsers report and readers almost never do. The evidence and the test for adding
a size are beside that list in `scripts/build_stats.py`. Change `READER_RULE`
whenever the counting rule changes, so the drop check below restarts from the
first reading under the new rule.

Reader health is separate from displayed counts. A reader estimate more than
5% below `diag_readers_reference` increments `diag_readers_drop_streak`; eight
fresh observations block publication for investigation. These are operational
review thresholds, not a statistical significance test or a claim about elapsed
time. Recovery within tolerance clears the streak; missing data preserves it.
Country corrections do not affect this reader-only counter. The reference is
comparison evidence, never a display floor; an investigated lasting report
change may require an explicit, evidence-backed reference update. This guard
flags suspicious reports but cannot prove whether tracking is installed.

Run `python3 -m pytest site/scripts/test_build_stats.py -q` for the offline
regressions also run by Site validation. They use constructed reports and block
network access; no analytics credentials are needed.
