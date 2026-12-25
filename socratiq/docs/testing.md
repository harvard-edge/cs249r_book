# Testing SocratiQ

SocratiQ uses deterministic unit and browser tests with constructed AI responses for every local and CI check, plus three opt-in live-service probes for human inspection.

## Build before running browser tests

Unit tests under `tests/*.test.mjs` that test shared helpers (`tutor-config`, `tutor-policy`, `byok-provider`, `ledger`, `course`) import `src/` modules directly. Browser integration tests (`reader-*.spec.mjs`, `study-chat.test.mjs`, `study-hardening.test.mjs`, `reader-study-integration.test.mjs`, `reader-devices.test.mjs`, `component.test.mjs`, and `quiz-contract.mjs`) load the compiled bundles in `../books/shared/assets/scripts/socratiq/{reader.js,study.js}` or `dist/component/`.

Always rebuild and verify the bundles after editing anything in `src/`:

```bash
cd socratiq
npm run build:component
npm run verify:component
```

## Test suites at a glance

| Command (from `socratiq/`) | What it verifies | Needs `build:component` first? |
| --- | --- | --- |
| `npm run test:local` | Node unit tests (`src/shared/`, `src/reader/progress/`, Study storage/grading/providers), documentation contracts, module boundaries, and Study/Reader integration tests | Yes |
| `npm run test:reader:browser` | All 252 Playwright Focused Reader & progress specs (including axe WCAG A/AA checks, responsive viewports, tours, guides, backups, and badges) | Yes |
| `npm run test:progress` | Core reader progress, plans, reports, tabs, checkpoints, and accessibility subset across browser engines | Yes |
| `npm run test:gateway` | Cloudflare Worker origin allowlist, rate-limit keys, request limits, SSE deadlines, and secret redaction | No |
| `npm run test:quizzes` | Renders every chapter's `.quiz` self-checks through Pandoc + Quarto Lua filters and answers them in Chromium (`needs Quarto`) | Yes |
| `python3 -m unittest discover -s tests -p 'test_deploy*.py'` | Isolated component deployment, archive preservation (`0.0.0` + `X.Y.Z`), preview checks, and release guards on temporary git repos | Yes |
| `(cd .. && python3 -m pytest -q binder/tests/book/test_socratiq_html_integration.py --confcutdir=binder/tests)` | Quarto HTML integration across the textbook configuration (`needs Quarto`) | Yes |

## Browser and bundle environment variables

Three environment variables control which browser engine or bundle path the test harnesses use. They apply to different runners:

| Variable | Accepted values | Used by |
| --- | --- | --- |
| `SOCRATIQ_READER_BROWSER` | `chromium` (default), `webkit`, `firefox` | `playwright.reader.config.mjs` (`npm run test:reader:browser` and `npm run test:progress`) |
| `SOCRATIQ_TEST_BROWSER` | `chromium` (default), `webkit` *(throws on `firefox`)* | `tests/study-test-browser.mjs` (`node --test` Study IndexedDB/settings/quiz browser tests) |
| `SOCRATIQ_READER` | Path to an alternate `reader.js` file | `tests/quiz-contract.mjs` (`npm run test:quizzes`), for checking that an already-deployed live `reader.js` can grade current chapter self-checks |

## Manual live-service probes (not run in CI)

Three standalone scripts send requests to the live shared gateway and write transcripts to an output directory for human review. Run them manually because they consume the shared free-tier rate limit:

```bash
node tests/reader-live-smoke.mjs /tmp/socratiq-live-UNIQUE-RUN
node tests/reader-quality-probes.mjs /tmp/socratiq-probes-UNIQUE-RUN
node tests/reader-mode-eval.mjs /tmp/socratiq-mode-eval-UNIQUE-RUN
```
