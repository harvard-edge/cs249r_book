# Releasing the SocratiQ browser component

Use this procedure when the existing online volumes already load the shared
reader and you want to update its JavaScript independently of a book build.
The two bundles must travel together because the reader lazy-loads Study tools.
The [embedding guide](embedding.md) covers other static sites.

## Choose the release boundary

| Change | Release path | Reason |
| --- | --- | --- |
| Reader, quiz interaction, badges, study workspace | Browser preview and browser publish below | All four books already reference the same relative assets. |
| New section anchors, authored questions, guide text, Quarto filters or markup | Book build and book publication | Browser deployment never rewrites chapter HTML. |
| API gateway, provider credentials or rate limits | [Worker deployment](../cloudflare/README.md) | The gateway has its own permissions and service lifecycle. |

A browser deployment cannot supply missing quiz markup to an older chapter.
Those chapters keep their authored questions and answer links and offer a
separate self-assessed recall exercise. Automatic grading requires the
structured quiz items emitted by the current book filter.

Both book workflows, `book-preview-dev.yml` and `book-publish-live.yml`, preserve the installed reader and Study pair, even
before the first browser promotion. An incomplete pair stops the build. A new
volume without either script starts with its book's bundled files.

The first live release also saves the scripts it replaces. The live site has no
version numbers yet, so the publisher checks that all four volumes serve the same
two files and archives them as version `0.0.0`. The changelog calls that build
0.3. You can roll back to `0.0.0`, but never release it. The publisher stops if
the volumes differ, if only some of them have a version, or if a `0.0.0` archive
already exists. In that case look at the `gh-pages` branch before you try again.

## Release the book and SocratiQ together

A book release never updates SocratiQ, so for a while either the live reader
meets the new pages or a new reader meets the old ones. Publish the book first
and SocratiQ right after it. A reader saves progress by chapter and section
anchor. If SocratiQ went first, it would save progress for sections that the
new book then removes.

This order needs a live reader that works on the new pages. Check out the
branch with the new book, before it reaches `main`. Install Quarto and the
test tools (`(cd socratiq && npm ci && npx playwright install chromium)`), then
run the commands from the repository root.

1. Download the live reader and run the self-check test against it:

   ```sh
   live=$(mktemp -d) &&
     curl -fLo "$live/reader.js" https://mlsysbook.ai/vol1/shared/assets/scripts/socratiq/reader.js &&
     (cd socratiq && SOCRATIQ_READER="$live/reader.js" npm run test:quizzes)
   ```

   For the release of 0.4.0 only, see [the first release](#the-first-release).
2. List the published sections that the new book drops or moves:

   ```sh
   git fetch origin gh-pages:refs/remotes/origin/gh-pages &&
     python3 socratiq/scripts/dropped_sections.py vol1 vol2 vol3 vol4
   ```

   Leave out a volume that you do not publish. A heading inside a comment
   still counts as present, so delete retired sections.

   Progress saved for a listed section no longer matches. Restore an anchor
   that was renamed by accident, commit it and check again.
3. Merge the new book into `dev` and wait until the book preview has been
   published, so that the tests and the SocratiQ preview use the new pages.
   Then prepare SocratiQ up to the last step before going live: version,
   tests, preview on `dev`, and merge to `main`.
   The sections below describe each step.
4. Publish the book and check a chapter in each volume.
5. Publish SocratiQ. Only now announce features that the new guides describe.

**🌐 All · 🚀 Publish (Live)** can do steps 4 and 5 in one run. Dispatch it on
`dev` with `deploy_book` and `deploy_socratiq` on. It publishes SocratiQ last, as a
separate run on `main` with the same checks, and only if nothing before it
failed. Both options are off by default. You cannot check the chapters in
between, so publish the two by hand when the self-check markup or section
anchors have changed.

If step 1 fails for a later release, do not publish the book yet. First
release a SocratiQ version that handles both the old and new pages and confirm
it is live. Then publish the book. Drop support for the old pages in a later
version. After the book is out, do not roll SocratiQ back past the version
that handles both. Restore the previous book first if you must.

### The first release

The live build of November 24, 2026 has no graded self-checks. With it, every
chapter in step 1 fails with a timeout waiting for `.sq-overview`. Any other
failure is a real problem. Check the old reader by hand instead:

1. Build the new book.
2. In the rendered output, not in `books/shared`, replace `reader.js` and
   `study.js` with the live files.
3. Serve that folder with `python3 -m http.server`. `quarto preview` would render
   it again.
4. Check that a chapter has no console errors, the tutor opens and the answers
   unfold.

This section can be deleted once 0.4.0 is live.

## Prepare and check a version

From `socratiq/`, use Node 22 and the committed lockfile. Choose a stable
`X.Y.Z` version. While the version is below 1.0, increment the patch for
compatible fixes and the minor for new features or any change to the embed,
the quiz markup, section anchors or storage. Move to 1.0 once SocratiQ has
been used in courses and those contracts are stable. From then on,
incompatible changes to them require a new major version.

A rollback replaces the scripts. It cannot undo changes to what readers have saved
in their browsers, so plan a backward-compatible migration before you change any
stored data. Before you test an upgrade or a rollback:

- Download a progress backup with the current reader. It can open older backups,
  but an older version may reject a newer one.
- Close other tabs with the book. An older version can drop badge details when it
  saves.
- Download course plans separately. The progress backup does not contain them.
- Afterward, open each completed chapter once, so that marks made before badges
  existed are credited.

Preview builds numbered 1.1.0 to 1.5.0 came before 0.4.0 and appeared only on the
dev site. If you still have saved progress from one, export it with the current
reader, because 1.4.0 can leave out a volume that a newer build has saved.

```sh
npm ci
npm version minor --no-git-tag-version
npm run build:component
npm run verify:component
npx playwright install chromium webkit firefox
npm run test:reader:browser
SOCRATIQ_READER_BROWSER=webkit npm run test:progress
SOCRATIQ_READER_BROWSER=firefox npm run test:progress
npm run test:local
npm run test:gateway
npm run test:quizzes
python3 -m unittest discover -s tests -p 'test_deploy*.py'
```

The deployment tests read the workflow files and need PyYAML
(`python3 -m pip install PyYAML`). The self-check test needs Quarto.

Run the version command once per intended release, with `patch` instead of
`minor` for a release that only has compatible fixes. Omit it when checking an
already versioned candidate. Review and commit the source, tests, package files
and generated artifacts in `books/shared/assets/scripts/socratiq/` together. Keep `dist/` untracked.
Do not change released bytes under an existing version. A repeat publish of
the same bytes is safe.

## Repository setup

- Use the existing dev mirror `harvard-edge/cs249r_book_dev` on branch
  `main`. The repository variable `DEV_REPO_URL` must reference this mirror.
  Give `SSH_DEPLOY_KEY` write access only to that mirror.
- Live delivery expects the root of `gh-pages` to serve
  `https://mlsysbook.ai/`. Live releases work like the other products: a
  manual run from `main`, a typed confirmation, and a green validation on `dev`.
- Each volume home and chapter page must already load exactly one shared
  reader script with the matching `data-volume` and the production
  `data-endpoint`. A page without one stops the release. A rollback reports
  such pages as warnings and continues, because it replaces only the scripts.
  Publish the book to repair them.
- Each site must already contain regular `reader.js` and `study.js` files
  under `vol1` through `vol4` at `shared/assets/scripts/socratiq/`.
  A missing volume or different deployment prefix stops publication.
  No model keys or Cloudflare secrets are needed in these browser workflows.

## Preview and publish

1. After the reviewed change reaches `dev`, **💬 SocratiQ · 👁️ Preview (Dev)**
   validates it and updates the dev site. It runs when the shipped reader files
   change. You can also dispatch it on `dev`.
2. Check [the dev site](https://harvard-edge.github.io/cs249r_book_dev/).
   In each volume, try a reading mark, reload, a checkpoint or recall prompt,
   the progress dashboard, and Study tools. Check a backup and restore in a
   separate browser profile. Include phone keyboard and dark-mode checks.
3. Once the approved candidate reaches `main`, confirm
   the latest completed **💬 SocratiQ · ✅ Validate (Dev)** run on `dev` passed,
   no more than about 24 hours ago. Runs still in progress, for pull requests or
   from a fork do not count. The publish workflow refuses anything else, so start a new run if
   needed.
   Compare the preview and intended package manifests.
   The live workflow also compares each preview manifest and both scripts
   byte for byte to the candidate before writing. If any disagree, refresh
   the preview and repeat the learner checks. Rollback uses the archive.
4. Check the candidate's source SHA. Then dispatch
   **💬 SocratiQ · 🚀 Publish (Live)** on `main` with `confirm` set to `PUBLISH`
   and `rollback` empty.
5. Check the job summary for the source and destination commits. Require the
   Pages revision check to succeed. Then require **Verify active SocratiQ URLs
   after cache purge** in the subsequent **Purge Cloudflare Cache** workflow
   to pass for the intended version. Check a fresh browser and an existing
   profile after rollout. Already open tabs may retain the old reader until
   reload. A revision-specific HTTP check does not invalidate browser caches.

For new releases both workflows call `socratiq-build-component.yml`, which validates the exact
commit via `socratiq-validate-dev.yml`, rebuilds, compares both JavaScript files
with the committed artifacts and uploads a same-run package. The write job
checks the manifest, version banners, lengths and SHA-256 digests. Its only
permitted changes are `reader.js`, `study.js` and `release.json` in each
volume's component directory, plus the matching files in the immutable
live archive at `/socratiq/releases/X.Y.Z/` and the initial recovery copy
described above. Preview has no permanent archive.
The workflows share the corresponding taxonomy deployment locks and refuse
non-fast-forward pushes. A live run checks that `main` has not advanced
before deployment, and a preview stops if `dev` has newer reader files. If another publisher wins the race, inspect the
new destination and dispatch again.

## Recovery

If verification fails after a push, the branch may already have changed.
Inspect the branch commit, Pages build status and CDN before retrying.
Verification requests a Pages build on live when necessary and compares each
public file byte-for-byte against the staged release with a revision query.
Preview also checks ordinary URLs. Live checks those URLs in the follow-up
job because the purge runs only after the browser workflow succeeds. This
job uses trusted default-branch code and read-only access to compare every
active embed against the archive and against the URLs learners use. It
checks the active release at checkout time. If another release intervened,
confirm the version in its log. A skipped purge due to missing credentials
still runs the URL checks. A failed or missing check leaves delivery unverified.

To repeat the HTTP check after fixing a cache problem, rerun the failed
follow-up job, or run these commands from the repository root. They check out the
published branch in `destination/` and compare it with the public site without
changing either.

```sh
git fetch origin gh-pages:refs/remotes/origin/gh-pages
git worktree add --detach destination origin/gh-pages
python3 socratiq/scripts/deploy_component.py verify-stable gh-pages
git worktree remove destination
```

To restore a previously archived version, dispatch the same live workflow
from `main` with `confirm` set to `ROLLBACK` and `rollback` set to the exact
published version. Use `0.0.0` to restore the original pre-versioning pair
if the bootstrap archive exists. Rollback keeps the main-only confirmation,
current main revision check and deployment tests.
It skips the dev freshness guard and current build so a failing or expired
development check cannot prevent recovery of reviewed, archived bytes. Restoration
reads the archived package from the checked-out Pages branch, checks it and
writes a new commit to the active volume paths. It preserves release history.
Verify again, then fix the source branch before another book deployment.
If there is no earlier archive, rebuild the last
known good source as a new patch release and follow the preview procedure.

Local deployment tests use disposable Git repositories and simulated HTTP
responses. They check missing or modified files, links, staged paths, archive
immutability, repeat publication, rollback and a local mirror push. GitHub
permissions, branch protection, Pages and the CDN require a live run.
