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

Both book publishers preserve the installed reader and Study pair, even
before the first browser promotion. An incomplete pair stops the build. A new
volume without either script starts with its book's bundled files.

During the first live promotion the publisher checks that all unpinned
volumes use identical bytes. It archives those original scripts with a
checksum manifest under the reserved recovery version `0.0.0` in the same
commit as the new release. This identifier preserves the pre-versioning
scripts, which the changelog calls 0.3, without adding a banner. It cannot
be used for a new release.
Mixed pins, divergent legacy copies or an existing bootstrap archive during
initialization stop promotion. Inspect the destination before retrying.
After promotion the book publishers preserve the active manifest too.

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
   (rm -f /tmp/live-reader.js &&
     curl -fLo /tmp/live-reader.js https://mlsysbook.ai/vol1/shared/assets/scripts/socratiq/reader.js &&
     cd socratiq && SOCRATIQ_READER=/tmp/live-reader.js npm run test:quizzes)
   ```

   The first release is an exception. The live build of November 24, 2026 has
   no graded self-checks, so every chapter fails with a timeout waiting for
   `.sq-overview`. Any other failure is a real problem. Build the new book and
   replace `reader.js` and `study.js` in the rendered output, not in
   `books/shared`, with the live files. Serve that folder with
   `python3 -m http.server`, since `quarto preview` would render it again.
   Then check that a chapter has no console errors, the tutor opens and the
   answers unfold.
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
   tests, preview on `dev`, merge to `main`, and an approver who is available.
   The sections below describe each step.
4. Publish the book and check a chapter in each volume.
5. Publish SocratiQ. Only now announce features that the new guides describe.

If step 1 fails for a later release, do not publish the book yet. First
release a SocratiQ version that handles both the old and new pages and confirm
it is live. Then publish the book. Drop support for the old pages in a later
version. After the book is out, do not roll SocratiQ back past the version
that handles both. Restore the previous book first if you must.

## Prepare and check a version

From `socratiq/`, use Node 22 and the committed lockfile. Choose a stable
`X.Y.Z` version. While the version is below 1.0, increment the patch for
compatible fixes and the minor for new features or any change to the embed,
the quiz markup, section anchors or storage. Move to 1.0 once SocratiQ has
been used in courses and those contracts are stable. From then on,
incompatible changes to them require a new major version.
Plan a backward-compatible data migration before releasing any storage change.
A JavaScript rollback cannot undo modifications to browser storage.
Before testing an upgrade or rollback, download progress from the current
reader and close older book tabs. Older versions can discard award fields
when saving and may reject newer backups. The current reader can open
earlier progress files. Preview build 1.4.0 can skip a volume containing a
completion date saved by preview build 1.5.0 or by 0.4.0 when it exports a
backup. Use the current reader for exports before rolling back. Keep course
plans separately and avoid saving details on a shared device. Reopen each
completed chapter once to credit marks that predate chapter badges. The compatibility copy is best effort when
storage is full and cannot reconstruct missing historical corrections.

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
and generated artifacts in `books/shared/assets/scripts/socratiq/` and
`binder/tools/scripts/socratiQ/bundle.js` together. Keep `dist/` untracked.
Do not change released bytes under an existing version. A repeat publish of
the same bytes is safe.

## Repository setup

- Use the existing dev mirror `harvard-edge/cs249r_book_dev` on branch
  `main`. The repository variable `DEV_REPO_URL` must reference this mirror.
  Give `SSH_DEPLOY_KEY` write access only to that mirror.
- Live delivery expects the root of `gh-pages` to serve
  `https://mlsysbook.ai/`. Before enabling releases, configure the
  `socratiq-browser-production` GitHub environment with required reviewers,
  no self-approval and only the protected `main` branch. The workflow names
  the environment. Repository administrators configure the protections.
  The confirmation job reads the environment before scheduling deployment.
  Missing reviewers, self-approval or an unrestricted branch policy stop
  both publishing and rollback. Verify the branch rule selects only main.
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

1. After the reviewed change reaches `dev`, open **Actions → SocratiQ browser
   preview (dev)** and dispatch on `dev`. This is manual so a routine source
   edit cannot silently replace the reader for every preview volume.
2. Check [the dev site](https://harvard-edge.github.io/cs249r_book_dev/).
   In each volume, try a reading mark, reload, a checkpoint or recall prompt,
   the progress dashboard, and Study tools. Check a backup and restore in a
   separate browser profile. Include phone keyboard and dark-mode checks.
3. Once the approved candidate reaches `main`, confirm **SocratiQ validation**
   on `dev` is green within the publish guard's window. Rerun that validation
   on `dev` if stale. Compare the preview and intended package manifests.
   The live workflow also compares each preview manifest and both scripts
   byte for byte to the candidate before writing. If any disagree, refresh
   the preview and repeat the learner checks. Rollback uses the archive.
4. Dispatch **Actions → SocratiQ browser publish (live)** on `main` with
   `confirm` set to `PUBLISH` and `rollback` empty. Review the source SHA
   and approve the protected deployment only after checking the candidate.
5. Check the job summary for the source and destination commits. Require the
   Pages revision check to succeed. Then require **Verify active SocratiQ URLs
   after cache purge** in the subsequent **Purge Cloudflare Cache** workflow
   to pass for the intended version. Check a fresh browser and an existing
   profile after rollout. Already open tabs may retain the old reader until
   reload. A revision-specific HTTP check does not invalidate browser caches.

For new releases both workflows call `socratiq-component-build.yml`, which validates the exact
commit via `socratiq-validate.yml`, rebuilds, compares both JavaScript files
with the committed artifacts and uploads a same-run package. The write job
checks the manifest, version banners, lengths and SHA-256 digests. Its only
permitted changes are `reader.js`, `study.js` and `release.json` in each
volume's component directory, plus the matching files in the immutable
live archive at `/socratiq/releases/X.Y.Z/` and the initial recovery copy
described above. Preview has no permanent archive.
The workflows share the corresponding taxonomy deployment locks and refuse
non-fast-forward pushes. A delayed run checks the current source branch
against its dispatch SHA before deployment. If another publisher wins the race, inspect the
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
follow-up job, or run the following from the repository root with a fresh
copy of the published branch at `destination/`. This command only reads
files and public URLs.

```sh
python3 socratiq/scripts/deploy_component.py verify-stable gh-pages
```

To restore a previously archived version, dispatch the same live workflow
from `main` with `confirm` set to `ROLLBACK` and `rollback` set to the exact
published version. Use `0.0.0` to restore the original pre-versioning pair
if the bootstrap archive exists. Rollback keeps the main-only confirmation,
protected environment, current main revision check and deployment tests.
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
