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
For a coordinated release, publish compatible book HTML first. Once a volume
has an active release manifest, the dev and live book publishers preserve
the deployed browser component across book rebuilds. This prevents a book
release from silently changing the learner experience or undoing a rollback.
A volume with no previous component manifest starts with its book's bundled
files. Keep the reviewed bundles in source for local builds. The live archive
is separate from the volume trees.

## Prepare and check a version

From `socratiq/`, use Node 22 and the committed lockfile. Choose a stable
`X.Y.Z` version. Increment the patch for compatible fixes, minor for new
compatible features, and major for incompatible embed or storage changes.
Plan a backward-compatible data migration before releasing any storage change.
A JavaScript rollback cannot undo modifications to browser storage.

```sh
npm ci
npm version minor --no-git-tag-version
npm run build:component
npm run verify:component
npx playwright install chromium webkit firefox
npm run test:reader:browser
npm run test:local
npm run test:gateway
python3 -m unittest discover -s tests -p 'test_deploy*.py'
```

Run the version command once per intended release. Omit it when checking an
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
- Each volume home must already load exactly one shared reader script with
  the matching `data-volume`. Each site must already contain regular `reader.js` and `study.js` files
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
live archive at `/socratiq/releases/X.Y.Z/`. Preview has no permanent archive.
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
published version. Rollback keeps the main-only confirmation, recent green
dev guard, protected environment and deployment tests. It deliberately skips
the current component rebuild because a broken build should not prevent
recovery of reviewed, archived bytes. Restoration
reads the archived package from the checked-out Pages branch, checks it and
writes a new commit to the active volume paths. It preserves release history.
Verify again, then fix the source branch before another book deployment.
If there is no earlier archive, including the first rollout, rebuild the last
known good source as a new patch release and follow the preview procedure.

Local deployment tests use disposable Git repositories and simulated HTTP
responses. They check missing or modified files, links, staged paths, archive
immutability, repeat publication, rollback and a local mirror push. GitHub
permissions, branch protection, Pages and the CDN require a live run.
