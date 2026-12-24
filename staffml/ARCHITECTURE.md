# StaffML architecture

StaffML is a website for practicing ML systems interview questions. Every question is a YAML file in this repository. A Python tool, `vault`, checks those files and compiles them into the data that the website and its question service use.

This page covers how the parts fit together, the rules that must hold, and how a release goes out.

## From question to website

```
vault/questions/<track>/<area>/<id>.yaml     vault/chains.json, vault/schema/
                     │                                    │
                     └────────── vault check ─────────────┘
                                      │
                                 vault build
                     ┌────────────────┴────────────────┐
          corpus-summary.json                       vault.db
        (titles, tracks, levels)                (full questions)
                     │                                 │
             website, app/                Cloudflare D1 + vault-worker/
                     └── loads full text and search from ──┘
```

The website ships with a small summary of every question. It fetches the scenario, the solution, and search results from the question service when a reader needs them. For local development, `NEXT_PUBLIC_VAULT_FALLBACK=static` makes the site read a full local copy, so no Cloudflare account is needed.

## Where things live

| Path | What it holds |
|---|---|
| `vault/questions/` | The questions, one YAML file each |
| `vault/chains.json` | Ordered sequences of related questions |
| `vault/schema/` | Allowed fields and values, topics, and topic prerequisites |
| `vault/release-policy.yaml` | Which questions count as published |
| `vault/id-registry.yaml` | Every ID ever assigned |
| `vault-cli/` | The `vault` command |
| `vault-worker/` | Question service, backed by a D1 database |
| `app/` | The Next.js website |
| `app/worker/` | AI interviewer service |
| `app/analytics-worker/` | Anonymous usage events |
| `paper/` | The StaffML paper, with numbers generated from the vault |

The [Cloudflare inventory](CLOUDFLARE.md) lists the deployed services. Current question counts are in `app/src/data/vault-manifest.json`.

## Rules that must hold

1. **The YAML files are the source.** Never edit `vault.db`, `corpus.json`, or `corpus-summary.json` by hand.
2. **The path matches the content.** A question sits at `<track>/<area>/<id>.yaml`, and its `track`, `competency_area`, and `id` fields say the same thing.
3. **IDs are permanent.** The registry only grows. CI rejects a change that removes a line from it.
4. **Chains live only in `chains.json`.** Each chain stays within one topic, and its levels never go down.
5. **One filter decides what is published.** Everything that exports questions uses `vault_cli/policy.py`, so the website and the paper apply the same rule.
6. **Generated types stay in step with the schema.** `vault codegen --check` fails if the models, the D1 schema, or the TypeScript types change without their recorded hashes.

`vault check --strict` enforces rules 2 and 4, along with field formats, topic names, and prerequisite cycles. It runs in CI.

## Release identity

Each build has a `release_hash`: one SHA-256 value computed from the published questions, topics, chains, zones, and release policy. The same content always gives the same hash, so a paper can cite an exact version. The hash covers the content, not the SQLite file, whose bytes can vary between builds. The code is in `vault_cli/hashing.py`. If you change how it normalizes text or which fields it covers, bump `CANON_VERSION`.

The question service keys its cache by release ID, so a new release never serves old answers from that cache.

## Releasing

Run the **StaffML · Publish (Live)** workflow (`.github/workflows/staffml-publish-live.yml`). It:

1. requires passing validation runs for the site and the vault;
2. picks the version number and builds the site data from the YAML files;
3. tests, builds, and deploys the website to GitHub Pages;
4. reloads the D1 database with `ship_d1.py` and deploys the question service;
5. commits the updated site data and tags the release `staffml-v<version>`.

The database reload drops and recreates the tables. Before it starts, `ship_d1.py` prints the command that restores the previous data with Cloudflare's [Time Travel](https://developers.cloudflare.com/d1/reference/time-travel/), which keeps 7 or 30 days of history depending on the plan. To undo a whole release, restore the database if needed, then fix or revert the change and publish again.

## Working on it

```bash
pip install -e "staffml/vault-cli[dev]"
vault check --strict
pytest staffml/vault-cli/tests

cd staffml/app && npm ci
npm run dev        # builds the local question data, then starts the site
npm test
```

## Further reading

- [Contributing](CONTRIBUTING.md)
- [Writing questions](vault/AUTHORING.md)
- [Question and chain IDs](vault/docs/ID_SCHEMES.md)
- [Changing the schema](vault/schema/EVOLUTION.md)
- [AI interviewer service](app/worker/README.md)
