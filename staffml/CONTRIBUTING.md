# Contributing to StaffML

Thanks for your interest. This guide covers contributing to the StaffML vault
(question corpus) and the site (`staffml/app/`).

For how the parts fit together, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Quick start

You need Python 3.12 or later and Node.js 22.

```bash
# 1. Clone the repository and stay at its root
git clone https://github.com/harvard-edge/cs249r_book.git
cd cs249r_book

# 2. Install the vault command-line tool
pip install -e "staffml/vault-cli[dev]"
vault --help

# 3. Build the question database and serve it locally
vault build --local-json
vault api --port 8002

# 4. In a second terminal, run the site against it
cd staffml/app
cp .env.example .env.local
# in .env.local, set NEXT_PUBLIC_VAULT_API=http://localhost:8002
npm ci
npm run dev
# visit http://localhost:3000
```

The build rewrites `staffml/app/src/data/vault-manifest.json`. Do not commit
that change. You do not need a Cloudflare account. If a step fails, open an issue with the
command and its output.

---

## What can I contribute?

| Contribution type | Where | How |
|---|---|---|
| New question | `vault/questions/<track>/<area>/` | `vault new`; see [`AUTHORING.md`](vault/AUTHORING.md) |
| Fix a question | same | `vault edit <id>` |
| Change a level or zone | same | `vault edit <id>` and change the field |
| New topic | `vault/schema/taxonomy_data.yaml` (and `schema/enums.py`) | PR with a §7 entry in EVOLUTION.md |
| Website UX | `staffml/app/src/` | Next.js |
| Worker API | `staffml/vault-worker/` | Wrangler project |
| Schema evolution | `vault/schema/` | RFC-style PR per EVOLUTION.md |
| New `vault-cli` subcommand | `vault-cli/src/vault_cli/commands/` | Land with tests + docs update |

---

## Workflow

### Branching

- Start from `dev` for standalone work: `git checkout -b feat/short-description dev`.
- One logical change per branch. Atomic commits. No `git add -A` on vault changes.
- No `Co-Authored-By` tags, no "made with <tool>" footers. Commit messages read like regular engineering work.

### Before opening a PR

```bash
vault check --strict                 # invariants
pytest staffml/vault-cli/tests/      # vault-cli tests
vault codegen --check                # LinkML ↔ Pydantic/DDL/TS drift check
```

CI re-runs these. PRs are merge-blocked on red CI.

### PR review

- Corpus PRs: at least one maintainer review, CI green.
- Code PRs (vault-cli, worker): one review, CI green.
- Schema changes: follow [`EVOLUTION.md`](vault/schema/EVOLUTION.md).

### Provenance honesty

Every question's `provenance` field must honestly reflect how it was made:

- `human`: written from scratch by a human.
- `llm-draft`: machine-drafted; not yet human-reviewed.
- `llm-then-human-edited`: an LLM draft substantially revised by a human (the
  common case). `generation_meta.human_reviewed_at` records when.
- `imported`: from an external source (e.g., book, published paper). Include
  source in `tags`.

Misattributing LLM content as `human` is a correctness bug, not a style nit.

### Author attribution

`vault new` fills in `authors` from your `git config user.email`. This is public,
so change it if you would rather use another address.

---

## Style

- Keep questions focused on a **single concept**. "Good napkin math" is usually
  a signal; "grab-bag of facts" is usually a code smell.
- Use realistic hardware specs. Check the
  [MLSys·im hardware data](../mlsysim/mlsysim/hardware/data/) for reference values.
- Paper-cite URL format only: `https://mlsysbook.ai/book/chapters/<slug>`.
- Scenarios are plaintext; solutions and napkin math can use restricted
  Markdown + KaTeX.

---

## Things that block external PRs from merging

1. **Provenance lie**: `vault mark-exemplar` or `vault promote --reviewed-by`
   fields that don't match git committer.
2. **Registry mutation**: any commit that deletes lines from
   `id-registry.yaml`. The registry is append-only.
3. **Schema mixing**: questions at different `schema_version` in the same PR.
4. **Unsigned schema-evolution PR**: schema bumps require two maintainer
   approvals.

---

## License

The corpus under `staffml/vault/` is licensed **CC-BY-NC-4.0**; see
[`vault/questions/LICENSE`](vault/questions/LICENSE). Summary:

- **Share and adapt for non-commercial purposes** with attribution.
- **Commercial use** (training a paid product on the corpus, selling access,
  building paid services around it) requires separate written permission
  from the copyright holders. Contact: `vjreddi@g.harvard.edu`.
- Contributions to the corpus are assumed to be offered under the same
  CC-BY-NC-4.0 terms. Do not submit content you are not entitled to license
  this way.

The `staffml/vault-cli/` tooling is a separate artifact; its license is
unchanged from the repository's historical state.

---

## Asking for help

- Architecture questions → read [`ARCHITECTURE.md`](ARCHITECTURE.md).
- "Is this bug or intended?" → open an issue with the command you ran and the
  output.

---

**Thanks for contributing.**
