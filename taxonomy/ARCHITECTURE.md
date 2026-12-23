# Maintaining the taxonomy code and files

The vocabulary is the product. Its durable assets are concept identities, definitions, relationships, editorial decisions, and version history. The explorer, book tooling, and StaffML are consumers of those assets.

The [W3C SKOS Primer](https://www.w3.org/TR/skos-primer/) describes concepts, labels, relationships, and collections. The folder and module layout below is a project engineering decision, not a standards requirement.

There is one authored vocabulary and one formal schema. From this directory, `python -m mlsys_taxonomy` runs the field edition. The optional book adapter calls the same compiler and adds teaching material, exposed from the repository root via `./taxonomy/taxonomy`.

## Where things belong

| Location | Owns | Who changes it |
|---|---|---|
| `taxonomy/taxonomy.yml` | Concepts, browsing homes, relationships, guides, and retired identifiers | Editors, through recorded reviews |
| `taxonomy/schema/` | Formal record definitions and controlled values | Maintainers when the data contract changes |
| `taxonomy/provenance.yml` | Replayable change history tied to content hashes | Maintenance tools |
| `taxonomy/mlsysbook-alignment.yml` | Connections to teaching passages | Editors; this is separate from concept meaning |
| `taxonomy/README.md`, `METHOD.md`, `CHANGELOG.md` | Entry point, editorial method, and release history | Maintainers |
| `taxonomy/reviews/` | Decisions, source evidence, and validation receipts | Reviewers and validation tools |
| `taxonomy/coverage/`, `agreement/` | Evaluation inputs with their declared collection history | Evaluation contributors |
| `taxonomy/method-study/` | Preserved historical study artifacts | Historical recovery and verification tools |
| `taxonomy/src/vocabulary/` | Schema, identity, maintenance, history and export implementation | Developers |
| `taxonomy/mlsys_taxonomy.py` | Public import name and command entry point for a source checkout | Developers |
| `taxonomy/src/` | Field graph, shared framework, review, CLI and standalone build | Developers |
| `taxonomy/src/visualization/` | Diagrams, figures, HTML templates and browser assets | Developers |
| `taxonomy/src/evaluation/` | Coverage, tagging agreement and evidence for including concepts | Developers |
| `taxonomy/src/book/` | Chapter graphs, curriculum, passage evidence, coverage reports and book commands | Book maintainers |
| `taxonomy/tests/` | Unit, regression, integration, portable build, graph, archive, and isolation tests (`test_taxonomy*`, `test_linkml_schema.py`, `test_framework.py`, `test_field_concept_graph.py`, `test_standalone.py`, etc.) | Developers alongside code changes |
| `taxonomy/taxonomy` | Standalone monorepo CLI launcher (`build`, `check`, `refresh`, `audit`, `coverage`, `agreement`) dispatching `mlsys_taxonomy.book.commands` | Taxonomy maintainers |
| [`taxonomy/scripts/`](scripts/README.md) | Thin review, inventory, archive, packet, and historical recovery scripts | Developers |
| `taxonomy/study.js`, `study.css`, `_workspace.qmd` | Shared explorer interface | Website maintainers |
| `taxonomy/src/visualization/templates/`, `vendor/` | Standalone HTML templates and bundled browser library | Website maintainers |
| `taxonomy/atlas.js`, `atlas.yml`, `explorer.js`, `explorer.css`, `volume-maps.qmd` | Book navigation, volume maps and chapter viewers | Book maintainers |
| `taxonomy/index.qmd`, `field.qmd`, `taxonomy-study.qmd` | Quarto entry page and legacy routes | Website maintainers |
| `taxonomy/coverage-ledger.yml` | Editorial decisions about chapter coverage | Book editors |
| `taxonomy/_build/` | Standalone site, archives, checksums and reports | Build tools only |
| `site/scripts/build_concept_explorer.py` | Stage the public allow-list into the website | Website build tooling |
| `taxonomy/downloads/`, generated data/figures/reference files, `site/taxonomy/`, `site/_build/` | Rebuildable publication outputs | Build tools only |
| `staffml/` | Questions and an application consuming stable taxonomy identifiers | StaffML maintainers |

The canonical files use the short names `taxonomy.yml` and `provenance.yml`. Historical receipts retain the original filenames they recorded; public download URLs remain stable. The generated-file contract and ignore rules identify derived artifacts; generated outputs must never become a second authored vocabulary. Inventory counts belong in generated reports and exports, not duplicated assertions in README prose.

The top-level `mlsys_taxonomy.py` points Python at `src/` for submodules. Use `mlsys_taxonomy.vocabulary`, `mlsys_taxonomy.book` and the other qualified imports throughout the repository. Importing the same source as `src.*` would create duplicate module objects. CI runs the field commands in a renamed source copy with the adapter removed.

## Implementation ownership

The modules in `src/vocabulary/` own the vocabulary contract.

| Module | Responsibility |
|---|---|
| `schema.py` | Compile LinkML and check current record, graph, and guide constraints |
| `hierarchy.py` | Validate and export the explicit SKOS hierarchy slice |
| `editorial.py` | Validate and apply accepted changes to a copy of the vocabulary |
| `records.py` | Shared identifier/version syntax, deterministic JSON, and fingerprints |
| `provenance.py` | Verify the change chain and reconstruct provenance state |
| `exports.py` | Produce JSON, CSV, SKOS, GraphML, citation files, and StaffML labels |
| `history.py` | Replay historical campaigns and reconstruct their source ledger |
| `legacy_policy.py` | Pinned historical baselines and study-specific thresholds |
| `metrics.py` | Historical study estimators and their numerical checks |
| `governance.py` | Verify the historical reviewed-release protocol |

Historical rules are preserved for replay and remain distinct from the everyday editorial path. Their thresholds are project history, not ANSI/NISO, ISO, or W3C requirements. Extracting them does not certify the historical study or relax release approval.

`field_graph.py` and `framework.py` load and render the field. `visualization/explorer.py` places the shared HTML in `_workspace.qmd` inside a static page. Quarto includes the same workspace in its website. Both use `study.js`, `study.css` and the bundled graph library. The portable page embeds the compiled `framework-data.json` as inert JSON so local files can open without a web server. The Quarto page reads that file over HTTP.

Follow the [offline browser checks](REFERENCE.md#standalone-build-and-browser-tests)
to test search, navigation and direct entry. Run them against the extracted ZIP
to exercise exactly what a reader receives.

The book adapter resolves stable IDs against the field and checks chapter selections, examples and quotations against the manuscript. A chapter may introduce a local example or a learning goal without creating a field concept. The chapter controls teaching order. The vocabulary controls field meanings and relationships. `books/config/taxonomy-scope.yml` records the intended emphases of the volumes. The book adapter never promotes a proposed match to human approval.

The `./taxonomy/taxonomy` CLI, Quarto pre-render hooks, and Binder's concept-map checker (`binder/topics/concepts/maps.py`) all call this adapter through direct `mlsys_taxonomy.*` imports (adding `taxonomy/` to `sys.path` locally). Both the legacy `binder/cli/core/` compatibility shims (`taxonomy_schema.py`, `taxonomy_editorial.py`, `taxonomy_release.py`, `core.taxonomy`, and related re-export wrappers) and the old `binder concepts` wrapper (`binder/cli/commands/concepts.py`, `binder/cli/core/_taxonomy.py`) have been retired; all callers import the responsible `mlsys_taxonomy.*` module directly, enforced by `binder/tests/repo/test_monorepo_boundaries.py`.

## Dependency direction

Record primitives and pinned policy sit at the bottom. History and metrics use those primitives. Historical governance uses history and metrics. Provenance uses these components to verify earlier decisions. Current schema validation invokes provenance verification where required. Editorial changes and export generation have separate responsibilities.

Package modules must not import Binder or retired compatibility shims. Automated tests check the field package for book imports and the vocabulary modules for cycles between siblings. Book loading adapters are called where integration requires them; the historical study does not acquire responsibility for editing live concepts.

The command scripts coordinate work: read a proposal, call library functions, validate the candidate, write recoverable files, and report the outcome. New rules belong in the library, not duplicated in commands, website JavaScript, or downstream applications.

## Reproducing a build

Follow the [standalone instructions](README.md#build-the-taxonomy-on-its-own). The constraints in `requirements-lock.txt` pin the Python packages. Record `python --version`, `python -m pip freeze`, `dot -V` and the fonts available to Graphviz when comparing machines. A change in font metrics or layout software can change SVG bytes. The build uses sorted archive members and fixed timestamps.

`standalone.py` stages the field inputs and evidence in a fresh directory. It excludes neighboring projects, manuscript alignments and previous build outputs. The book and StaffML records under `coverage/` and `agreement/` are frozen evaluation inputs. They travel with the vocabulary and require neither project to be installed. Removing one breaks historical comparisons, so the build rejects an incomplete set. The field edition counts only the included checklists. It omits the optional `corpus_chapters` and `user_proxy` counts from JSON and leaves their CSV cells blank. Absent passages say nothing about what a book teaches. A book build additionally validates chapter references against the actual book and checks downstream records. Both editions report the same `content_revision` for the same `taxonomy.yml`. Their download manifests and ZIP hashes describe their own bytes and can differ.

To check a distributed site on Linux, run `sha256sum -c standalone-site.zip.sha256` beside the ZIP. On macOS use `shasum -a 256 -c standalone-site.zip.sha256`. The site contains a smaller, separately hashed release archive for reuse of the data alone.

## Publishing

| Workflow | Purpose |
|---|---|
| `taxonomy-build.yml` | Build only this directory in a sparse checkout, test, rebuild and compare the unpacked ZIP. A manual run produces an artifact without deployment. |
| `taxonomy-validate-dev.yml` | Run the portable build and check the book integration, StaffML, the Quarto site and its relationship diagrams. |
| `taxonomy-preview-dev.yml` | On dev, publish checked artifacts from the same run to the preview mirror. |
| `taxonomy-publish-live.yml` | Require a manual `PUBLISH` request, the dev validation gate and validation of the selected commit before publishing to Pages. |

For a live release, the validation workflow reads the HTML chapters from the Pages branch. The compiler checks every authored passage against the manuscripts. It defers links to missing sections before generating the public diagrams, counts and downloads. A missing chapter file stops the release. The next release automatically restores links once their sections appear. Local book builds and dev previews keep the full editorial record.

The public URL is `/taxonomy/`. Only taxonomy publishers write this subtree. The landing site leaves it alone. Both destinations contain the book-aware explorer, `standalone-site.zip` and its checksum. The portable archive can also be hosted independently. The publisher checks revision agreement and download integrity, bundles the presentation assets under the taxonomy path and preserves previous release archives. The public site and live Pages deployment are the same destination.

### Release checklist

1. Start with the [book checks](REFERENCE.md#connections-to-the-book) and
   run the standalone build in a separate directory. Rebuild after changing
   the changelog. The first release entry supplies `downloads/changes.txt`.
2. Push the reviewed commit to `dev`. Wait for **Taxonomy · Validate (Dev)**
   and **Taxonomy · Preview (Dev)** on that commit. Check the
   [preview](https://harvard-edge.github.io/cs249r_book_dev/taxonomy/)
   in light and dark themes on a phone, a tablet and a desktop. Search for
   a stable ID, open its subject and passage, inspect a matrix cell and
   follow a connection in a volume map.
3. After release approval, select **Taxonomy · Publish (Live)** on the
   reviewed branch and enter `PUBLISH`. It checks the recent validation,
   builds the selected commit against published chapters and replaces
   only `taxonomy/` on Pages. This action leaves the books and landing page
   in place.
4. Compare the [live manifest](https://mlsysbook.ai/taxonomy/downloads/manifest.json)
   with the intended vocabulary revision. Verify the standalone checksum,
   open the extracted site offline, and test a published chapter link.
   A successful preview alone cannot confirm publication.

The packaging script adds localized assets to the rendered tree. Run it on
a fresh copy of the Quarto output. Keep that copy separate from the build
directory so a later render cannot pick up an old ZIP or asset directory.

### Checking a rendered site

With the repository root as your working directory, serve the Quarto output
using `python3 -m http.server 8768 --bind 127.0.0.1 --directory site/_build`.
Use the directory URL with its trailing slash. Run the checks in a second
terminal with Playwright and Chromium installed. The layout check also
requires Google Chrome.

```sh
url=http://127.0.0.1:8768/taxonomy/
python3 site/scripts/check_taxonomy_ui.py "$url"
python3 site/scripts/check_taxonomy_relationships.py "$url" --deep
python3 site/scripts/check_concept_map_layout.py "${url}index.html"
```

Inspect the announcement, navigation and search at narrow widths. The
relationship grid scrolls within its frame on a phone. The page itself
should stay within the viewport. Open a populated cell and check that
its statements describe the selected direction.

## Safe maintenance

1. Edit vocabulary content through an accepted review; change code when the rules or representation change.
2. Preserve identifiers, exact history, and old receipt interpretation. New reviews fingerprint the current implementation. Historical receipts keep their original digests. A historical replay and a comparison with today’s script digests answer different questions.
3. Run the regression suite listed in `.github/workflows/taxonomy-validate-dev.yml`. Add a test for a changed invariant or failure path, not merely for a helper's implementation.
4. Run `./taxonomy/taxonomy build`, `./taxonomy/taxonomy check` and `./taxonomy/taxonomy build --check`. Check StaffML after identity, home, or scope changes. Website changes additionally require rendered inspection. Run the [browser checks](#checking-a-rendered-site) against the served site.
5. Compare generated outputs for a behavior-preserving refactor. Changing file organization should not alter vocabulary meaning or public formats.

Coverage is measured separately from pass/fail. A green suite does not imply every branch was exercised. Historical evaluation and release verification need their own fixtures and evidence; report their coverage separately from routine editorial operations.

The working tree's refactor validation receipts are under `taxonomy/reviews/refactor/`. Those receipts identify the tested implementation and the limits of the checks. Public release approval remains separate from code organization and test success.

## Reading conditional relationships in RDF

The Turtle export preserves relationship conditions in `rdf:Statement` records. Each record carries the relationship identifier (`dct:identifier`), endpoints, typed predicate, wording (`rdfs:label`), and application condition (`<https://mlsysbook.ai/taxonomy/scheme#condition>`). Conditions are human-readable text, not machine-executable rules.

Non-hierarchical typed relationships are no longer asserted as bare triples: doing so would discard their qualification for consumers that ignore statement metadata. Ordinary `skos:related` links remain available for browsing. Generic `specializes` links remain directly asserted and materialized as `skos:broader` because they must satisfy the all-instances hierarchy rule.

For example, retrieve the qualified reduction claims with:

```sparql
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX meta: <https://mlsysbook.ai/taxonomy/scheme#>
SELECT ?source ?target ?condition WHERE {
  ?statement a rdf:Statement ;
    rdf:subject ?source ;
    rdf:predicate <https://mlsysbook.ai/taxonomy/relation/reduces> ;
    rdf:object ?target ;
    meta:condition ?condition .
}
```

Consumers of earlier draft Turtle files that queried direct typed triples should migrate to these statement records. JSON and GraphML retain their existing relationship fields.

## Authoring and illustration tools

The authoring system and student interface serve different users. [LinkML](https://linkml.io/) (`taxonomy/schema/mlsys-taxonomy.linkml.yml`) defines the formal YAML metamodel for the taxonomy, mapping classes and slots to W3C `skos:`, `dct:`, and `owl:` URIs and compiling directly to JSON Schema (`mlsys-taxonomy.schema.json`). [VocBench](https://vocbench.uniroma2.it/) supports collaborative management of SKOS vocabularies and OWL ontologies. [Protégé](https://protege.stanford.edu/) supports OWL ontology development and reasoning.

The shared validator in `src/vocabulary/schema.py` checks the YAML against LinkML and validates graph constraints. Both entry points use it. The SKOS hierarchy comes only from `specializes` edges, audited with the Z39.19 all-and-some test; subjects stay collections and never become broader terms. A future editor integration should import/export through that LinkML and SKOS contract, rather than create a second independently edited truth.

The student illustrations use native HTML/SVG and generated, focused Graphviz relationship drawings. This supports readable typography, in-place selection, keyboard controls, deterministic static exports, and the same source data without a dependency on an external visualization service. Cytoscape remains available for graph interactions where it improves the learning task.
