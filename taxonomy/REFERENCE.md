# ML Systems Taxonomy reference

[Get started](README.md) · [Tag material](#tagging-with-the-taxonomy) ·
[Read the diagrams](#how-to-interpret-the-diagrams) ·
[Use the data](#codes-downloads-and-citation) ·
[Test a build](#standalone-build-and-browser-tests) ·
[Review a change](#maintaining-the-taxonomy)

## How this taxonomy is built

The taxonomy covers engineering decisions in conventional prediction,
generative services, agentic systems, and learned components in physical
systems. A topic belongs here when it helps explain a design decision or
its consequences. Applying ML to optimize unrelated systems and studying
algorithms in isolation fall outside this scope.

The initial outline drew on a survey of the field, a textbook inventory,
and a critique of the proposed vocabulary. Editors compare the outline with
syllabi, papers, standards, and engineering tasks. They record boundaries
between subjects, define concepts, and review each relationship as a claim
with conditions. Coverage checks and classification exercises can reveal
missing distinctions. Once an exercise informs a revision, it becomes part
of the evidence used to construct the vocabulary.

[Method](METHOD.md) describes the sources, decisions, evaluation history,
and limitations. Independent expert validation and user studies remain open.
See [Research and teaching boundaries](reviews/frontier.md) for examples of
scope decisions and the [production comparison](reviews/production.md) for
limitations in practice.

## Authoritative records

Start with [`taxonomy.yml`](taxonomy.yml). It contains the browsing outline,
concepts, relationships, guides, declared gaps, and retired IDs. Each
concept's `home` points to a subject. The compiler derives the subject's
concept list from these pointers.

The [schema](schema/) defines permitted fields and values.
[Editorial reviews](reviews/) record the reasoning behind changes.
The [review index](reviews/README.md) explains how to read those records.
[`provenance.yml`](provenance.yml) connects accepted changes to the exact
content they modified. Consult the [changelog](CHANGELOG.md) for release
history. [Architecture](ARCHITECTURE.md#where-things-belong) covers the
[source code](src/) for [vocabulary management](src/vocabulary/),
[evaluation](src/evaluation/), and [visualization](src/visualization/).

## Organizing frame

The outline groups subjects by the engineering questions they address.

| Group | Areas |
|---|---|
| Foundations | Workloads & requirements · Models & architectures · Quantitative system models |
| Stack | Hardware & accelerators · Frameworks, compilers & runtimes · Parallelism & distributed execution · Datacenter infrastructure & fleet |
| Lifecycle | Data engineering · Training & adaptation · Model evaluation & testing · Deployment & serving · MLOps & operations |
| Qualities | Performance, efficiency & benchmarking · Reliability & fault tolerance · Security & privacy · Safety & assurance · Responsible AI · Sustainability & cost |
| System types | Agentic systems · Embodied & physical systems |

A concept can matter to several subjects. Its home gives readers a
predictable place to find it, while secondary links show other uses.
The `rationale` and `placement_examples` in the source explain how editors
choose among plausible homes.

A mechanism that implements a stack layer or lifecycle stage belongs there
even if it also improves efficiency. A mechanism that serves one quality
across layers belongs with that quality. General quantitative models belong
in Foundations. Measures of a particular quality sit with the quality, except
when a lifecycle stage defines them, as serving does for latency targets.

| Concept | Home | Reason |
|---|---|---|
| KV cache | Generative inference | Stores attention state for reuse during decoding |
| KV-cache quantization | Model compression | Applies a compression method shared with weights and activations |
| Speculative decoding | Generative inference | Changes how a serving system generates tokens |
| Activation recomputation | Training memory | Implements a training memory plan |
| Carbon-aware scheduling | Energy & carbon | Reduces emissions across training, inference, and data jobs |
| Kernel fusion | ML compilers | Changes how a compiler combines operations |
| DP-SGD | Privacy & DP | Provides a privacy guarantee |

A system type earns an area when its distinctive mechanisms lack a general
home. Recommendation, multimodal, generative, edge, and distributed settings
cut across areas. Use the explorer's filters to see which subjects apply.

The marker `scope: background` identifies concepts drawn from other
disciplines, such as consensus or feedback control. Instructors decide the
depth students need. Subject size also carries no instructional weight.
Inclusions and exclusions can point to another subject by `[[row-id]]`.
The compiler checks these references. The `gaps` list records topics that
still need review and names a subject for each.

## Tagging with the taxonomy

The source and JSON download include the rules in `tagging_rules`.
Start with what a reader should find or what a student must do.

- Prefer one central concept. Add a second or third only when the item
  depends on it. Leave out prerequisites and passing mentions.
- Use a subject alone for broad coverage. If no concept fits, record the
  missing distinction for review alongside the closest subject.
- Store stable concept and subject IDs. Use the concept's home subject.
  Other subjects offer routes to the same concept.
- Include a workload or platform when the decision depends on it. An
  exercise about memory traffic on a phone can use the memory concept
  alone. An exercise about packaging a model for a phone may need
  On-device deployment.
- Tag a cache-size estimate with KV cache. Use Performance models,
  Workload characterization, or Profiling when the item teaches the method.
- When a question asks how a technique affects a quantity, start with the
  technique. Add the quantity if the question also tests that concept.
- Record depth separately. For example, StaffML pairs the concept or
  subject with a level.
- Resolve retired IDs through `replaced_by`. After a split, review existing
  tags individually. They resolve to the designated replacement in the meantime.

A search match helps locate a definition. Check `reviewed_terms` before
treating a search term as a synonym. A term in `aliases` can name a narrower
idea or a particular implementation. Only explicit synonym or acronym
decisions qualify for SKOS alternative labels. The [adoption review](reviews/adoption.md)
describes proposed mappings to external vocabularies.

### Classification evaluation

The standalone build checks the recorded [coverage checklists](coverage/)
and [tagging decisions](agreement/) and writes `_build/reports/coverage.json`
and `_build/reports/agreement.json`. These reports summarize recorded judgments
against the current revision. They do not repeat the original evaluation. To assess use on fresh material, follow the
[independent review protocol](reviews/human-review.md). The [historical study](METHOD.md#historical-study-and-evidence-recovery)
explains what can be recovered from the [preserved records](method-study/).

## Website

The [explorer](https://mlsysbook.ai/taxonomy/) offers several ways to locate
a concept. The URL preserves the selected view and filters.

| View | How to use it |
|---|---|
| Concept map | Follow links between subjects or select a grid cell to inspect claims and conditions. A concept page separates incoming from outgoing relationships. |
| [Matrix](https://mlsysbook.ai/taxonomy/#view=matrix) | Browse subjects by group and area. Choose **Show concepts**, highlight a system type, or apply a role or learning path. The book edition adds a volume overlay. |
| Entry pages | Follow the sidebar or breadcrumb from an area to its subjects and concepts. Look up a definition and the evidence for its use. |
| [Guides](https://mlsysbook.ai/taxonomy/#view=guides) | Find core subjects for a role, trace a production symptom to possible causes and checks, or follow a learning path. |
| [Glossary](https://mlsysbook.ai/taxonomy/#view=glossary) | Filter terms, definitions, and search terms by text and area. |
| Printable outline | Print or save the expanded outline from **Download & cite**. |

The JSON release includes the guides. Each symptom distinguishes possible
causes, measured quantities, checks, and changes to try. The compiler checks
the subject and concept IDs and requires a link from each check or proposed
change to a cause or quantity.

### How to interpret the diagrams

The grid counts statements from the row area to the column area. For
example, [this filtered cell](https://mlsysbook.ai/taxonomy/#view=concept&diagram=grid&family=eval&from=evaluation&target=training)
shows verification and trade-off statements from evaluation to training.
Each statement counts once under its endpoints' home subjects, even when a
concept appears under several subjects. Direction follows the written
statement, including for symmetric alternatives and trade-offs.

The margins exclude the diagonal. The circle omits statements within a
single subject and groups the rest by ordered subject pair. A blank cell
means no link appears under the selected filter. For failures, look for
causes under **Bottlenecks & limits** and responses under **Levers & mitigations**.

## Relationships

Read the source, predicate, target, and condition together. For example,
request batching can increase tail latency because early arrivals wait
for other requests. If batching shortens the queue enough, the total delay
can fall. The condition determines which comparison applies.

The source's `relations` list supplies a forward and inverse phrase for each
relation. Each `relationships` entry adds specific wording in `predicate`
and a qualification in `conditions`. The compiler checks the relation and
its `kind` and rejects duplicate concept pairs. Sparse connections invite
editorial review. Additional links need support of their own.

In the JSON release, join a concept's `references` to `readings` by ID.
A `reading_scope` of `family` supplies background on the broader topic.
A scope of `concept` addresses the individual concept. A relationship's
reading basis still requires a separate check against the stated claim.
See [conditional relationships in RDF](ARCHITECTURE.md#reading-conditional-relationships-in-rdf)
to query the wording and conditions together.

## Codes, downloads, and citation

Display codes identify a position in the outline. A group letter precedes
the area and subject numbers. For example, `P4.3` names a subject in
Lifecycle › Deployment & serving. Lifecycle uses P for process to avoid
confusion with StaffML depth levels. Display codes may change between
versions. Save the permanent IDs with the material they describe.

On a concept or subject page, **Copy JSON tag** includes the ID, `version`,
and `content_revision`. For example, KV cache has `concept_id`
`mlsys.kv-cache` and `subject_id` `llm-inference`. A subject-only tag omits
`concept_id`. Check IDs against the matching revision. Join the CSV files on
`subject_id`. A concept in the full JSON release calls this field `home_id`.

The [public downloads](https://mlsysbook.ai/taxonomy/#bok-release) appear
under `_build/site/downloads/` in a standalone build and `taxonomy/downloads/`
in the book build. The book edition adds passage links and evidence from the
repository. The standalone edition leaves those passages empty and omits
optional chapter and user counts, leaving their CSV cells blank.

| File | Contents |
|---|---|
| `mlsys-taxonomy-subjects.csv` | One row per subject with its code, group, area, definition, concept list, IDs, teaching pointers, version, and revision |
| `mlsys-taxonomy-concepts.csv` | One row per concept with its term, aliases, definition, home subject, background status, teaching pointers, evidence counts, IDs, version, and revision |
| `mlsys-taxonomy.json` | Outline, definitions, reviewed terms, readings, relationships, tagging rules, placement examples, guides, gaps, retired IDs, and source revision |
| `mlsys-taxonomy.linkml.yml` | LinkML classes, fields, controlled values, and URI mappings |
| `mlsys-taxonomy.schema.json` | JSON Schema for validating the full release |
| `mlsys-taxonomy.ttl` | SKOS collections, concepts, history notes, qualified relationship statements, deprecated IDs, and revision. Only `specializes` maps to `skos:broader`. |
| `mlsys-taxonomy-relations.ttl` | OWL properties for controlled relations and their conditions |
| `mlsys-taxonomy.dcat.ttl` | DCAT dataset and distribution metadata |
| `mlsys-concept-graph.graphml` | GraphML for Gephi, yEd, Cytoscape, or a graph database |
| `CITATION.cff`, `mlsys-taxonomy.bib` | Versioned citations in Citation File Format and BibTeX |
| `changes.txt` | Release notes |
| `manifest.json` | Source revision, citation, license, and SHA-256 digests of the other downloads |
| `../releases/mlsys-taxonomy-<version>-<digest>.zip` | Snapshot of the data files and manifest |

Credit the taxonomy using the citation from the release. The [CC BY 4.0
license](LICENSE.md) covers the taxonomy data. The book text has separate
terms.

### Reproducing a release

Several drafts can share a version. The `content_revision` records the
SHA-256 digest of `taxonomy.yml`. The same source revision can produce
different archive hashes because the editions include different evidence.

Keep the archive and its filename. In `_build/site/framework-data.json`,
`release.archive` gives the data archive path relative to `_build/site/`.
Compare the ZIP digest with `release.archive_sha256`, then verify the
extracted files against `manifest.json`. The separate checksum beside
`standalone-site.zip` covers the whole website.

For a review packet with book evidence, build the book edition and run
`python3 binder/tools/audit/archive_taxonomy.py OUTPUT_DIR` from the
repository root. Choose a new output directory. Its manifest identifies
the ZIP, [evidence inventory](METHOD.md#what-the-evidence-counts-mean)
in `inventory.json`, and review sheets under `expert/`. The
[archive command](reviews/lifecycle.md) also saves the authoring record
and can compare two public JSON releases. Historical inventories under
`reviews/` describe their original drafts.

## Standalone build and browser tests

To export committed sources from the MLSysBook repository root, run
`git archive -o taxonomy-source.zip HEAD taxonomy LICENSE.md`. Extract the
archive and follow the [standalone instructions](README.md#build-the-taxonomy-on-its-own)
inside `taxonomy/`. The site ZIP contains the compiled data and interface.
Use the source archive to rebuild or change the vocabulary.

The command name `mlsys_taxonomy` stays the same if the source directory
moves or changes name. Keep the evidence directories, including
`method-study/`, with the source. On Windows, activate the environment in
PowerShell with `.venv\Scripts\Activate.ps1` and use the environment's
`python.exe` for the remaining commands. CI uses Python 3.12.

The `check` command validates vocabulary records, change history, evaluation
records, and explorer inputs. The `build --check` command flags missing,
changed, and unexpected files. Match Python dependencies, Graphviz, and fonts
when comparing diagram bytes. See [Reproducing a build](ARCHITECTURE.md#reproducing-a-build)
for checksum verification and environment details.

Serve `_build/site/` or extract `_build/standalone-site.zip` into a web root.
Evaluation reports stay under `_build/reports/`. For a local HTTP preview, run
`python3 -m http.server 8000 --bind 127.0.0.1 --directory _build/site` and
open [the local explorer](http://127.0.0.1:8000/). External references and
feedback submission require an internet connection.

To exercise the standalone version in browsers, run the optional tests from
the same source directory. Substitute the extracted folder for `_build/site`
to test a distributed archive.

```sh
python3 -m pip install playwright==1.58.0
python3 -m playwright install chromium webkit
python3 tests/check_offline.py _build/site
python3 tests/check_offline.py _build/site --browser webkit
```

## Connections to the book

The optional [book adapter](src/book/) connects the field vocabulary to
[MLSysBook chapters](https://github.com/harvard-edge/cs249r_book/tree/dev/books).
The same IDs can tag [teaching materials](https://mlsysbook.ai/instructors/),
[labs](https://github.com/harvard-edge/cs249r_book/tree/dev/labs), and
[StaffML questions](https://github.com/harvard-edge/cs249r_book/tree/dev/staffml).
Subject-level `book_chapters` pointers
support reading suggestions and the volume overlay. The
[alignment file](mlsysbook-alignment.yml) connects field concepts with
individual passages. A related passage alone establishes neither synonymy
nor depth of instruction.

In a chapter's `*_concepts.yml`, `concept_map.learner_graph.field_example`
selects relationships by ID. Authors supply the question, context, section,
and quotation for each comparison. The compiler resolves field terms and
conditions and checks the quotation against the manuscript. Keep local
examples and teaching sequences in the chapter. A reusable mechanism
missing from the vocabulary can enter [editorial review](#maintaining-the-taxonomy)
separately. See the [chapter authoring guide](https://github.com/harvard-edge/cs249r_book/blob/dev/docs/CONCEPT_MAPS.md)
for a worked example.

Run these commands from the full repository root in an activated Python
environment with Graphviz on the path. The book CLI also needs Rich.
After changing the vocabulary, build first so that the check compares the
new StaffML labels with the current records.

```sh
python3 -m pip install -r taxonomy/requirements.txt 'rich>=13'
./binder/binder concepts build
./binder/binder concepts check
./binder/binder concepts build --check
./binder/binder concepts audit
```

The book build also generates the StaffML lookup data. Run
`./binder/binder concepts coverage --check` to check the coverage records
or `./binder/binder concepts agreement --check` to recompute recorded
tagging agreement. The separate `audit` command compares the
[proposed volume plans](https://github.com/harvard-edge/cs249r_book/blob/dev/books/config/taxonomy-scope.yml)
with chapter goals, passages, examples, and learning objectives.
Consult the [chapter ledger](coverage-ledger.yml) for the claim, proposed
match, reviewer, and cited section. An automated proposal still needs
human review. The [curriculum review guide](https://github.com/harvard-edge/cs249r_book/blob/dev/docs/CONCEPT_COVERAGE_AUDIT.md)
explains how to inspect unresolved goals and stale evidence.

For website regression checks, see [Safe maintenance](ARCHITECTURE.md#safe-maintenance).
To compare diagrams with the source, install Playwright, Chromium, and PyYAML,
then run `python3 site/scripts/check_taxonomy_relationships.py URL --deep`
against the served taxonomy page.

## Maintaining the taxonomy

Follow the [construction and maintenance protocol](METHOD.md#construction-and-maintenance-protocol)
for changes to the field vocabulary.

1. Search across areas, including labels, aliases, definitions, and retired IDs.
2. Record the proposed meaning, the indexing task, and the supporting sources.
   Decide whether the term names a distinct concept, a synonym, a narrower
   term, or a related mechanism.
3. Review placement, the definition, aliases, and every affected relationship.
   Document disagreements and the decision.
4. Preview the proposal against the current source. Compare the candidate
   with the originals and preserve the preview for recovery.
5. After approval, apply the reviewed change to the same baseline. Check
   the build, evaluation records, exports, rendered site, and affected tools.
6. Record the version and rationale in the changelog. Obtain release
   approval before deploying.

Use the [worked review](reviews/mechanism-boundaries/accepted-sparse-attention.json)
as a format example. Prepare a new `REVIEW.json` with the current baseline,
proposed fields, sources, rationale, reviewer, and affected relationships.
Use a fresh output directory for each run from the taxonomy source directory.

```sh
python3 -m mlsys_taxonomy review REVIEW.json ../taxonomy-preview
# Only after inspecting and approving the preview
python3 -m mlsys_taxonomy review REVIEW.json ../taxonomy-applied --apply
```

For the book edition, run
`python3 binder/tools/audit/review_taxonomy.py REVIEW.json OUTPUT_DIR` from
the repository root to check chapter references as well. Add `--apply` only
after reviewing the candidate.

The command validates the change, preserves the provenance chain, and
rejects stale records and ID reuse. See the [operation guide](reviews/lifecycle.md)
for corrections, additions, term decisions, moves, splits, retirements, and
draft version changes. The [maintenance policy](METHOD.md#maintenance-cycle)
describes which changes require additional review.

## Related work

[ANSI/NISO Z39.19](https://www.niso.org/publications/ansiniso-z3919-2005-r2010)
and [ISO 25964](https://www.niso.org/schemas/iso25964) inform vocabulary
management. [W3C SKOS](https://www.w3.org/TR/skos-reference/) provides the
[representation conventions](https://www.w3.org/TR/skos-primer/) for concepts,
labels, hierarchies, associations, and collections. The
[standards assessment](METHOD.md#standards-assessment) records where
conformance remains open.

[CS2023 knowledge areas](https://csed.acm.org/knowledge-areas/) help identify
adjacent computing foundations. [Software Engineering for Machine Learning](https://www.microsoft.com/en-us/research/publication/software-engineering-for-machine-learning-a-case-study/)
describes engineering workflows. [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
informs production-readiness and testing questions. The
[NIST AI RMF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)
contributes a risk perspective.

[A Taxonomy of ML for Systems Problems](https://research.google/pubs/a-taxonomy-of-ml-for-systems-problems/)
organizes ML applied to systems problems.
[An architectural perspective on MLOps](https://doi.org/10.1016/j.infsof.2026.108029)
organizes operational architecture. A systematic comparison with these
neighboring scopes remains open.
