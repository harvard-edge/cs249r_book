# Chapter concept maps and the explorer

A field concept has one stable ID, preferred label, definition and home in
[`taxonomy/taxonomy.yml`](../taxonomy/taxonomy.yml). A chapter selects what to
teach in `*_concepts.yml`. Its question, teaching order, worked example and
supporting passage belong to the book. The [book adapter](../taxonomy/src/book/) joins these records at build time via [`./taxonomy/taxonomy`](../taxonomy/taxonomy). The [field explorer](../taxonomy/README.md#build-the-taxonomy-on-its-own) builds independently.

## Authoring a chapter view

Select a field relationship by ID in `concept_map.learner_graph.field_example`.
Choose the question first. Read the relationship in its stored direction,
including its conditions, then verify that the chapter supports the comparison.
The [Model Serving contract](../books/vol1/13_model_serving/model_serving_concepts.yml)
illustrates how two comparisons of batching can lead to different conclusions.

- Write a `question` and one or more `links`. Each link has a `relationship` ID,
  a short `context` explaining the application, a local `section` ID and a
  verbatim `quote` of at least six words from that section. Preserve manuscript
  markup. The adapter checks the quote after normalizing whitespace. A matching
  quote establishes traceability. Editors still check the reasoning.
- Optionally add a `check` with a `question` and an `answer`. Include the
  assumption that would change the answer.
- The adapter resolves the endpoints, terms, subject links, predicate, conditions
  and definitions from the taxonomy. The HTML filter displays this small map
  after the learning objectives. Readers can then explore the volume graph.
- For a learner node using a field term, write `label_from: mlsys.tiling`
  in place of a literal `label`. The node needs an explicit passage link
  to that ID in [the book alignment](../taxonomy/mlsysbook-alignment.yml).
  The ID selects the term when the passage links to several concepts.
  A local `summary` explains what the term does here. The viewer retrieves
  the field definition separately.
- Use a local `label` for a teaching distinction. For example, the data
  locality invariant in System Paradigms rules out remote execution when
  transfer alone costs too much time. Its field link points to execution
  placement. The field term *data locality* concerns memory accesses.
- Keep local reasoning in `learner_graph.relationships` when it depends
  on chapter-specific assumptions. An arrow in a volume map can express a
  step in an argument. Sharing a subject never establishes that step.

The same records generate chapter viewers, website maps, per-volume catalogs,
and the series teaching overview. Edit the inputs and regenerate the JSON,
DOT, SVG and HTML. The [author comparison](CONCEPT_COVERAGE_AUDIT.md) is a
local build output.

### Checking a rendered volume

Append `#chapter-concepts` to a chapter URL to open its example. The author
comparison uses this link. A separate link in the example opens the supporting
section in the same tab.

After rendering the volume, serve its HTML over HTTP. Point the browser
check at the directory containing the chapter folders. For a server rooted at
`books/_build/html-vol1`, run

```sh
./taxonomy/taxonomy build --check --vol1
python3 site/scripts/check_chapter_concepts.py vol1 http://localhost:8000/vol1/
```

The first command checks the generated files against the sources. The second
uses Playwright and Chromium to open each example at desktop and phone widths.
It checks the question's visibility, relationship direction and conditions,
definitions, subject links, section destinations and embedded volume map.

## Student navigation and information architecture

The primary object is **one concept map per volume**. Chapters are
locations and highlights inside that graph, not separate ownership trees.
A student selects a volume, sees its broader conceptual structure, selects a
chapter to highlight its concepts, and follows labeled connections into other
chapters without replacing or rearranging the map. Zoom-to-chapter and
zoom-to-connections retain the same graph geometry. Concept selection and
chapter highlights persist in the expanded tab's URL.

The default volume maps unpack selected teaching claims into smaller learner
concepts and source-backed relationships across chapters. They are a first editorial draft of the major connections, not an
exhaustive graph of all the existing teaching goals. The catalog retains every
owned teaching goal; no goal is silently promoted into a causal relationship
from ownership, chapter co-occurrence, or a similarity score.

The four scopes are the model, fleet, trajectory, and physical action. They are
independent books rather than a required reading sequence. Each concept retains
its volume and owning chapter. Cross-volume equivalence requires separate
editorial authoring and is not inferred from matching names.

Two granularities share the same pipeline and viewer. Authored learner volume
views are primary; the earlier argument inventories remain generated for reference
and are excluded from the student map selector when a learner volume view exists:

- `explorer_graph` connects existing owned teaching arguments across chapters.
  Each edge cites exact existing chapter claims and is initially a draft.
- `learner_graph` defines finer concepts and question or volume views, with exact
  chapter-section excerpts. The original focused serving maps remain available.

`taxonomy/atlas.yml` stores only volume navigation metadata. It does not own
concepts or edges. Source excerpts establish provenance and freshness, not
semantic entailment. Review must confirm the predicate, direction, and
qualification of each proposed edge before its status becomes `reviewed`.

### Authoring cross-chapter propositions

Add this optional extension under the owning chapter's `concept_map`. A source
must be an existing concept owned by that chapter. The target must be owned by
the named chapter in the same volume. No concept text is duplicated as a second
definition. Evidence quotes are checked against the referenced `claims` values.

```yaml
explorer_graph:
  schema_version: 1
  relationships:
    - source: Kernel fusion
      predicate: reduces traffic through
      target:
        chapter: 11_hw_acceleration
        concept: Operand-supply hierarchy
      explanation: Fusion avoids materializing intermediate tensors across the memory hierarchy.
      conditions: Applies to compatible operators whose intermediates need not be preserved separately.
      status: draft
      evidence:
        - chapter: 07_frameworks
          concept: Kernel fusion
          quote: Most elementwise and normalization operators are memory-bound
        - chapter: 11_hw_acceleration
          concept: Operand-supply hierarchy
          quote: Delivered throughput is set by where operands live
```

The volume graph joins these chapter-owned propositions by canonical identity.
Changing an endpoint name or its evidence invalidates the build instead of
quietly publishing a stale relationship. New concepts appear in the catalog
immediately; appearing in the volume map requires an authored proposition.

## Commands

From the repository root:

```bash
./taxonomy/taxonomy check --vol1
./taxonomy/taxonomy refresh --vol1
./taxonomy/taxonomy build --vol1
./taxonomy/taxonomy build --check --vol1
```

- `check` validates authored records without generating assets.
- `refresh` inventories definition callouts, indexed definitions, and glossary terms and reports changed or invalid
  relationship evidence in `books/_build/concepts/review.json`. It does not edit
  chapter YAML. Pending evidence changes persist across refreshes until the
  authored relationship is updated. This is a deterministic candidate inventory;
  it does not yet use embeddings or a model to infer new relationships.
- `build` validates, lays out the maps, and writes generated assets. It resolves
  the series graph before writing any assets, so invalid authoring leaves the
  previous output intact. `--volN` scopes embedded chapter viewers; the shared
  series catalog and website map assets are always refreshed together.
- `build --check` reports missing or stale generated artifacts without writing them.

Install Graphviz (`dot`) and run
`python3 -m pip install -r taxonomy/requirements.txt` in a virtual
environment. Exact SVG layout depends on the Graphviz version and fonts.
Omit the volume flag from both build commands to check the full series.

Every volume's HTML pre-render hook calls the same generator. An HTML-only Lua
filter inserts a collapsed explorer immediately after the chapter's learning
objectives when the chapter participates in a volume map. The embedded viewer
opens the same volume graph with the chapter highlighted. The chapter box includes an **Expand interactive map** button that opens a full
browser tab and preserves the selected map and concept. The viewer provides
zoom-in, zoom-out, and fit controls. The prose, PDF, and EPUB remain unchanged. Chapters that own no concepts render normally.

## Authoring the first map in a chapter

Keep the existing contract intact. Add this extension under `concept_map`:

```yaml
learner_graph:
  schema_version: 1
  concepts:
    - id: vol1.serving.queueing-delay
      label: Queueing delay
      teaches: Queueing sets headroom
      summary: Requests wait when arrivals compete for busy resources.
      section: sec-model-serving-utilizationlatency-relationship-a2f0
    - id: vol1.serving.utilization
      label: Utilization
      teaches: Queueing sets headroom
      summary: Utilization compares offered work with service capacity.
      section: sec-model-serving-utilizationlatency-relationship-a2f0
  relationships:
    - id: vol1.serving.wait-utilization
      source: vol1.serving.queueing-delay
      predicate: rises nonlinearly with
      target: vol1.serving.utilization
      explanation: Waiting grows rapidly as the system approaches saturation.
      conditions: Stable M/M/1 model; production workloads require measurement.
      status: draft
      evidence:
        section: sec-model-serving-utilizationlatency-relationship-a2f0
        quote: latency grows nonlinearly
  maps:
    - id: vol1.serving.queueing
      focus_question: Why does saturation increase request waiting?
      description: Connect arrival pressure, service capacity, and delay.
      concepts:
        - vol1.serving.queueing-delay
        - vol1.serving.utilization
      relationships:
        - vol1.serving.wait-utilization
```

Each learner concept has one authoritative definition. `teaches` must name an
existing owned primary or secondary concept in that same chapter; multiple
learner concepts may unpack one teaching claim. Reuse concept IDs rather than
copying definitions into another chapter. IDs are stable identifiers, not labels
that should change with wording.

A relationship has one authoritative home: the chapter containing its supporting
section. Its endpoints may refer to concepts owned by other chapters. Its quote
must occur in the supporting section, with whitespace normalized. Section-level
links connect the map directly to the teaching. The generator validates that the
evidence exists; an editor must still judge that it supports the relationship
and that the conditions are sufficient. `draft` and `reviewed` are author-supplied
states; the pipeline never promotes a relationship automatically.

Maps reference concept and relationship IDs. They do not redefine them. Every
relationship endpoint must appear in its map. A chapter may supply several
focused maps, each answering a different question. A broader map can reuse the
same records. Mentioning a concept or reusing it does not establish a prerequisite.

## Optional understanding checks

A map can contain `checks`. Each check references a concept in that map:

```yaml
checks:
  - concept: vol1.serving.queueing-delay
    question: What can happen when arrival pressure increases?
    choices:
      - Requests spend longer waiting for service.
      - Memory bandwidth necessarily increases.
    answer: 0
    explanation: At fixed service capacity, increased arrivals raise utilization.
```

`answer` is the zero-based choice index. These are explanatory checks, not a
mastery score or a replacement for the chapter exercises. No learner data is sent
to a service or stored.

## Adding or revising material

1. Update the manuscript and its ownership contract as appropriate.
2. Run `./taxonomy/taxonomy refresh` to find definition candidates and affected evidence.
3. Edit the optional learner records where the new material earns a place in a map.
4. Run `./taxonomy/taxonomy check` and `./taxonomy/taxonomy build`.
5. Render the chapter, inspect its map and reading links, and review the generated
   series overview. Inspect SVGs after layout changes.

The detailed response-time and LLM-capacity views remain available in Model Serving,
with shared concepts owned by Hardware Acceleration and Model Compression.
The series catalog aggregates teaching goals and declared reuse from all chapter contracts;
it does not imply that detailed semantic maps have been authored for every chapter.

## Generated locations

- `taxonomy/catalog.json`: series ownership/reuse catalog, volume metadata, and map manifest.
- `taxonomy/atlas.html`: offline series preview with embedded catalog and detailed maps.
- `taxonomy/volumes/volN.json`: volume teaching overview.
- `taxonomy/maps/<map-id>/`: map JSON, DOT, and SVG.
- `books/volN/<chapter>/concepts-generated/`: portable local chapter viewer.
- `books/_build/concepts/chapters.json`: manifest used by the HTML injection filter.

The website and chapter viewer share the same JavaScript/CSS and generated map
payloads. Chapter viewers embed their data and SVGs, so their local `index.html`
can also be opened directly from disk without starting a server. Graphviz places labels and edges; Cytoscape supplies graph-neighborhood
queries for highlighting. Map selections and selected concepts have shareable URLs.
The source excerpt checks, graph integrity tests, and build freshness check cover
mechanical consistency, not pedagogical completeness or technical entailment.

## Review findings and the field-map design

The October 20 review used independent AI roles for ML systems architecture,
student learning, and curriculum alignment, followed by cross-review of source
corrections. It was not consultation with human experts or a student study.
Reviewers rejected treating chapter coverage or graph connectivity as evidence
of conceptual completeness. All authored relationships remain drafts.

The review removed unsupported registry/scheduler, data-selection/training-law,
batching/memory-hierarchy, phase-margin/stopping-delay, and other bridges. It
corrected fusion to reducing total dispatch overhead rather than cost per dispatch,
distinguished valid collectives from correct inputs, and distinguished context
partitioning from increased KV payload. No original teaching claims or ownership
assignments changed. Remaining argument-title nodes and generic qualifications
still need a systematic editorial pass; these corrections do not certify every edge.

### Target model: concepts, teaching occurrences, and views

A mature field graph needs short concepts with definitions, aliases, and stable
IDs; explicit propositions with conditions and direct manuscript evidence; and
teaching occurrences that locate those concepts in each independent book.
The chapter ownership contract remains authoritative for what is taught. A learner
concept unpacks a claim rather than replacing its ownership entry. Maps select
from this authored graph and answer questions; they do not define a second graph.

Current `learner_graph` already represents finer concepts and section evidence.
Current `explorer_graph` represents broad teaching arguments. It is a transitional
overview, not the completed atomic field ontology. Similar words across volumes
must not create automatic identity or prerequisite links. Cross-volume comparisons
need explicit authoring and assumptions; the book's own reading path stays local.

Candidate exploration families, to be checked against definitions, equations,
worked examples, quizzes, and exercises rather than chapter quotas:

| Family | Examples of finer concepts | Changes of context across the series |
| --- | --- | --- |
| Work and resource limits | Operations, bytes, bandwidth, capacity, utilization | Single-system execution; fleet capacity; context residency; physical renewal |
| Representations and behavior | Labels, precision, inductive bias, distribution shift | Dataset specification; distributed updates; trajectory data; action labels |
| Time and scheduling | Arrival rate, service time, queueing delay, deadline, jitter | Serving; stragglers; tool waits; observation age and response bounds |
| State and reuse | Working set, residency, version, cache validity, reconstruction | Activations; checkpoints; KV blocks and durable records; dated observations |
| Failure and recovery | Detection, rollback, compensation, irreversibility | Model release; fleet recovery; uncertain tool effects; stopping and fallback |
| Authority and boundaries | Permission, mediation, lease, isolation, admission | Release gates; allocation; tool grants; actuation permission |
| Evidence and acceptance | Baseline, estimand, uncertainty, invariant, acceptance criterion | Benchmark validity; assurance; task grading; closed-loop safety evidence |

These families are navigation candidates, not mandatory nodes, a validated taxonomy,
or claims that the current diagrams cover each family adequately.

Volume maps remain the main entry points. Chapter selection highlights concepts
**taught here**, not every concept required to study that chapter. Focused question
maps expose finer explanations. The generated `detail_maps` links join overview
and learner concepts by exact owning chapter and teaching-goal identity; no
similarity matching is used. Selecting a question changes to its explanatory map;
**Back to the volume map** restores the original selected concept. Concepts with
no authored detail view have no such link. All chapter viewers carry the authored
maps so these routes also work offline.

### Repeatable expansion and acceptance

1. Inventory candidate concepts from definition callouts, glossary/index terms,
   equations, figures, worked examples, and exercises. Retain exact source spans.
2. Normalize names and aliases; separate mechanisms, quantities, policies, and
   guarantees. Admit a concept when it supports an explanation or engineering task.
3. Author propositions from the actual explanation. Endpoint quotations establish
   provenance, but not entailment. Label synthesis/inference explicitly and supply
   its warrant. Never invent a bridge merely to connect components.
4. Check coverage by engineering task and family. Record unmapped concepts and
   missing explanations separately from chapter representation.
5. Independently review correctness, visible qualifications, and learner usefulness;
   revise and cross-review. AI critique remains distinct from human approval.
6. Regenerate and verify source freshness, IDs, links, layout, and navigation.
7. Before claiming learning benefit, ask students to explain a trade-off, predict
   an intervention, and locate background, comparing against ordinary navigation.

`refresh` currently implements the definition inventory and evidence-change
tracking, not this entire extraction/review workflow. Glossary/exercise extraction,
shared cross-volume concept identity, complete family coverage, and version-bound
human review provenance remain future work. Embeddings may propose candidates;
they must never publish semantic or prerequisite edges automatically.

### Companion activities

Optional `explorer_graph.resources` maps existing owned teaching goals to lists:

```yaml
resources:
  Roofline and ridge point:
    - title: Hello, Roofline
      path: mlsysim/docs/tutorials/00_hello_roofline.qmd
      kind: simulation
      status: early-release
```

Paths must identify existing repository files and stay inside the repository.
Kinds are `implementation`, `simulation`, `lab`, `slides`, or `hardware`. Status is
`ready`, `early-release`, or `skeleton`; readiness is an editorial assertion, not
inferred from file existence. The current small selection links to repository
source on `dev`, not an assumed published/runnable lesson. Skeletons explicitly
say **Planned activity — source outline only**. Links are generated for overview
nodes and all learner nodes unpacking that goal. Resources are supporting actions,
not conceptual arrows. The sample connects quantization to TinyTorch, roofline and
KV cache to MLSysIM, and enforcement to a clearly labeled planned physical lab.
Future slide integration should reuse the existing validated lecture manifest in
`slides/tools/lectures.py`, rather than creating another chapter-to-deck mapping.

Concept-map design references: Novak and Cañas's
[theory and construction guidance](https://cmap.ihmc.us/docs/theory-of-concept-maps.php)
and [propositions](https://cmap.ihmc.us/docs/Proposition.php). They support the focus
question and meaningful labeled-proposition criteria; they do not validate this
project's particular graph or establish its educational effectiveness.

## Atomic volume views and the next coverage pass

The student entry points are now the four `volN.field` maps authored under
`learner_graph.maps` in each opening chapter. They reuse concepts from the other
chapter YAMLs, including the original detailed serving maps. Only one authored
`scope: volume` map is permitted per book, and its concepts must stay inside that
book. Chapter viewers start on this map with the current chapter located.
The legacy `.overview` argument diagrams remain build artifacts; they are no
longer the primary student views when a field map exists.

```yaml
maps:
  - id: vol1.field
    scope: volume
    volume: vol1
    focus_question: How do data, learning, and machine limits shape a deployable ML system?
    description: Connect behavior, resource limits, measurement, and operational feedback.
    concepts: [vol1.data.dataset, vol1.model.behavior]
    relationships: [vol1.field.relation-0]
```

This is map membership, not duplicate concept authoring. Concept `aliases` are
optional lists of search names. Alias matches never merge identities. Primary
volume views can reuse concepts and propositions from focused question views.
The sidebar's detail links resolve exact chapter/teaching-goal identity; returning
restores the selected volume concept. Direct focused-view URLs also have a route
to the same volume's main map.

Chapter highlighting uses the original ownership/reuse contract. Teal marks
concepts taught here. Blue dashed outlines mark mapped concepts that this chapter
explicitly touches or previews; they are not inferred prerequisites. Zoom-to-chapter
includes both sets without changing the underlying geometry. A chapter can have
no represented concepts: it remains selectable, and the zero count is visible.

Every map JSON now includes `coverage`, derived from its selected concept IDs and
exact owned teaching goals. The volume viewer exposes represented goals, chapter
locations, and primary goals outside the current view. Multiple learner concepts
may unpack one goal. These are view-selection counts, not a measure of field
completeness. Source quotation presence and teaching-goal coverage still do not
prove conceptual adequacy or educational effectiveness.

The independent AI cross-reviews narrowed incorrect universal claims, distinguished
training batches from serving batches, separated workload rates from policy
mechanisms, and replaced weak mention-based evidence with explanatory paragraphs.
All propositions remain drafts. No human expert approval or student study is
implied by these review rounds.

The broader coverage check uses external teaching scopes as comparison points:

| Comparison source | Mechanisms checked in the draft | Remaining areas to expand |
| --- | --- | --- |
| [Stanford CS329S](https://stanford-cs329s.github.io/2021/syllabus.html) | Data, evaluation, deployment, monitoring, feedback | Objective/proxy mismatch, calibration and uncertainty |
| [Stanford CS336, Spring 2025](https://cs336.stanford.edu/spring2025/index.html) | Resource accounting, kernels, parallelism, scaling, data, inference | Expert/sequence parallelism, deeper optimization and statistical-efficiency mechanisms |
| [Berkeley LLM Agents, Fall 2024](https://llmagents-learning.org/f24) | Tools, retrieval, infrastructure, evaluation, safety, collaboration | Planner/search methods, retrieval methods, evaluation statistics |
| [MIT Underactuated Robotics](https://underactuated.mit.edu/index.html) | Dynamics, constraints, estimation, learning/control boundaries | Detailed control and estimation mechanisms, embodiment transfer |

This comparison is a selective sufficiency check, not endorsement by those courses,
a formal syllabus-to-concept audit, or evidence that all of their topics belong in
these books. The books' own scope and teaching contracts govern admission.

The next useful expansions are explanatory neighborhoods that support specific
tasks, rather than more arrows to increase density:

- Model scope: objective mismatch, gradient noise, convergence, uncertainty, and calibration.
- Fleet scope: critical-path stragglers, checkpoint interval, routing, autoscaling, and facility overhead.
- Trajectory scope: retrieval/planning methods, KV allocation, evaluator statistics, and detailed adaptation mechanisms.
- Physical-action scope: estimator dynamics, control constraints, contact behavior, and embodiment transfer.

`refresh` now discovers review candidates from indexed definitions and the
volume glossary as well as definition callouts, suppressing existing labels and
aliases. It retains source locations or glossary definitions and never edits
YAML or publishes an inferred relationship. Candidate discovery, curated graph
admission, independent critique, rendering, and learner testing remain distinct
steps in the repeatable workflow.

## Field reference model and book alignment

The [field vocabulary](../taxonomy/taxonomy.yml) defines the engineering
concepts, their home subjects, and the conditions on each relationship.
The [LinkML schema](../taxonomy/schema/mlsys-taxonomy.linkml.yml) defines the
record formats. Chapter order and teaching depth belong to the books.

A chapter can teach a narrower example of a field concept. For example,
a serving chapter can ask how a batching timeout affects a waiting request.
The chapter owns that question and cites the passage where it is answered.
The [book alignment](../taxonomy/mlsysbook-alignment.yml) can direct a reader
from dynamic batching to that passage. That link identifies related reading.
It makes no claim about how thoroughly the chapter teaches the topic.

The [book adapter](../taxonomy/src/book/) checks chapter IDs, evidence quotes,
and section anchors. If a passage changes, inspect the section before renewing
its [coverage decision](CONCEPT_COVERAGE_AUDIT.md). A missing link means
that no link is recorded. Search the manuscript before concluding that a
topic is absent. Keep automated proposals distinct from human decisions.

### Student navigation

In a chapter, open **Explore the concepts in this chapter** to follow the
local question, inspect a relationship, or visit the concept's home chapter.
**See the full taxonomy** opens the [field explorer](https://mlsysbook.ai/taxonomy/).
Students can start with a term or a subject, follow a relationship, and
check when it holds. Concept pages distinguish readings selected for that
concept from background readings for a broader family.

The website links to published chapter sections. A link to a section that
exists only in the manuscript becomes available after the section and the
taxonomy are both published. The portable explorer works without the book
and omits chapter navigation. The legacy field page forwards concept links
to the explorer.

See the [explorer guide](../taxonomy/REFERENCE.md#website) for navigation,
[downloads and citation](../taxonomy/REFERENCE.md#codes-downloads-and-citation)
for JSON, SKOS and other exports, and the [method](../taxonomy/METHOD.md)
for the limits of this editorial draft. Use the [book commands](#commands)
to regenerate and check maps after an edit.
