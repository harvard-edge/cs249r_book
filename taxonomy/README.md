# ML Systems Taxonomy

The ML Systems Taxonomy is a shared vocabulary for describing how engineers
build, evaluate, deploy, and operate machine learning systems. Use it to tag a
paper, compare designs, or plan a course. Each concept has a stable ID, a
definition, and a home subject. Relationships state when a claim holds.

[Browse the explorer](https://mlsysbook.ai/taxonomy/) ·
[Download and cite the data](https://mlsysbook.ai/taxonomy/#bok-release) ·
[Read the reference](REFERENCE.md)

The vocabulary is an [editorial draft](METHOD.md). The data are available
under [CC BY 4.0](LICENSE.md).

## Indexing a paper or design document

A paper quantizes gradients to reduce traffic between training workers.
Choose [gradient compression](https://mlsysbook.ai/taxonomy/#concept=mlsys.gradient-compression)
so readers can find the paper by the problem it solves. Add
[quantization](https://mlsysbook.ai/taxonomy/#concept=mlsys.quantization)
if the quantizer itself is a contribution.

Select **Copy JSON tag** and save the result with the document ID. The tag
identifies the concept (`mlsys.gradient-compression`), its subject
(`collectives`), the version, and the source revision. For a broad survey,
a [subject tag](REFERENCE.md#tagging-with-the-taxonomy) may suffice.

## Open the downloaded site

Download [the standalone explorer](https://mlsysbook.ai/taxonomy/standalone-site.zip)
and its [SHA-256 checksum](https://mlsysbook.ai/taxonomy/standalone-site.zip.sha256).
[Verify the download](ARCHITECTURE.md#reproducing-a-build), extract the entire
ZIP, and open `index.html` in a browser.
Keep the files together. Search, maps, guides, and data downloads work
offline. **Copy link** produces a public URL to share with other readers.
Use the [online explorer](https://mlsysbook.ai/taxonomy/) for the same
vocabulary with links to published chapters and their concept maps.

## Build the taxonomy on its own

Copy the entire `taxonomy/` source directory. The standalone build needs
Python 3.10 or later and Graphviz (`dot` on the path). It runs independently
of MLSysBook, Binder, and Quarto. Start in the directory containing
[`taxonomy.yml`](taxonomy.yml).

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m mlsys_taxonomy check
python3 -m pytest tests -q
python3 -m mlsys_taxonomy build
python3 -m mlsys_taxonomy build --check
```

The build replaces `_build/`. Open `_build/site/index.html` or share
`_build/standalone-site.zip` with its `.sha256` checksum. The final command
rebuilds in memory and compares every output. See the [build reference](REFERENCE.md#standalone-build-and-browser-tests)
for source archives, Windows setup, and offline browser tests.

## Planning a lesson

Ask students what happens when a [dynamic batching](https://mlsysbook.ai/taxonomy/#concept=mlsys.dynamic-batching)
timeout expires while all workers are busy. The first request stops waiting
for more arrivals, but the batch can still wait for a worker. Have students
explain which delay the timer limits and what else determines tail latency.

## How the four volumes use the taxonomy

Each volume of [*Machine Learning Systems*](https://mlsysbook.ai/)
selects concepts for its own engineering problem. Volume I covers running
a model on one machine, Volume II coordinating a fleet, Volume III managing
an agent's trajectory, and Volume IV controlling physical actions.

The [proposed volume plans](https://github.com/harvard-edge/cs249r_book/blob/dev/books/config/taxonomy-scope.yml)
mark request batching as a focus of Volume I and dynamic batching as a
supporting concept. Each chapter's `*_concepts.yml` records what it teaches
and what it draws on. For example, the [serving chapter's plan](https://github.com/harvard-edge/cs249r_book/blob/dev/books/vol1/13_model_serving/model_serving_concepts.yml)
pairs the timeout question with relationships from the taxonomy and quotes
from the manuscript. Authors choose the questions, examples, and teaching
order. A concept can belong in the taxonomy even if no book teaches it.

### Build and validation

In the full MLSysBook checkout, run `./binder/binder concepts audit` from the
repository root. Open `books/_build/concepts/curriculum.html`, choose a volume,
and select **Focus without goal link**. Compare the [passage links](mlsysbook-alignment.yml)
with the [recorded proposals and decisions](coverage-ledger.yml). Check the
manuscript before accepting any automated proposal. A missing
link may call for indexing an existing explanation, revising the plan, or
teaching the idea. The [curriculum review guide](https://github.com/harvard-edge/cs249r_book/blob/dev/docs/CONCEPT_COVERAGE_AUDIT.md)
explains how to decide. See the [book build commands](REFERENCE.md#connections-to-the-book)
for chapter maps and validation.

## Maintaining the taxonomy

[Suggest a correction](https://github.com/harvard-edge/cs249r_book/issues/new?template=taxonomy_feedback.yml)
with the affected ID, an example, and a source. To change the vocabulary,
follow the [review procedure](REFERENCE.md#maintaining-the-taxonomy).
See [Architecture](ARCHITECTURE.md) for file ownership and the
[changelog](CHANGELOG.md) for release history.
