# Contract blocks: the outline a chapter is written to

Every chapter of the four volumes states its outline in the source, in comment blocks that
readers never see. The chapter block says what the chapter answers and why it has its
sections in their order. Each body section then opens with a block that says what the
section is for. The prose, figures, and examples under a block may be rewritten freely.
The block stays, and the prose is judged against it. That is why it is called a contract.

## What a block looks like

The chapter block follows the subtitle, which asks the question the chapter answers:

```markdown
# Model Training {#sec-model-training}

::: {.chapter-subtitle}
What does it take to train a model on one machine?
:::

<!-- # CHAPTER CONTRACT
Question: >-
  What does it take to train a model on one machine?
Answer:
  - The first claim of the chapter's answer to the question in its subtitle.
  - The second claim. Two to five in all, one sentence each.
Assumes: >-
  What the reader can already do on arrival.
Argument: >-
  Why the chapter has these sections in this order, each step and why it
  must come before the next.
Leaves out:
  - What a reader might expect here that the chapter does not teach
-->
```

A section block follows each `##` heading:

```markdown
## The Training-Time Law {#sec-model-training-iron-law-training-performance-a53f}

<!-- # SECTION CONTRACT
Question: >-
  The one question a student is asking at this point, which the section answers.
Answer: >-
  The section's answer, in one sentence.
Supplies: [1]
Builds: >-
  The idea the section takes from earlier, and the idea it hands on.
Teaches:
  - Training-time law
Reader can: >-
  The one thing a reader can do after this section and could not do before.
-->
```

The `#` after `<!--` makes the Quarto visual editor highlight the block. The body of a
block is YAML, so any YAML reader can load a chapter's outline. A field is a name at the
start of a line. Its value is the indented lines below it. A sentence that holds a colon
followed by a space, or a `#` after a space, must be written in YAML's folded form, with
`>-` after the field name, because YAML would otherwise read those characters as syntax:

```markdown
Builds: >-
  Takes two things: which limit binds, and what it costs to move it.
```

The folded form is always safe, and it is what binder writes. `Teaches: none` is the
form for a section that teaches no owned concept, which is common for an opening section.

## What each field is for

| Block | Field | Holds |
|---|---|---|
| Chapter | `Question` | The subtitle, repeated word for word so the block reads complete on its own |
| Chapter | `Answer` | The chapter's reply to its subtitle, as two to five numbered claims |
| Chapter | `Assumes` | The starting point: what the reader already holds |
| Chapter | `Argument` | The reason for the sections and their order |
| Chapter | `Leaves out` | The boundary: what belongs elsewhere or nowhere |
| Section | `Question` | What the student is asking when the section begins |
| Section | `Answer` | What the section establishes, in one sentence |
| Section | `Supplies` | Which numbered parts of the chapter's `Answer` the section establishes |
| Section | `Builds` | How it joins the argument: the idea it takes from earlier, and the idea it hands on |
| Section | `Teaches` | The owned concepts whose home is this section |
| Section | `Reader can` | The test: an ability that shows the section worked |

Purpose, Fallacies and Pitfalls, Summary, and Historical Perspective and Further Reading
take no block. Every chapter has them, and the chapter template sets their job. Blocks stop
at `##`: subsections split and merge as the prose is revised, and the outline should not
change when they do.

## The outline reads as questions and answers

The subtitle is the chapter's question, and `Answer` gives its answer as numbered parts.
Each section has its own question and answer, and `Supplies` names the parts of the
chapter's answer that the section establishes. Three things then hold:

- Read down a chapter, the section questions follow from one another. Each is the question
  a student would ask after the answer before it, and `Builds` names the idea handed on.
- Every part of the chapter's answer is supplied by a section. A part with no section is a
  claim the chapter makes and never argues.
- Every section supplies a part. A section that supplies none is either not needed, or
  shows that the chapter's answer is missing a claim.

A volume reads the same way one level up: its chapter questions, in order, lead to what
the volume promises. Each volume's question and answer are in
`books/config/volume-questions.yml`.

The outline is being written volume by volume. The template lists the volumes that carry
it under `outlined`. In those, a section block has `Question`, `Answer`, `Supplies`,
`Builds`, `Teaches`, and `Reader can`. In the others, a section block still has the
earlier `Job`, `Teaches`, and `Reader can`, the chapter's `Answer` may be one prose
statement, and the new fields are checked wherever they already appear.

## The outline template

The shape of both blocks is defined once, for all four volumes, in
`books/config/outline-template.yml`: which fields a block has, their order,
the form of each value (a question, one sentence, prose, or a list), and its longest
length. The check, the block writer, and `info contracts` all read that file. To change the
shape of the outline, change the template; nothing else names the fields.

## Rules for writing one

1. **Say what and why, never how.** Each line must stay true if another author rewrote
   the prose beneath it. So a block holds no examples, numbers, formulas, product names,
   figures, citations, section titles, or cross-references.
2. **One home per fact.** The chapter's concept map (`*_concepts.yml`) records which
   concepts the chapter owns and one claim for each. A block names those concepts and never
   restates a claim. The subtitle holds the question. The headings hold the titles.
3. **One home per concept.** `Teaches` lists a concept under the one section that develops
   it. A section that uses or mentions the concept does not list it.
4. **Change a block only when the outline changes**: a section gains a different job, a
   concept moves, or the argument is reordered. Rewording the prose is never a reason. When
   the outline does change, change the block first and then write the prose to it.

## How the blocks relate to the concept map

The concept map is the set of things a chapter owns, checked across its volume so that each
concept has one owner. The contract blocks are the ordered argument that teaches them. The
map answers "what must this chapter own?" The blocks answer "how is the chapter built to
teach it?" Neither is generated from the other. The check below keeps them in agreement.

## Reading and checking

```bash
./binder/binder info contracts --path books/vol1/08_training  # one chapter's contracts
./binder/binder info contracts --vol1 --output vol1.md        # a whole volume
./binder/binder info contracts --all --json                   # the same as data, for other tools
./binder/binder check structure --scope contracts             # runs in the commit hook
./binder/binder check structure --scope contracts --strict    # also fail chapters with no blocks
```

A tool that shows the contracts somewhere else, such as the question pages of the Instructor
Hub (`instructors/tools/contracts.py`), reads `info contracts --json` and does not parse the
blocks. The command runs the check first and prints no JSON if a chapter fails it.
[`binder/topics/contracts/README.md`](../binder/topics/contracts/README.md) describes the code
and the form of the JSON.

The check reports a body section without a block, a block in the wrong place or with
fields missing or out of order, a value that does not have the form the template gives it
(a block that is not valid YAML or that a YAML reader would read differently, a
`Question` that is not one question, an `Answer` that is not one sentence, a value over
its length), a subtitle that is not a question, two sections of a chapter that ask the
same question, a part of the chapter's `Answer` that no section supplies, a section that
supplies no part or names a part that does not exist, a `Teaches` entry the concept map
does not own, a concept
with two homes, and a first-order concept that no section teaches. It also rejects a cross-reference,
citation, math, or code inside a block. It does not look for numbers or product names, and
it cannot tell whether the prose keeps the contract, whether a section really establishes
the part it names, or whether the questions follow from one another. An editor decides
those: the first by reading the section against `Reader can`, the others by reading the
questions and answers in order with `info contracts`.

The `Question` of each section is printed in italics under the section's heading, on the web, in
EPUB, and in PDF, by `books/shared/filters/section_question.lua`. Change the question in the block
and the page follows. Everything else in a block stays unpublished.

The blocks are removed from web and EPUB output by `books/shared/filters/strip_contracts.lua`.
PDF output never contains HTML comments.
