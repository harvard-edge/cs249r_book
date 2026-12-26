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
Answer:
  The chapter's answer to the question in its subtitle, in one sentence.
Assumes:
  What the reader can already do on arrival.
Argument:
  Why the chapter has these sections in this order: each step, and why it
  must come before the next.
Leaves out:
  - What a reader might expect here that the chapter does not teach
-->
```

A section block follows each `##` heading:

```markdown
## The Training-Time Law {#sec-model-training-iron-law-training-performance-a53f}

<!-- # SECTION CONTRACT
Question:
  The one question a student is asking at this point, which the section answers.
Answer:
  The section's answer, in one sentence.
Job:
  What this section does in the chapter's argument, in one sentence.
Teaches:
  - Training-time law
Reader can:
  The one thing a reader can do after this section and could not do before.
-->
```

The `#` after `<!--` makes the Quarto visual editor highlight the block. The body of a
block is YAML, so any YAML reader can load a chapter's outline. A field is a name at the
start of a line. Its value is the indented lines below it. A sentence that holds a colon
followed by a space, or a `#` after a space, must be written in YAML's folded form, with
`>-` after the field name, because YAML would otherwise read those characters as syntax:

```markdown
Job: >-
  Decide two things: which limit binds, and what it costs to move it.
```

The folded form is always safe, and it is what binder writes. `Teaches: none` is the
form for a section that teaches no owned concept, which is common for an opening section.

## What each field is for

| Block | Field | Holds |
|---|---|---|
| Chapter | `Answer` | The claim the chapter makes in reply to its subtitle |
| Chapter | `Assumes` | The starting point: what the reader already holds |
| Chapter | `Argument` | The reason for the sections and their order |
| Chapter | `Leaves out` | The boundary: what belongs elsewhere or nowhere |
| Section | `Question` | What the student is asking when the section begins |
| Section | `Answer` | The section's answer, one sentence the chapter's `Answer` is built from |
| Section | `Job` | Why the section exists in the argument |
| Section | `Teaches` | The owned concepts whose home is this section |
| Section | `Reader can` | The test: an ability that shows the section worked |

Purpose, Fallacies and Pitfalls, Summary, and Historical Perspective and Further Reading
take no block. Every chapter has them, and the chapter template sets their job. Blocks stop
at `##`: subsections split and merge as the prose is revised, and the outline should not
change when they do.

## The outline reads as questions and answers

The subtitle is the chapter's question and `Answer` is its answer. Each section has the same
pair. Read down a chapter, the section questions should follow from one another, each one
the question a student would ask after the answer before it, and the section answers taken
in order should add up to the chapter's answer. A volume reads the same way one level up:
its chapter questions, in order, lead to what the volume promises. `Question` and `Answer`
are being written volume by volume, so the check accepts a section block without them and
checks them wherever they are present.

## The outline template

The shape of both blocks is defined once, for all four volumes, in
`books/config/outline-template.yml`: which fields a block has, their order,
the form of each value (a question, one sentence, prose, or a list), and its longest
length. The check, the block writer, and `info outline` all read that file. To change the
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
./binder/binder info outline --path books/vol1/08_training   # one chapter's outline
./binder/binder info outline --vol1 --output vol1_outline.md # a whole volume
./binder/binder check structure --scope contracts            # runs in the commit hook
./binder/binder check structure --scope contracts --strict   # also fail chapters with no blocks
```

The check reports a body section without a block, a block in the wrong place or with
fields missing or out of order, a value that does not have the form the template gives it
(a block that is not valid YAML or that a YAML reader would read differently, a
`Question` that is not one question, an `Answer` that is not one sentence, a value over
its length), a subtitle that is not a question, two sections of a chapter that ask the
same question, a `Teaches` entry the concept map does not own, a concept
with two homes, and a first-order concept that no section teaches. It also rejects a cross-reference,
citation, math, or code inside a block. It does not look for numbers or product names, and
it cannot tell whether the prose keeps the contract or whether the questions add up. An
editor decides those, the second by reading the section against `Reader can` and the third
by reading the questions and answers in order with `info outline`.

The blocks are removed from web and EPUB output by `books/shared/filters/strip_contracts.lua`.
PDF output never contains HTML comments.
