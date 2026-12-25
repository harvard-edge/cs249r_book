# Structure

How a volume, a chapter, and an appendix are laid out, and the headings that divide them:

```markdown
---
number-offset: [2]
---

# Training {#sec-training}

## Purpose {.unnumbered .unlisted}

_Why does a faster accelerator so often leave training no faster?_
```

## Headings

| Run with | File | Rule |
|---|---|---|
| `check structure --scope heading-levels` | `heading_levels.py` | Go one level deeper at a time |
| `check structure --scope h2-landings` | `h2_landings.py` | Prose before a section's first subsection |
| `check headers --scope case` | `case.py` | `###` and deeper are in sentence case |
| `check headers --scope blank-before` | `blank_before.py` | A blank line before a heading or box |
| `check headers --scope unnumbered-target` | `unnumbered_target.py` | No `@sec-` reference into an unnumbered page |
| `check headers --scope ids` | `ids.py` | Every heading has a `{#sec-...}` label (opt-in) |

## Chapters and appendices

| Run with | File | Rule |
|---|---|---|
| `check structure --scope purpose-stack` | `purpose_stack.py` | Chapters open with Purpose, the stack diagram, and a question |
| `check structure --scope purpose-unnumbered` | `purpose_unnumbered.py` | Purpose sections have no number |
| `check structure --scope appendix-opening` | `appendix_opening.py` | Appendices open with one paragraph and no heading |
| `check structure --scope number-offset` | `number_offset.py` | The printed chapter number matches the folder |
| `check structure --scope contracts` | `contracts.py` | Contract blocks state the outline and agree with the concept map |

## Volumes

| Run with | File | Rule |
|---|---|---|
| `check structure --scope parts` | `parts.py` | Every `\part` key is in `summaries.yml` |
| `check structure --scope pdf-entry-numbering` | `pdf_entry_numbering.py` | The first page keeps numbering on in the PDF |
| `check content --scope tree` | `tree.py` | Every volume has a notation page (opt-in) |

`markdown.py` finds headings and front matter. Headings in callouts, code, math, and
comments are not part of a page's outline.

The other two `structure` scopes, `concept-maps` and `concept-order`, are in
[`concepts/`](../concepts/README.md).

`binder headings apply` and `binder fix headers add` change headings, so they are not here.
