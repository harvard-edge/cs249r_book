# References

Citations of sources, cross-references to sections, figures, and callouts, and the
labels those references point to:

```markdown
Attention replaced recurrence [@vaswani2017attention].

@Fig-memory-wall shows the gap, which napkin math \ref{nbk-kv-cache} puts in numbers.
```

`@fig-x` prints its own noun ("figure 3.1"). `\ref{nbk-x}` prints only a number, so
prose supplies the noun.

## Citations

| Run with | File | Rule |
|---|---|---|
| `check refs --scope citations` | `citations.py` | Every key is in `books/references.bib` |
| `check refs --scope cross-refs` | `cross_refs.py` | No citation in a LaTeX or raw HTML block |
| `check refs --scope scaffold-citations` | `scaffold_citations.py` | None in Purpose, objectives, or takeaways |
| `check refs --scope duplicate-year` | `duplicate_year.py` | No year after a citation |
| `check refs --scope duplicate-key` | `duplicate_key.py` | No source named twice in one citation |
| `check refs --scope manual-bracket` | `manual_bracket.py` | No hand-typed author names or years |

## Cross-references

| Run with | File | Rule |
|---|---|---|
| `check refs --scope xref-case` | `xref_case.py` | `@Fig-` opens a sentence; `@fig-` sits inside one |
| `check refs --scope redundant-xref-prefix` | `redundant_xref_prefix.py` | No "Figure" before `@fig-` |
| `check refs --scope capitalized` | `capitalized.py` | "chapter 12" is lowercase in a sentence |
| `check refs --scope unlinked-prose-refs` | `unlinked_prose_refs.py` | No typed "Section 3.1" or "Appendix B" |
| `check refs --scope cross-volume-epub-refs` | `cross_volume_epub_refs.py` | No reference into another volume |
| `check refs --scope margin-pointers` | `margin_pointers.py` | Margin pointers have the right arrow, wording, and target |
| `check refs --scope self-ref` | `self_ref.py` | No section cites itself or its parent (opt-in) |

## Numbered callouts

| Run with | File | Rule |
|---|---|---|
| `check refs --scope callout-ref-form` | `callout_ref_form.py` | Cited with `\ref{...}`, not `@...` |
| `check refs --scope callout-ref-noun` | `callout_ref_noun.py` | A noun comes before the number |
| `check refs --scope callout-ref-case` | `callout_ref_case.py` | The noun is lowercase unless it opens a sentence |
| `check markup --scope cross-chapter-callout-ref` | `cross_chapter_callout_ref.py` | `\ref{}` only to a callout in the same chapter |
| `check refs --scope principles` | `principles.py` | Principles have `pri-` labels |

## Labels

| Run with | File | Rule |
|---|---|---|
| `check labels --scope duplicates` | `duplicates.py` | Each label is defined once |
| `check labels --scope orphans` | `orphans.py` | Every label is cited, and every reference has a label |
| `check labels --scope fig-div-comment` | `fig_div_comment.py` | No comment between a figure's first line and its image |
| `check labels --scope fig-labels` | `fig_labels.py` | Figure labels have hyphens, not underscores (opt-in) |

`orphans` and `cross-volume-epub-refs` compare pages, so run them on whole volumes.

`callouts.py`, `labels.py`, and `markdown.py` hold what several checks share. Callout
prefixes come from `books/config/shared/base/custom-numbered-blocks.yml`.

The other `refs` scopes, `python-syntax`, `inline-python`, and `inline`, are in
[`code/`](../code/README.md).
