# Footnotes

The book uses reference-style footnotes. The definition sits after the paragraph,
with a blank line before it:

```markdown
Training stalled on the memory wall.[^fn-memory-wall-origin]

[^fn-memory-wall-origin]: **Memory Wall**: The gap between processor and memory speed.
```

| Run with | File | Rule |
|---|---|---|
| `check footnotes --scope definition-shape` | `definition_shape.py` | A definition opens with a bold term and a colon (opt-in) |
| `check footnotes --scope placement` | `placement.py` | Markers follow punctuation and stay out of boxes, tables, and captions |
| `check footnotes --scope integrity` | `integrity.py` | Every marker has one definition, and every definition is used |
| `check footnotes --scope cross-chapter` | `cross_chapter.py` | No two pages define the same ID (opt-in) |
| `check footnotes --scope capitalization` | `capitalization.py` | A definition starts with a capital letter |
| `check footnotes --scope slug-taxonomy` | `slug_taxonomy.py` | IDs have three words: `fn-memory-wall-origin` |
| `check footnotes --scope silence-rule` | `silence_rule.py` | No textbook definitions of basic units |
| `check footnotes --scope physical-units` | `physical_units.py` | `pJ/bit`, not `PJ/bit` |
| `check footnotes --scope length` | `length.py` | Aim for two to four sentences; lists notes over 100 words (opt-in) |
| `check footnotes --scope lead-in-capitalization` | `lead_in_capitalization.py` | A capital letter after a bold lead-in |

`capitalization` and `slug-taxonomy` exempt the IDs listed in
`books/config/binder/rules/footnote_caps_allowlist.txt`.

`physical-units` and `lead-in-capitalization` read the whole page, not only
footnotes. They are here because their commands start with `check footnotes`.
