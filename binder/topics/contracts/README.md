# Contracts

Each chapter states what it commits to in comment blocks: the question it answers, its answer,
and the same for every section. Everything Binder knows about those blocks is in this folder.
[`docs/CONTRACT_BLOCKS.md`](../../../docs/CONTRACT_BLOCKS.md) explains the fields to an author.

| Run with | File | Rule |
|---|---|---|
| `check structure --scope contracts` | `check.py` | Contract blocks are complete, well placed, and agree with the concept map |

```text
books/config/contract-template.yml ─▶ load_template.py   the fields, their form, and guidance
books/volN/<chapter>/*.qmd ─────────▶ blocks.py          reads and writes the blocks
                                        ├─▶ check.py     the rules
books/config/volume-questions.yml ──────┴─▶ export.py    Markdown and data
```

| To do this | Use |
|---|---|
| Read a volume's contracts | `./binder/binder info contracts --vol1` |
| Show contracts in another tool | `./binder/binder info contracts --all --json` |
| Change the fields of a block, or the guidance for writing one | `books/config/contract-template.yml`, and no code |
| Write blocks from a script | `write_block` in `blocks.py`; no command uses it, and the tests build their chapters with it |
| Add a rule | `check.py` |

No other Python code parses the blocks, checks them, or numbers the sections. The question pages of
the Instructor Hub (`instructors/tools/contracts.py`) read the JSON. The command checks every
chapter first and prints no JSON if one fails:

```text
{"volumes": {"vol1": {
    "fields":   {"Question": "...", "Answer": ["...", "..."]},
    "chapters": [{
        "chapter": "08_training", "title": "Model Training", "fields": {...},
        "sections": [{"number": 1, "title": "...", "id": "sec-...", "fields": {...}}]}]}}}
```

`fields` holds the template's fields under their own names. A list field is a list, `Supplies`
is a list of numbers, and any other field is one string. A field added to the template appears
here, in the Markdown, and in the check without a change in the code. `number` is the section's number
within its chapter, as the book prints it.

The two Lua filters that act on the blocks when the book is built are in `books/shared/filters/`:
`strip_contracts.lua` removes them, and `section_question.lua` prints each section's question.
