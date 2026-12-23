# Index

An index entry follows its term in a paragraph:

```markdown
Training stalls on the memory wall\index{Memory wall}.
```

`\index{Cache!misses}` adds a subentry, and `\index{GPU|see{Accelerator}}` points
the reader to another term.

| Run with | File | Rule |
|---|---|---|
| `check index --scope placement` | `placement.py` | No entry on a heading, `:::`, or footnote definition line |
| `check index --scope anti-patterns` | `anti_patterns.py` | Keys follow the house style across the book |
| `check index --scope tag-placement` | `tag_placement.py` | No entry inside bold, inline code, or a heading |
| `check index --scope xref-resolves` | `xref_resolves.py` | Every "see" target is in the volume's index |
| `check index --scope forbidden-contexts` | `forbidden_contexts.py` | No entry in Python code, math, or an attribute |
| `check index --scope encap-conflicts` | `encap_conflicts.py` | No term with both page numbers and a "see" entry |
| `check index --scope bold-definitions` | `bold_definitions.py` | Bold marks a definition, once per volume (opt-in) |

`anti-patterns` reads its exceptions from
`books/config/binder/rules/index_allowlist.yaml`. All but `placement` and
`forbidden-contexts` skip front matter, back matter, part pages, and appendices.
