# Tables

The book uses pipe tables with the caption underneath:

```markdown
| **Device** | **Memory** |
|:-----------|-----------:|
| Phone      |       8 GB |

: **Memory by device**: Typical 2026 values. {#tbl-device-memory}
```

| Run with | File | Rule |
|---|---|---|
| `check tables --scope grid-tables` | `grid_tables.py` | Use pipe tables, not grid tables |
| `check tables --scope content` | `grid_content.py` | No cell content that breaks a grid table |
| `check tables --scope caption-required` | `caption_required.py` | Every table has a caption and a `{#tbl-…}` label |
| `check tables --scope caption-position` | `caption_position.py` | The caption goes below the table |
| `check tables --scope caption-orphan` | `caption_orphan.py` | No caption between two closing `:::` fences |
| `check tables --scope caption-detached` | `caption_detached.py` | No text between a table and its caption |
| `check tables --scope colwidths-sum` | `colwidths_sum.py` | `tbl-colwidths` adds up to 100 |

`format.py` aligns pipe-table columns. It turns text into text; `binder` writes the file through `binder format prettify` and at commit.

A listing's caption is checked in [`code/`](../code/README.md), and percent signs in
tables in [`math/`](../math/README.md) (`check numbers --scope percent-in-tables`).

`content` only reads grid tables, which `grid-tables` already rejects, so it does
not protect pipe tables from a bare `|` inside math.
