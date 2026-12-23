# Datasets

The CSV files in `books/volN/<chapter>/data/` hold the numbers behind figures and tables.
Each one says where its numbers came from, above its rows:

```text
# Figures: vol1:fig-ds-time
# Source: CrowdFlower 2016 Data Science Report (@crowdflower2016data)
# Locator: p. 6 chart
...
activity,pct_respondents,group
Cleaning and organizing data,60,Data work
```

[`books/DATA_PROVENANCE.md`](../../../books/DATA_PROVENANCE.md) describes every line.

| Run with | File | Rule |
|---|---|---|
| `check figures --scope data-provenance` | `data_provenance.py` | Every dataset states its source and matches its sealed record |
| `check figures --scope cell-provenance` | `cell_provenance.py` | Code that draws a figure says where its numbers came from |

`data-provenance` is one rule with several parts, each in its own file:

| File | Part |
|---|---|
| `header.py` | The `# Key: value` lines are present and say enough |
| `columns.py` | The rows have no gaps, and `# Columns:` describes them |
| `citations.py` | Each cited work is in the bibliography and was checked |
| `links.py` | The figures and scripts it names exist |
| `chapters.py` | Chapters read data only with `load_series("...")` |
| `manifest.py` | The file matches its record in `books/datapackage.json` |

`files.py` finds and reads datasets.

Checking a chapter also checks the datasets it reads. No check changes the record. After
checking a dataset against its source, seal it with `binder/tools/scripts/seal_datasets.py`.
