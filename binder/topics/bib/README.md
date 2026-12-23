# Bibliography

The entries in `books/references.bib`, which all four volumes share, and the sources that
captions and war stories name:

```bibtex
@article{patterson2021carbon,
  author  = {Patterson, David and Gonzalez, Joseph},
  title   = {Carbon Emissions and Large Neural Network Training},
  ...
}
```

`books/references.bib` is a link to `bibs/references.bib`. A volume or chapter path checks
the shared bibliography.

## Entries

| Run with | File | Rule |
|---|---|---|
| `check bib --scope hygiene` | `hygiene.py` | Required fields and full author lists |
| `check bib --scope style` | `style.py` | Titles, names, venues, and publishers follow one style |
| `check bib --scope key-year` | `key_year.py` | The year in a key is the year of the entry |
| `check bib --scope duplicate-keys` | `duplicate_keys.py` | No two entries share a key |
| `check bib --scope key-content` | `key_content.py` | The key names an author (opt-in) |
| `check bib --scope verify` | `verify.py` | The entry matches the record of its source (opt-in) |
| `check bib --scope links` | `links.py` | Every DOI and URL opens (opt-in, slow) |

`schema.py` holds the rules behind `hygiene` and `style`. Entries older than a rule are
forgiven in `books/config/binder/baselines/bib_lint*_baseline.json`.

## Citations

| Run with | File | Rule |
|---|---|---|
| `check bib --scope integrity` | `integrity.py` | Every citation has an entry |
| `check bib --scope orphans` | `orphans.py` | Every entry is cited (opt-in) |

## Sources

| Run with | File | Rule |
|---|---|---|
| `check sources --scope citations` | `source_notes.py` | A caption's source reads `Source: [@key].` |
| `check sources --scope case-studies` | `case_studies.py` | Every war story cites a source |
| `check sources --scope case-study-provenance` | `case_study_provenance.py` | Every war story has a Provenance line (opt-in) |

`links` and `verify` use the network (`web.py`); `verify --offline` does not. They send the
tool's name and never a person's.

These commands change the bibliography, so they are not checks: `binder bib add`,
`binder bib mechanical`, `binder bib update`, and `binder/tools/scripts/maintenance/bib_lint.py`, which
rebuilds the baselines. `binder check references` asks outside databases about each entry
and writes a report; it is in `binder/cli/commands/_references.py`.
