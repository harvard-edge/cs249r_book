# Prose

Wording, punctuation, and spelling:

```markdown
A directed acyclic graph (DAG) orders the work. The DAG hides a trade-off:
wide graphs run in parallel, but they need more memory.
```

| Run with | File | Rule |
|---|---|---|
| `check prose --scope sentence-start` | `sentence_start.py` | A sentence starts with a capital |
| `check prose --scope manual-et-al` | `manual_et_al.py` | Cite with `@key`, not a typed "et al." |
| `check prose --scope underscore-italics` | `underscore_italics.py` | Italics use asterisks |
| `check prose --scope standalone-prose` | `standalone_prose.py` | No references to other volumes |
| `check prose --scope contractions` | `contractions.py` | "cannot," not "can't" |
| `check prose --scope spelling-dict` | `spelling_dict.py` | The book's choice between two spellings |
| `check prose --scope duplicate-words` | `duplicate_words.py` | No "the the" |
| `check prose --scope coined-nouns` | `coined_nouns.py` | No "ledger" |
| `check prose --scope unblended-prose` | `unblended_prose.py` | A paragraph stays on one line |
| `check prose --scope above-below` | `above_below.py` | A reference, not "see above" |
| `check prose --scope self-referential-xref` | `self_referential_xref.py` | A section does not refer to itself |
| `check prose --scope ascii` | `ascii.py` | Lists non-ASCII characters (opt-in) |
| `check prose --scope acknowledgements` | `acknowledgements.py` | "Acknowledgments," the American spelling |
| `check prose --scope compound-prefix` | `compound_prefix.py` | "pretraining," not "pre-training" |
| `check prose --scope concept-caps` | `concept_caps.py` | "memory wall," not "Memory Wall" |
| `check figures --scope alt-text-style` | `alt_text_style.py` | The same rule in alt text |
| `check prose --scope abbreviation-first-use` | `abbreviation_first_use.py` | Each chapter explains an abbreviation once, at first use |
| `check prose --scope latin-abbrevs` | `latin_abbrevs.py` | "e.g." only in parentheses |
| `check punctuation --scope emdash` | `emdash.py` | No spaces around an em dash (opt-in) |
| `check punctuation --scope slash` | `slash.py` | No spaces around a slash (opt-in) |
| `check punctuation --scope vs-period` | `vs_period.py` | "vs." with a period |
| `check punctuation --scope eg-ie-comma` | `eg_ie_comma.py` | A comma after "e.g." and "i.e." |
| `check punctuation --scope hyphen-range` | `hyphen_range.py` | An en dash between numbers |
| `check punctuation --scope quotes` | `quotes.py` | Periods and commas inside quotation marks |
| `check spelling --scope prose` | `spelling_prose.py` | Spelling in prose (opt-in) |
| `check spelling --scope tikz` | `spelling_tikz.py` | Spelling in TikZ diagrams (opt-in) |

`binder format mitpress-terms` makes the changes that `spelling-dict` reports,
through `format.py`. The `spelling` checks need
[aspell](http://aspell.net): `brew install aspell`, or
`apt-get install aspell aspell-en`.

The word lists are in `books/config/binder/rules/`:

| File | Read by |
|---|---|
| `abbreviations.yaml` | `abbreviation-first-use` |
| `concept_terms.yaml` | `concept-caps`, `alt-text-style` |
| `index_allowlist.yaml` | `sentence-start` |
| `mitpress_terms.yaml` | `spelling-dict` and `format mitpress-terms` |
| `prose_rules.yaml` | `coined-nouns`, `compound-prefix`, `duplicate-words` |
| `spelling_allowlist.yaml` | `spelling` |
| `terms.yaml` | `spelling-dict`, `sentence-start`, `spelling` |
