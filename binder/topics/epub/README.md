# EPUB

An EPUB must be strict XML. One wrong character can keep a Kindle from opening the book.

| Run with | File | Rule |
|---|---|---|
| `check epub --scope hygiene` | `source.py` | Figures, web addresses, and raw HTML in chapters are valid in an EPUB. Runs at each commit |
| `check epub --scope smoke` | `reader_support.py` | A built EPUB uses nothing that older readers do not support (runs only on request) |
| `check epub --scope epubcheck` | `epubcheck.py` | A built EPUB follows the EPUB standard (runs only on request; needs Java) |

`check epub --scope hygiene --fix` repairs what `hygiene` finds, with `format.py`.

`smoke` and `epubcheck` read the newest EPUB of each volume in `books/_build/`, those chosen with
`--vol1` to `--vol4`, or one named with `--path`. Any finding fails; there is no allowance for old
errors.

## When they run

1. **Commit:** `hygiene`, when a figure, a bibliography, or a chapter changes.
2. **`./binder/binder build epub --vol1`:** `hygiene` before the build, and the other two after it.
   `--skip-hygiene` and `--skip-validate` leave them out.
3. **CI:** `epubcheck`, on the EPUBs built in `.github/workflows/book-validate-dev.yml`.

After Quarto, the build also runs `books/shared/scripts/epub_postprocess.py`, which corrects the
XML that Quarto writes. `./binder/binder doctor` says whether Java and epubcheck are installed.
