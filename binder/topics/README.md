# Topics

One folder per subject. Everything Binder knows about tables is in `tables/`, and so on.

```text
topics/
├── check.py       what a check is, and the one loop that runs any check
├── registry.py    the list of topics
├── bib/
├── code/
├── concepts/
├── contracts/
├── datasets/
├── epub/
├── figures/
├── footnotes/
├── index/
├── markup/
├── math/
├── mlsysim/
├── notation/
├── pdf/
├── prose/
├── refs/
├── selfcheck/
├── structure/
└── tables/
    ├── README.md            what the topic covers
    ├── caption_position.py  one check per file
    ├── markdown.py          parsing shared by this topic's checks
    └── format.py            changes the text of a page: tidies spacing, never wording
```

## Rules

1. **File a check by what the author would fix**, not by how the check works.
2. **One rule per file.** Its docstring shows a bad and a good example. Parsing that
   several checks need goes in the topic's `markdown.py`.
3. **Topics never write files.** A check receives a page's text and yields findings.
4. **`format.py` returns new text.** `binder format` decides whether to save it.
5. **Topics do not import each other or `cli/commands/`.** Shared code goes in `cli/core/`.

`binder/tests/topics/test_topic_layout.py` enforces rules 3 and 5.

## Add a check

1. Copy a short check such as `footnotes/slug_taxonomy.py` and write `find(page)`.
   If the rule compares pages, write `find_across(pages)`, as in
   `footnotes/cross_chapter.py`. If judging a page needs the rest of its volume,
   write `find_in_volume(pages, volume)`, as in `index/xref_resolves.py`. If the rule is
   not about pages, write `find_in_repo(root)`, as in `mlsysim/anchors.py`.
2. Add its `CHECK` to `CHECKS` in the topic's `__init__.py`. This puts it in
   `binder check <group>` and in the commit hook. If the check is slow, or the book does
   not pass it yet, set `default=False`: it then runs only with `--scope` or
   `--all-scopes`.
3. Add a row to the topic's `README.md`.
4. Describe it in `binder/cli/data/check_catalog.yaml`, which supplies the help text.
5. Add one failing and one passing example under `binder/tests/topics/<topic>/`.

A check reads the options it needs in `with_options`, as in `bib/verify.py`; the options
themselves are in `binder/cli/commands/_check_args.py`. A check that reads a configuration
file names it in `rule_file`, and the commit hook then rechecks the book when it changes.

```bash
./binder/binder check tables --scope caption-position
pytest binder/tests/topics
```

A group is the name that people type, and it stays the same when a check moves. So a
topic can hold checks of several groups, and a group can be spread over topics:
`figures --scope alt-text-style` is in `prose/`, for example. Each topic's `README.md`
gives the full command for each file.

One check is not here: the lookup of references in online databases
(`binder/cli/commands/_references.py`).
