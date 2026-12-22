# Topics

One folder per subject. Everything Binder knows about tables is in `tables/`, and so on.

```text
topics/
├── check.py       what a check is, and the one loop that runs any check
├── registry.py    the list of topics
└── tables/
    ├── README.md            what the topic covers
    ├── caption_position.py  one check per file
    ├── markdown.py          parsing shared by this topic's checks
    └── format.py            changes the text of a page: tidies spacing, never wording
```

## Rules

1. **File a check by what the author would fix**, not by how the check works.
2. **One check per file.** Its docstring shows a bad and a good example.
3. **Topics never write files.** A check receives a page's text and yields findings.
4. **`format.py` returns new text.** `binder format` decides whether to save it.
5. **Topics do not import each other or `cli/commands/`.** Shared code goes in `cli/core/`.

`binder/tests/topics/test_topic_layout.py` enforces rules 3 and 5.

## Add a check

1. Copy a short check such as `tables/caption_position.py` and write `find(page)`.
2. Add its `CHECK` to `CHECKS` in the topic's `__init__.py`. This puts it in
   `binder check <group>` and in the commit hook.
3. Describe it in `binder/cli/data/check_catalog.yaml`, which supplies the help text.
4. Add one failing and one passing example under `binder/tests/topics/<topic>/`.

```bash
./binder/binder check tables --scope caption-position
pytest binder/tests/topics
```

Only `tables/` has moved here so far. The other checks are still in `binder/cli/checks/`.
