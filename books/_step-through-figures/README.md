# Step-through figures

Source material and review records for the step-by-step figures on the book's
website, for all four volumes. The code that readers run is in
`books/_extensions/mlsysbook-ext/figure-explore/`; nothing here is published.

| Folder | Holds |
|---|---|
| `vol1/` to `vol4/` | One folder per figure: its lesson, calculations, checks, and two reviews |
| `animation-catalog/` | The list of every figure considered, and the review evidence |
| `art-catalog/` | The builder and data for the review page |
| `figure-plan/` | The plan and proofs for static figures added in October 2026 |
| `learner-study/` | The kit for the moderated reader pilot |
| `figure-life/` | The first figure animated in place, kept for its geometry and value checks |
| `quantization-clarity/` | Notes and checks from a revision of the quantization figure |

Until December 2026 this folder was `books/_prototypes/vol1-web-animations/`, and
`vol4/thermal-hysteresis/` was `original-v4-13-thermal-hysteresis/`. Figures keep that
older name as their ID in chapters and players.
The review records name files by that path and are bound by hash, so do not
rewrite them; the tools in `binder/tools/scripts/` map the earlier path.

How to write and check a figure is in the
[authoring guide](../_extensions/mlsysbook-ext/figure-explore/README.md).

## The catalog of figures considered

`animation-catalog/index.html` is a searchable list of the numbered body figures
in the four volumes, with a proposed treatment for each: animation, interaction,
annotation, or static. `catalog.json` holds the same proposals. They are planning
proposals based on captions and context, not figures that were built or approved.

To view it, run this from the repository root and open
`http://127.0.0.1:8768/_step-through-figures/animation-catalog/index.html`:

```sh
python3 -m http.server 8768 --bind 127.0.0.1 --directory books
```

After source changes, run `animation-catalog/extract-inventory.py`, update the
matching proposal files, then run `animation-catalog/build-catalog.py`. The
builder checks that every figure has a complete proposal. `review-notes.txt`
records the scope of the review and its corrections.
