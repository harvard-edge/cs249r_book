# Notation

The symbols in math. Every quantity in the book has a macro, registered with its LaTeX,
meaning, and unit in [`mlsysim/mlsysim/notation/data/`](../../../mlsysim/mlsysim/notation/data/README.md).
Chapters write the macro, so one letter cannot take on two meanings unnoticed:

```latex
$\DataVolume/\LinkBandwidth$   % not $D/\beta$
```

Each volume's `frontmatter/notation.qmd` lists the symbols its chapters share. A chapter
lists the symbols that only it uses in its front matter: `notation-local: [\QueueLength]`.

| Run with | File | Rule |
|---|---|---|
| `check notation --scope strict` | `strict.py` | Every symbol is a registered macro that the chapter may use |
| `check notation --scope collisions` | `collisions.py` | No section uses two symbols that look alike |
| `check notation --scope coverage` | `coverage.py` | A notation page lists the symbols its chapters use, and no others |
| `check notation --scope registry` | `registry.py` | The four notation pages agree with each other |
| `check notation --scope conventions` | `conventions.py` | Registry entries are well formed, used, and compiled |
| `check notation --scope forms` | `forms.py` | `\text` subscripts, `\Pr`, `\mathcal{O}`, and one form of transpose per volume |

`check notation --scope consistency` is an older version of `strict` that looks for a few raw
letters near words such as "bandwidth." It is still in `binder/tools/audit/checks/`.

`binder notation` helps replace raw symbols. `report` lists them with candidates, `assign`
and `apply` write the chosen macros through `convert.py`, and `verify` renders the math before
and after to show that readers see no change.

Shared code: `symbols.py` loads the registry, `markdown.py` finds the math on a page,
`latex.py` splits math into tokens, and `raw_symbols.py` decides what is not a macro.
`katex_builtins.json` lists the commands that LaTeX itself defines.
