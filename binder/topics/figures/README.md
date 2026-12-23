# Figures

A figure in the text is a numbered div that prose can cite:

```markdown
::: {#fig-scaling fig-cap="**Scaling**: Speedup flattens after 64 devices." fig-alt="Line chart of ..."}
![](images/svg/scaling.svg)
:::
```

A small figure in the margin has no number, only an italic line below it:

```markdown
::: {.column-margin}
![](images/svg/queue.svg)

*Waiting time climbs as the server fills.*
:::
```

| Run with | File | Rule |
|---|---|---|
| `check figures --scope captions` | `captions.py` | Every numbered figure has a caption and alt text |
| `check figures --scope caption-heads` | `caption_heads.py` | A caption is a bold title, a colon, and a sentence (tables and listings too) |
| `check figures --scope div-syntax` | `div_syntax.py` | A figure is a div, not a labeled image or code-cell options |
| `check figures --scope label-required` | `label_required.py` | Every image in body text belongs to a numbered figure |
| `check figures --scope margin-caption-required` | `margin_caption_required.py` | A margin figure has an italic caption below it |
| `check figures --scope flow` | `flow.py` | Figures and tables are near their first citation (runs only on request) |
| `check figures --scope files` | `files.py` | An image path has the same capital letters as the disk |
| `check images --scope missing` | `missing.py` | Every local image exists, of any file type and in `<img>` tags too |
| `check images --scope external` | `external.py` | Images are not loaded from other websites |
| `check images --scope formats` | `formats.py` | An image opens and matches its file extension |
| `check images --scope svg-xml` | `svg_xml.py` | An SVG file is well-formed XML |
| `check figures --scope print-scale` | `print_scale.py` | A plot prints at the size it was drawn, with readable text (runs only on request) |
| `check figures --scope explore-bindings` | `explore_bindings.py` | An interactive figure matches its reviewed chapter, player, and plot (runs only on request) |

`markdown.py` reads code-cell options and finds the file behind an image path.

`check figures --scope alt-text-style` is in [`prose/`](../prose/README.md) because it uses
the same word list as `concept-caps`. `data-provenance` and `cell-provenance`, about where a
figure's numbers came from, are in [`datasets/`](../datasets/README.md). The size of a figure's text
in the finished PDF is checked by `check pdf --scope figure-font-floor`, in [`pdf/`](../pdf/README.md).

The commit hook runs `print-scale` and `explore-bindings` on changed chapters. `print-scale`
draws each plot with `binder/cli/core/figure_runner.py`.
