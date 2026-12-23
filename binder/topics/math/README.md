# Math

Numbers, units, prices, and math. A cell computes each value and a formatter from
`mlsysim.fmt` writes it, so the text holds only the result:

````markdown
```{python}
from mlsysim.fmt import fmt_memory, fmt_multiple

size_str = fmt_memory(size)
speedup_mult_str = fmt_multiple(speedup)
```

The model needs `{python} size_str` and runs `{python} speedup_mult_str` faster.
````

| Run with | File | Rule |
|---|---|---|
| `check numbers --scope unit-spacing` | `unit_spacing.py` | "100 ms," not "100ms" |
| `check numbers --scope binary-units` | `binary_units.py` | "GB," not "GiB" |
| `check numbers --scope percent-spacing` | `percent_spacing.py` | No space before `%` |
| `check numbers --scope percent-word-before` | `percent_word_before.py` | "5 percent," not "five percent" |
| `check numbers --scope percent-in-captions` | `percent_in_captions.py` | "percent" in captions |
| `check numbers --scope percent-in-tables` | `percent_in_tables.py` | `%` in tables |
| `check numbers --scope percent-in-prose` | `percent_in_prose.py` | "percent" in prose |
| `check numbers --scope currency` | `currency.py` | `$`, not "USD" |
| `check numbers --scope rendered-currency` | `rendered_currency.py` | No stray "USD," `$$`, or LaTeX in the built site (opt-in) |
| `check math --scope times-spacing` | `times_spacing.py` | A space between a times sign and a word |
| `check math --scope times-product-spacing` | `times_product_spacing.py` | Spaces around the times sign in a product |
| `check math --scope attr-leaks` | `attr_leaks.py` | No LaTeX in titles, and only complete math in captions |
| `check math --scope canonical` | `canonical.py` | Formatters make every displayed value |
| `check math --scope prose-contract` | `prose_contract.py` | The text does not repeat what a formatter wrote |
| `check math --scope suffix-consistency` | `suffix_consistency.py` | "TFLOP/s," not "TFLOPS," in `suffix=` |
| `check math --scope multiplier-style` | `multiplier_style.py` | Multipliers come from `fmt_multiple` (opt-in) |
| `check math --scope suffix-semantics` | `suffix_semantics.py` | A formatter, not `suffix=`, for percentages and multipliers (opt-in) |
| `check math --scope latex-balance` | `latex_balance.py` | Dollar signs and braces come in pairs |
| `check math --scope render-audit` | `render_audit.py` | No LaTeX on the built pages; builds every volume (opt-in) |
| `check units --scope binary-in-output` | `binary_in_output.py` | Only `fmt_memory_capacity` takes GiB |
| `check units --scope hardware-version-form` | `hardware_version_form.py` | "TPU v4," not "TPUv4" (opt-in) |
| `check footnotes --scope physical-units` | `physical_units.py` | `pJ/bit`, not `PJ/bit`, anywhere on a page |

`binder format percent-tables` makes the changes that `percent-in-tables` reports,
through `format.py`. `formatters.py` lists the formatters and finds those a cell uses
without importing. Part numbers such as `A100-SXM4-80GB` are exempt from `unit-spacing`
through `books/config/binder/rules/unit_token_allowlist.txt`.

`check math --scope attr-leaks --include-lightbox` also reports math in figure captions,
which the pop-up view of a figure shows as LaTeX.

`check units --scope physics` is in
[`mlsysim/`](../mlsysim/README.md).
