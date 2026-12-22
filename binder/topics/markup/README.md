# Markup

Markdown that Pandoc misreads, fenced divs, and callouts:

```markdown
::: {.callout-notebook #nbk-bandwidth title="Why bandwidth binds first"}
Loading the weights takes `{python} load_time` seconds.
:::
```

| Run with | File | Rule |
|---|---|---|
| `check markup --scope patterns` | `patterns.py` | Backticks, dollar signs, asterisks, and multiplication signs are well formed |
| `check markup --scope prose-leaks` | `prose_leaks.py` | No LaTeX that Markdown prints as it is |
| `check markup --scope list-spacing` | `list_spacing.py` | A blank line between a bold lead-in and its list |
| `check markup --scope div-fences` | `div_fences.py` | Only `{...}` or nothing after `:::` |
| `check markup --scope callouts` | `callouts.py` | A known type, a title, and the default icon |
| `check markup --scope callout-title-hygiene` | `callout_title_hygiene.py` | A specific title, with no period or cross-reference |
| `check markup --scope callout-title-case` | `callout_title_case.py` | Titles in sentence case |
| `check markup --scope callout-schema` | `callout_schema.py` | The same bold labels in every callout of a type (opt-in) |
| `check markup --scope cross-chapter-callout-ref` | `cross_chapter_callout_ref.py` | `\ref{}` only to a callout in the same chapter |
| `check markup --scope unclosed-html-comments` | `unclosed_html_comments.py` | Every `<!--` is closed |
| `check markup --scope raw-tex-inline-value` | `raw_tex_inline_value.py` | No computed value inside a LaTeX box |
| `check markup --scope dropcaps` | `dropcaps.py` | The opening paragraph starts with a word |
| `check json --scope syntax` | `json_syntax.py` | Every `.json` file parses |

`callouts` reads the allowed types from
`books/config/shared/base/custom-numbered-blocks.yml`, and `callout-title-case`
reads names and acronyms from `books/config/binder/rules/heading_rules.yaml`.
