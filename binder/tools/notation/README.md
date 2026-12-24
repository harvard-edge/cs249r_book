# Notation Tools (`binder/tools/notation/`)

`build_notation.py` writes the LaTeX and HTML macros for every registered symbol
into `books/shared/_includes/`. The Quarto configs run it before each render.
`generate_notation_stub.py` regenerates `mlsysim/mlsysim/notation/registry.pyi`.
Run both after adding or changing a symbol in the MLSys·im notation registry.

The rest of the folder is a private Node.js mini-package used by `./binder/binder notation verify`
(`binder/cli/commands/notation.py`) to compare reader-visible MathML
output before and after notation macro edits.

## Files

| File | Role |
|---|---|
| `package.json`, `package-lock.json` | Private Node package (`mlsysbook-notation-render`) pinning `katex` (`0.18.2`). |
| `render_math.js` | Stdin/stdout JSON bridge: renders each math item with `katex.renderToString(..., {output: "mathml"})`, strips `<annotation>` TeX source tags so equivalent macro expansions produce identical MathML, and returns `{id: "<mathml>" \| "ERROR: ..."}`. |

## Setup

Install the pinned KaTeX dependency once per checkout before running rendering
verification or Node-backed notation tests:

```bash
cd binder/tools/notation && npm ci
```

## How Binder Invokes It

- **Rendering equivalence verification:** `./binder/binder notation verify <REF> <files>`
  (via `render()` and `differences()`) spawns
  `node render_math.js` twice — rendering the `<REF>` version of each file with
  the notation registry as it existed at `<REF>`, and the working-tree version
  with the current registry — and flags any span whose reader-visible MathML
  changed:

  ```bash
  ./binder/binder notation verify HEAD books/vol1/05_nn_computation/05_nn_computation.qmd
  ```

## Maintenance

- When upgrading `katex` in `package.json` / `package-lock.json`, refresh
  `binder/topics/notation/katex_builtins.json` if KaTeX adds or removes built-in LaTeX commands, then
  run `env -u PYTHONPATH python3 -m pytest binder/tests/cli/test_notation_command.py`.

## Related Documentation

- [`binder/docs/BINDER.md`](../../docs/BINDER.md) — `./binder/binder notation` subcommands and `./binder/binder check notation`
- [`binder/cli/README.md`](../../cli/README.md) — Check implementation conventions
- [`binder/tests/README.md`](../../tests/README.md) — Running `test_notation_command.py`
