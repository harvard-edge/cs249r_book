# Notation KaTeX Helper (`binder/tools/notation/`)

Private Node.js mini-package used by Binder's strict notation checker
(`binder/cli/checks/notation_strict.py`) to compare reader-visible MathML
output before and after notation macro edits.

## Files

| File | Role |
|---|---|
| `package.json`, `package-lock.json` | Private Node package (`mlsysbook-notation-render`) pinning `katex` (`0.18.2`). |
| `render_math.js` | Stdin/stdout JSON bridge: renders each math item with `katex.renderToString(..., {output: "mathml"})`, strips `<annotation>` TeX source tags so equivalent macro expansions produce identical MathML, and returns `{id: "<mathml>" \| "ERROR: ..."}`. |
| `katex_builtins.json` | Allowlist of standard LaTeX commands built into KaTeX (operators, Greek letters, delimiters, accents), loaded by `notation_strict.py` to distinguish built-in LaTeX commands from raw unregistered symbols. |

## Setup

Install the pinned KaTeX dependency once per checkout before running rendering
verification or Node-backed notation tests:

```bash
cd binder/tools/notation && npm ci
```

## How Binder Invokes It

- **Built-in command allowlist:** `binder/cli/checks/notation_strict.py` loads
  `katex_builtins.json` on every strict notation check
  (`./binder/binder check notation --scope strict` and
  `./binder/binder notation report <files>`). This path is pure Python and does
  not require Node.js.
- **Rendering equivalence verification:** `./binder/binder notation verify <REF> <files>`
  (via `notation_strict.render_mathml()` and `verify_rendering()`) spawns
  `node render_math.js` twice — rendering the `<REF>` version of each file with
  the notation registry as it existed at `<REF>`, and the working-tree version
  with the current registry — and flags any span whose reader-visible MathML
  changed:

  ```bash
  ./binder/binder notation verify HEAD books/vol1/05_nn_computation/05_nn_computation.qmd
  ```

## Maintenance

- When upgrading `katex` in `package.json` / `package-lock.json`, refresh
  `katex_builtins.json` if KaTeX adds or removes built-in LaTeX commands, then
  run `env -u PYTHONPATH python3 -m pytest binder/tests/test_notation_strict.py`.

## Related Documentation

- [`binder/docs/BINDER.md`](../../docs/BINDER.md) — `./binder/binder notation` subcommands and `./binder/binder check notation`
- [`binder/cli/README.md`](../../cli/README.md) — Check implementation conventions
- [`binder/tests/README.md`](../../tests/README.md) — Running `test_notation_strict.py`
