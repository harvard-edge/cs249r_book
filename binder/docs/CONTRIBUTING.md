# Contributing to the ML Systems Textbook

The Machine Learning Systems project welcomes contributions from everyone. This project is maintained by a community of contributors from around the world. We appreciate your help!

Your contributions can cover:

- Identifying and reporting errors in the text or calculations
- Correcting typographical or formatting issues
- Improving chapter content, figures, and diagrams
- Adding quantitative examples or exercises
- Enhancing accessibility and translations
- Suggesting topics for new content

Please read our [Code of Conduct](../../CODE_OF_CONDUCT.md) and the repository-wide [CONTRIBUTING.md](../../CONTRIBUTING.md) before contributing.

If you are unsure whether a contribution fits, open an [issue](https://github.com/harvard-edge/cs249r_book/issues) or start a [discussion](https://github.com/harvard-edge/cs249r_book/discussions).

## Repository Structure

This is a **four-volume textbook** (71 numbered chapters) built with [Quarto](https://quarto.org/docs/get-started/) through the Book Binder CLI (`./binder/binder`):

- **Volume I: Introduction to Machine Learning Systems** (`books/vol1/`, 16 chapters) — Single-machine ML systems and foundations
- **Volume II: Scaling Machine Learning Systems** (`books/vol2/`, 17 chapters) — Distributed systems at fleet scale
- **Volume III: Agentic Machine Learning Systems** (`books/vol3/`, 20 chapters) — Foundation models, memory, tool calling, runtime, and multi-agent systems
- **Volume IV: Physical AI** (`books/vol4/`, 18 chapters) — Perception, planning, enforcement, and governance for machines that act in the physical world

Key directories:

```text
books/
├── vol1/            # Volume I: numbered chapters (01_introduction .. 16_conclusion), frontmatter/, parts/
├── vol2/            # Volume II: numbered chapters (01_introduction .. 17_conclusion), frontmatter/, parts/, backmatter/
├── vol3/            # Volume III: numbered chapters (01_introduction .. 20_conclusion), frontmatter/, parts/
├── vol4/            # Volume IV: numbered chapters (01_boundary .. 18_frontier), frontmatter/, parts/
├── config/          # Canonical Quarto configs (_quarto-{html,pdf,epub}-vol{1..4}.yml), shared/, taxonomy-scope.yml
│   └── binder/      # Book-owned Binder config (binder.yaml), rules/, and baselines/ (see books/config/binder/README.md)
├── assets/          # Shared TikZ, CSS, and downloadable assets
└── shared/          # Shared Lua filters, TeX templates, scripts, and partials
```

Each numbered chapter directory (for example `books/vol1/01_introduction/`) contains:
- A numbered `.qmd` source file (for example `books/vol1/01_introduction/01_introduction.qmd`)
- An `images/` folder with `png/` and `svg/` subdirectories (such as `books/vol1/01_introduction/images/svg/`)
- Optional chapter data, quizzes, and concept metadata

## How to Contribute

### 1. Open or Claim an Issue

If there is an open issue for the contribution you want to make, comment on it so others know you are working on it. Otherwise, open an issue first.

### 2. Fork and Clone

Fork the repository on GitHub and clone your fork:

```bash
git clone https://github.com/YOUR_USERNAME/cs249r_book.git
cd cs249r_book
git remote add upstream https://github.com/harvard-edge/cs249r_book.git
```

The upstream remote is read-only. Push changes to your fork and open a Pull Request against `dev`.

### 3. Set Up the Development Environment

Run the one-time setup command from the repository root:

```bash
./binder/binder setup
```

This installs the pre-commit hooks in `.pre-commit-config.yaml` (including the batched Binder formatter and validator hooks `book-format-all` and `book-check-all`, specialized Binder hooks for BibTeX, images, and EPUB source hygiene, and the standalone `taxonomy-check` hook via `./taxonomy/taxonomy check --files`) and runs `./binder/binder doctor` to verify Python, Quarto, LaTeX, Java/epubcheck, and other tooling.

Every `book-*` hook invokes `./binder/binder` — the same commands you can run locally (`./binder/binder check <group>`, `./binder/binder check structure --scope concept-maps` for chapter `*_concepts.yml` files, or `./binder/binder check all --vol1`). Standalone taxonomy validation and concept graph builds run via `./taxonomy/taxonomy`. See [BINDER.md](BINDER.md) for the full command reference, [BUILD.md](BUILD.md) for manual OS setup instructions, and [`books/config/binder/README.md`](../../books/config/binder/README.md) for book-owned editorial rules and baselines.

If setup reports `pre-commit` is missing, install dependencies with `pip install -r requirements.txt` (in a virtual environment) and re-run `./binder/binder setup`.

### 4. Create a Branch

Always branch from `dev`, not `main`. Use descriptive branch names with the issue number:

```bash
git checkout dev
git pull upstream dev
git checkout -b iss14-fix-typo-in-introduction
```

Examples: `iss5-add-new-example`, `iss42-fix-figure-caption`, `iss100-improve-training-section`.

### 5. Make Your Changes

Keep your edits consistent with the book's conventions:

- **Chapter content** lives in numbered directories under `books/vol1/` through `books/vol4/` (for example `books/vol1/08_training/08_training.qmd`).
- **Images** go in the chapter's `images/png/` (raster) or `images/svg/` (vector) subdirectory.
- **Editorial standards**: Use American English and an academic textbook register (active voice, quantitative claims, concise prose).
- **Inline Python (LEGO cells)**: Quantitative examples use `{python}` cells with small scenario classes. See [LEGO_CELLS.md](LEGO_CELLS.md) for placement, naming, and formatting rules, and [`binder/tools/audit/fmt/README.md`](../tools/audit/fmt/README.md) for precision audits.

### 6. Commit Your Changes

Stage files explicitly (avoid `git add .`):

```bash
git add books/vol1/01_introduction/01_introduction.qmd
git commit -m "Fix caption formatting in introduction chapter (issue #14)"
```

Pre-commit runs Binder validation automatically on commit. If a hook fails, re-run the printed `./binder/binder check ...` command locally to inspect details.

### 7. Build and Verify with Binder

Use Binder from the repository root (never invoke `quarto render` manually without Binder's config management):

```bash
# Fast preview for a single chapter
./binder/binder preview vol1/01_introduction

# Fast single-chapter build while iterating
./binder/binder build html 01_introduction --vol1
./binder/binder build pdf 08_training --vol1 --skip-validate

# Render a complete volume (--vol1, --vol2, --vol3, or --vol4)
./binder/binder build html --vol1
./binder/binder build pdf --vol1
```

### 8. Push and Open a Pull Request

```bash
git push origin your-branch-name
```

**Submit PRs to the `dev` branch, not `main`.**

Open a Pull Request with a brief description and the issue number (e.g., `Fix typo in introduction (issue #14)`). Early draft PRs are welcome; GitHub Actions validates your changes automatically.

## Bug Reports

When reporting errors or issues, include:

1. **Volume and chapter** affected (e.g., `Vol I, Chapter 8: Training`)
2. **Section or page** where the issue appears
3. **Description** of the error (typo, incorrect figure, broken cross-reference, calculation mismatch)
4. **Suggested fix** if you have one

## Contributor Recognition

We use [All Contributors](https://allcontributors.org) to recognize everyone who helps improve the book.

### How to Recognize a Contributor

After merging a PR or resolving an issue, maintainers comment:

```text
@all-contributors please add @username for doc, review
```

### Contribution Types

| Type | Emoji | Use For |
|------|-------|---------|
| `doc` | 📖 | Wrote or improved content |
| `review` | 👀 | Reviewed chapters or PRs |
| `translation` | 🌍 | Translated content |
| `design` | 🎨 | Created diagrams or figures |
| `bug` | 🐛 | Found errors or typos |
| `ideas` | 💡 | Suggested improvements |
