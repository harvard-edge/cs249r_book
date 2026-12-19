# Machine Learning Systems

*Principles and Practices of Engineering Artificially Intelligent Systems*

[![Build](https://img.shields.io/github/actions/workflow/status/harvard-edge/cs249r_book/book-validate-dev.yml?branch=dev&label=Build&logo=githubactions)](https://github.com/harvard-edge/cs249r_book/actions/workflows/book-validate-dev.yml)
[![Website](https://img.shields.io/badge/Read-mlsysbook.ai-blue)](https://mlsysbook.ai/book/)
[![PDF](https://img.shields.io/badge/Download-PDF-red)](https://mlsysbook.ai/book/assets/downloads/Machine-Learning-Systems.pdf)
[![EPUB](https://img.shields.io/badge/Download-EPUB-green)](https://mlsysbook.ai/book/assets/downloads/Machine-Learning-Systems.epub)

**[Read Online](https://mlsysbook.ai/book/)** | **[Volume I](https://mlsysbook.ai/vol1/)** | **[Volume II](https://mlsysbook.ai/vol2/)** | **[CLI Reference](docs/BINDER.md)** | **[Architecture](docs/ARCHITECTURE.md)** | **[Build Guide](docs/BUILD.md)**

---

<!-- EARLY-RELEASE-CALLOUT:START -->
> [!NOTE]
> **📌 Early release (2026)**
>
> The textbook shipped with the **2026** MLSysBook refresh. Chapters, figures, quizzes, cross-refs, and the Quarto build pipeline are **actively iterated** as we teach from the material.
>
> **Feedback** — [GitHub issues](https://github.com/harvard-edge/cs249r_book/issues) or pull requests (errata especially welcome).
<!-- EARLY-RELEASE-CALLOUT:END -->

## What This Is

The ML Systems textbook teaches how to engineer AI systems across four volumes (`books/vol1`–`books/vol4`, 71 numbered chapters), bridging machine learning algorithms with systems engineering from single-machine foundations to physical AI.

This directory holds **Binder**, the textbook's build, formatting, and validation toolchain (`./binder/binder`), its 28 check groups / 194 scopes, containers, and supporting tools. Run it from the repository root as `./binder/binder`. The book sources live in `books/`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module layout and internals.

### This folder is also Binder's configuration folder

[repo2docker](https://repo2docker.readthedocs.io/), the engine behind
mybinder.org, reads its configuration from a repository's `binder/` folder. That
is what runs when someone presses a TinyTorch "Launch Binder" button. It looks
only for a fixed set of file names, and this repository uses two of them here:
`postBuild` and `requirements.txt`.

Keep the toolchain from colliding with that:

- Do not add a top-level `requirements.txt`, `environment.yml`, `Dockerfile`,
  `apt.txt`, `runtime.txt`, `start`, `Pipfile`, or `install.R` to this folder for
  the toolchain's own use. repo2docker would read it and change the cloud image.
- Do not recreate a `.binder/` folder at the repository root. repo2docker
  refuses to build when both `binder/` and `.binder/` exist.

---

## What You Will Learn

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="50%">ML Concepts</th>
      <th align="left" width="50%">Systems Engineering</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Neural networks and deep learning</td>
      <td>Memory hierarchies and caching</td>
    </tr>
    <tr>
      <td>Model architectures (CNNs, Transformers)</td>
      <td>Hardware accelerators (GPUs, TPUs, NPUs)</td>
    </tr>
    <tr>
      <td>Training and optimization</td>
      <td>Distributed systems and parallelism</td>
    </tr>
    <tr>
      <td>Inference and deployment</td>
      <td>Power and thermal management</td>
    </tr>
    <tr>
      <td>Compression and quantization</td>
      <td>Latency, throughput, and efficiency</td>
    </tr>
  </tbody>
</table>

### The ML ↔ Systems Bridge

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="50%">You know...</th>
      <th align="left" width="50%">You will learn...</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>How to train a model</td>
      <td>How training scales across GPU clusters</td>
    </tr>
    <tr>
      <td>That quantization shrinks models</td>
      <td>How INT8 math maps to silicon</td>
    </tr>
    <tr>
      <td>What a transformer is</td>
      <td>Why KV-cache dominates memory</td>
    </tr>
    <tr>
      <td>Models run on GPUs</td>
      <td>How schedulers balance latency vs throughput</td>
    </tr>
    <tr>
      <td>Edge devices have limits</td>
      <td>How to co-design models and hardware</td>
    </tr>
  </tbody>
</table>

### Book Structure

The four volumes study progressively larger units of analysis, from one model to an action in the physical world.

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="20%">Volume</th>
      <th align="left" width="30%">Theme</th>
      <th align="left" width="50%">Focus</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Volume I</b></td>
      <td>Build, Optimize, Deploy</td>
      <td>Single-machine ML systems, foundational principles</td>
    </tr>
    <tr>
      <td><b>Volume II</b></td>
      <td>Scale, Distribute, Govern</td>
      <td>Distributed systems at production scale</td>
    </tr>
    <tr>
      <td><b>Volume III</b></td>
      <td>Agentic ML Systems</td>
      <td>Agent trajectories, tools, evaluation, and cost</td>
    </tr>
    <tr>
      <td><b>Volume IV</b></td>
      <td>Physical AI</td>
      <td>Perception, control, and physical constraints</td>
    </tr>
  </tbody>
</table>

#### Volume I: Introduction to Machine Learning Systems (16 chapters, `books/vol1/`)

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="22%">Part</th>
      <th align="left" width="23%">Focus</th>
      <th align="left" width="55%">Chapters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Foundations</b></td>
      <td>Core principles</td>
      <td>Introduction (01), System Paradigms (02), ML Lifecycle (03), Data Engineering (04)</td>
    </tr>
    <tr>
      <td><b>Build</b></td>
      <td>Core mechanisms</td>
      <td>NN Computation (05), NN Architectures (06), Frameworks (07), Training (08)</td>
    </tr>
    <tr>
      <td><b>Optimize</b></td>
      <td>Efficiency &amp; speed</td>
      <td>Data Selection (09), Model Compression (10), HW Acceleration (11), Benchmarking (12)</td>
    </tr>
    <tr>
      <td><b>Deploy</b></td>
      <td>Production systems</td>
      <td>Model Serving (13), MLOps (14), Responsible Engineering (15), Conclusion (16)</td>
    </tr>
  </tbody>
</table>

#### Volume II: Scaling Machine Learning Systems (17 chapters, `books/vol2/`)

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="22%">Part</th>
      <th align="left" width="23%">Focus</th>
      <th align="left" width="55%">Chapters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Fleet Foundations</b></td>
      <td>Cluster infrastructure</td>
      <td>Introduction (01), Compute Infrastructure (02), Network Fabrics (03), Data Storage (04)</td>
    </tr>
    <tr>
      <td><b>Distributed ML</b></td>
      <td>Multi-node training</td>
      <td>Collective Communication (05), Distributed Training (06), Fault Tolerance (07), Fleet Orchestration (08)</td>
    </tr>
    <tr>
      <td><b>Deployment at Scale</b></td>
      <td>Serving &amp; operations</td>
      <td>Performance Engineering (09), Inference (10), Edge Intelligence (11), Ops at Scale (12)</td>
    </tr>
    <tr>
      <td><b>Responsible Fleet</b></td>
      <td>Governance &amp; trust</td>
      <td>Security &amp; Privacy (13), Robust AI (14), Sustainable AI (15), Responsible AI (16), Conclusion (17)</td>
    </tr>
  </tbody>
</table>

#### Volume III: Agentic Machine Learning Systems (20 chapters, `books/vol3/`)

Covers foundation model inference and test-time compute (`01`–`03`), context engineering, KV cache, and long-term memory (`04`–`06`), tool calling, sandboxes, and security (`07`–`09`), agent harness, durable execution, failure recovery, evaluation, and operations (`10`–`14`), trajectory curation, fine-tuning, and RLVR (`15`–`17`), multi-agent systems, agent economics, and synthesis (`18`–`20`).

#### Volume IV: Physical AI (18 chapters, `books/vol4/`)

Covers the causal boundary (`01`), anatomy of body, brain, and nervous system (`02`–`04`), data, training, and evaluation (`05`–`07`), perception, memory, intent, planning, enforcement, and placement (`08`–`13`), and intervention, verification, release, responsibility, and the frontier (`14`–`18`).

---

## What Makes This Book Different

**Systems first**: Start with hardware constraints and work up to algorithms, not the other way around.

**Production focus**: Every concept connects to production deployment scenarios, not only research benchmarks.

**Open and evolving**: Community-driven updates keep content current with a fast-moving field.

**Hands-on companion**: Pair with [TinyTorch](../tinytorch/) to build what you learn from scratch.

---

## Quick Start

### For Readers

```bash
# Read online
open https://mlsysbook.ai/book/

# Download formats
curl -O https://mlsysbook.ai/book/assets/downloads/Machine-Learning-Systems.pdf
curl -O https://mlsysbook.ai/book/assets/downloads/Machine-Learning-Systems.epub
```

### For Contributors

Run Binder from the repository root. A whole-book build with no selector
defaults to Volume I. Choose one volume with `--vol1` through `--vol4`, or use
`--all` for the series. A successful whole-volume build requires a nonempty
output file even when you pass `--skip-validate`.

```bash
# First time setup
./binder/binder setup
./binder/binder doctor

# Daily workflow
./binder/binder clean              # Clean build artifacts
./binder/binder build              # Build Volume I in HTML
./binder/binder preview intro      # Preview chapter with live reload

# Build all formats
./binder/binder build pdf          # Build PDF
./binder/binder build epub         # Build EPUB

# Utilities & validation
./binder/binder --help             # Show all commands (also -h or help)
./binder/binder list --vol1        # List chapters (--vol1 through --vol4)
./binder/binder check all --vol1   # Run curated validation checks (same family as pre-commit)
./binder/binder check all --vol1 --timing  # Show per-scope timings sorted slowest-first
BINDER_NO_CACHE=1 ./binder/binder check code --vol1  # Bypass content-addressed check cache
./binder/binder fix repo-health    # Repo diagnostics
```

### Check a calculation

Start with the smallest input that reproduces the issue. The execution
check runs a chapter in source order. The unit and structure checks inspect
its source. A rendered-output check also needs HTML from the same revision.

```bash
./binder/binder check code --scope exec --path books/vol3/10_agent_harness/10_agent_harness.qmd
./binder/binder check code --scope lego-dead-code --vol2
./binder/binder check json books/vol1/01_introduction/introduction_quizzes.json --json
./binder/binder check code --all-scopes
```

For code and JSON checks, choose positional files, a single `--path`, or a
volume. A group with only opt-in checks needs `--scope NAME` or `--all-scopes`.
Empty selections, missing files and unknown scopes return an error. Use
`./binder/binder check GROUP help` to see the available checks.

Use `./binder/binder format TARGET --check PATH` to preview formatting without
writing to the manuscript. Use `format TARGET --help` to see available options.
With no paths, formatters cover the book. A misspelled option or missing file
stops the command before it edits any files. The Python formatter leaves
displayed examples alone unless you supply `--include-display`.

The notation checks validate registered names in chapter math and quizzes.
Only chapter sources use the per-chapter `notation-local` list. Define any
quiz-specific symbols in the question so students can solve it on its own.

Run `./binder/binder check figures --scope explore-bindings` after changing
an interactive chapter or player. A chapter edit invalidates the review
digest of each enrolled figure in that chapter. Compare the rendered art
and playback with the revised example before refreshing the registry.
This check reads source and player files. Inspect the generated figures in
the HTML build to confirm that the Explore controls still work.

### Where to change Binder

| Responsibility | Location |
| --- | --- |
| Launch and TeX search path | `binder/binder` |
| Command selection and build arguments | `binder/cli/main.py` |
| Configuration, chapter discovery and process control | `binder/cli/core/` |
| Rendering and output checks | `binder/cli/commands/build.py` |
| Check groups and reporting | `binder/cli/commands/validate.py` |
| Check targets and volume selection | `binder/cli/commands/_validation_targets.py` |
| Individual source checks and rendered-text comparisons | `binder/cli/checks/` and `binder/tools/audit/fmt/` |
| Regression tests and sample inputs | `binder/tests/` |

Keep new checks in focused modules. Register their scopes in the command
layer. Include a failing example and a passing control in the tests.

### Iterate on one chapter

From the repository root, select a volume and a chapter filename or readable
title. The same command supports `--vol1`, `--vol2`, `--vol3`, and `--vol4`:

```bash
./binder/binder build pdf "causal boundary" --vol4 --skip-validate -v
./binder/binder build pdf 02_body --vol4 --skip-validate
./binder/binder build pdf "Preface" --vol4 --skip-validate
./binder/binder build html "causal boundary" --vol4
./binder/binder list --vol4
./binder/binder layout purpose books/_build/pdf-vol4/chapters/01_boundary/01_boundary.pdf --vol4 --chapter "causal boundary"
```

Names match exact filenames first, then titles, unique partial names, and close
typos. Ambiguous queries list the matching paths and stop; they never choose an
arbitrary chapter. Use commas to select several chapters, or a volume-prefixed
path such as `vol4/01_boundary/01_boundary.qmd`.

Each selective build renders the generated `index.qmd` plus the selected
chapter(s). Quarto may also report processing the root `404.qmd` as book-project
housekeeping; it is not included in the PDF's chapter content. For Volume IV PDF/EPUB, the index comes from
`books/vol4/frontmatter/about.qmd`; selecting the preface itself renders it only
once. Canonical volume configs are unchanged, and previous generated entry
points are restored when the command finishes or is interrupted.

Outputs are isolated under
`books/_build/<format>-<volume>/chapters/<chapter>/`, for example
`books/_build/pdf-vol4/chapters/01_boundary/01_boundary.pdf`. A selective build
does not overwrite the full-volume PDF. Builds in one checkout must run one at
a time because Quarto uses a shared active config and index; to build several
chapters at once, add `--parallel`, which runs each build in its own git
worktree (see [Parallel builds](docs/BINDER.md#parallel-builds)).

Isolated chapters have local numbering and may have unresolved references to
omitted chapters. `--skip-validate` supports these layout iterations; finish
with `./binder/binder build pdf --vol4` to verify the complete volume with its
canonical numbering and references. For isolated proofs mapped to a trusted
full-book AUX file, use `binder layout chapter` instead.

The existing opener-fit gate supports all four volumes and both titled Purpose
sections and untitled opening hooks. It checks every prose paragraph and any
callout before the first pagebreak against the chapter's actual PDF title page.
It reports missing chapters or unmatched source/PDF text as failures. Use
`--chapter` for a selective proof; omitting it requires all canonical main
chapters to be present:

```bash
./binder/binder layout purpose books/_build/pdf-vol4/Machine-Learning-Systems-Vol4.pdf --vol4
# Equivalent check against the standard full-volume output path:
./binder/binder check pdf --vol4 --scope purpose-overflow
```

This text-fit gate complements visual inspection of the cover figure, margin
content, and learning-objectives page; it does not inspect figure geometry.

---

## Directory Structure

```text
.
├── books/                         # Textbook sources (4 volumes, 71 chapters)
│   ├── vol1/                      # Volume I: Introduction to ML Systems (01–16)
│   ├── vol2/                      # Volume II: Scaling ML Systems (01–17)
│   ├── vol3/                      # Volume III: Agentic ML Systems (01–20)
│   ├── vol4/                      # Volume IV: Physical AI (01–18)
│   ├── config/                    # Canonical _quarto-{html,pdf,epub}-vol{1..4}.yml
│   ├── assets/                    # Shared TikZ, CSS, and downloadable assets
│   └── shared/                    # Shared Lua filters, TeX templates, scripts, partials
└── binder/                        # Build, formatting, and validation toolchain
    ├── binder                     # CLI entry point (./binder/binder)
    ├── postBuild                  # mybinder.org (repo2docker) TinyTorch hook
    ├── requirements.txt           # mybinder.org (repo2docker) TinyTorch dependencies
    ├── cli/                       # Modular CLI (main.py, core/, commands/, checks/, data/)
    ├── config/                    # Linting configuration (.lycheeignore)
    ├── docker/                    # Linux (Ubuntu 24.04) and Windows build containers
    ├── docs/                      # Binder documentation (ARCHITECTURE, BINDER, BUILD, ...)
    ├── tests/                     # Pytest test suite
    ├── tools/                     # Dependency manifests, figure helpers, audit & release scripts
    └── vscode-ext/                # VS Code / Cursor extension
```

---

## Documentation

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="22%">Audience</th>
      <th align="left" width="78%">Resources</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Readers</b></td>
      <td><a href="https://mlsysbook.ai/book/">Online Book</a> ・ <a href="https://mlsysbook.ai/vol1/">Volume I</a> ・ <a href="https://mlsysbook.ai/vol2/">Volume II</a> ・ <a href="https://mlsysbook.ai/book/assets/downloads/Machine-Learning-Systems.pdf">PDF</a></td>
    </tr>
    <tr>
      <td><b>Authors &amp; Contributors</b></td>
      <td><a href="docs/CONTRIBUTING.md">CONTRIBUTING.md</a> ・ <a href="docs/BUILD.md">BUILD.md</a> ・ <a href="docs/BINDER.md">BINDER.md</a> ・ <a href="docs/LEGO_CELLS.md">LEGO_CELLS.md</a></td>
    </tr>
    <tr>
      <td><b>Binder Maintainers</b></td>
      <td><a href="docs/ARCHITECTURE.md">ARCHITECTURE.md</a> ・ <a href="cli/README.md">cli/README.md</a> ・ <a href="docs/CONTAINER_BUILDS.md">CONTAINER_BUILDS.md</a></td>
    </tr>
  </tbody>
</table>

Binder is the public automation API for book build/validate/maintenance workflows.
Use Binder subcommands in editor integrations and CI where possible.

---

## Contributing

We welcome contributions! See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

1. **Fork and clone** the repository
2. **Set up** your environment: `./binder/binder setup`
3. **Find an issue** or propose a change
4. **Make your changes** in `books/` (one directory per volume)
5. **Preview** your changes: `./binder/binder preview <chapter>`
6. **Submit a PR** with a clear description

---

## Related

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="30%">Component</th>
      <th align="left" width="70%">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="../README.md">Main README</a></b></td>
      <td>Project overview and ecosystem</td>
    </tr>
    <tr>
      <td><b><a href="../tinytorch/">TinyTorch</a></b></td>
      <td>Build ML frameworks from scratch</td>
    </tr>
    <tr>
      <td><b><a href="../kits/">Hardware Kits</a></b></td>
      <td>Deploy to Arduino, Raspberry Pi, edge devices</td>
    </tr>
    <tr>
      <td><b><a href="https://mlsysbook.ai/book/">Website</a></b></td>
      <td>Read the book online</td>
    </tr>
  </tbody>
</table>

---

## Contributors

Thanks to these wonderful people who helped improve the book!

**Legend:** 🪲 Bug Hunter · ⚡ Code Warrior · 📚 Documentation Hero · 🎨 Design Artist · 🧠 Idea Generator · 🔎 Code Reviewer · 🧪 Test Engineer · 🛠️ Tool Builder

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table width="100%" style="width:100%">
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/profvjreddi"><img src="https://avatars.githubusercontent.com/profvjreddi?v=4?s=80" width="80px;" alt="Vijay Janapa Reddi"/><br /><sub><b>Vijay Janapa Reddi</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🧠 🔎 🧪 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/hzeljko"><img src="https://avatars.githubusercontent.com/hzeljko?v=4?s=80" width="80px;" alt="Zeljko Hrcek"/><br /><sub><b>Zeljko Hrcek</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shashank-Tripathi-07"><img src="https://avatars.githubusercontent.com/u/178375647?v=4?v=4?s=80" width="80px;" alt="Rocky"/><br /><sub><b>Rocky</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/farhan523"><img src="https://avatars.githubusercontent.com/u/62025759?v=4?v=4?s=80" width="80px;" alt="Farhan Asghar"/><br /><sub><b>Farhan Asghar</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Mjrovai"><img src="https://avatars.githubusercontent.com/Mjrovai?v=4?s=80" width="80px;" alt="Marcelo Rovai"/><br /><sub><b>Marcelo Rovai</b></sub></a><br />🧑‍💻 🎨 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/oamazonasgabriel"><img src="https://avatars.githubusercontent.com/oamazonasgabriel?v=4?s=80" width="80px;" alt="Gabriel Amazonas"/><br /><sub><b>Gabriel Amazonas</b></sub></a><br />🪲 ✍️ 🧠</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/octo-patch"><img src="https://avatars.githubusercontent.com/u/266937838?v=4?v=4?s=80" width="80px;" alt="Octopus"/><br /><sub><b>Octopus</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Tess314"><img src="https://avatars.githubusercontent.com/Tess314?v=4?s=80" width="80px;" alt="Tess Watt"/><br /><sub><b>Tess Watt</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Jahnic-kb"><img src="https://avatars.githubusercontent.com/Jahnic-kb?v=4?s=80" width="80px;" alt="Jahnic Beck"/><br /><sub><b>Jahnic Beck</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/bluebaer7"><img src="https://avatars.githubusercontent.com/u/44038795?v=4?v=4?s=80" width="80px;" alt="bluebaer"/><br /><sub><b>bluebaer</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/kai4avaya"><img src="https://avatars.githubusercontent.com/kai4avaya?v=4?s=80" width="80px;" alt="Kai Kleinbard"/><br /><sub><b>Kai Kleinbard</b></sub></a><br />🧑‍💻 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/didier-durand"><img src="https://avatars.githubusercontent.com/didier-durand?v=4?s=80" width="80px;" alt="Didier Durand"/><br /><sub><b>Didier Durand</b></sub></a><br />✍️ 🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/salmanmkc"><img src="https://avatars.githubusercontent.com/u/32169182?v=4?v=4?s=80" width="80px;" alt="Salman Chishti"/><br /><sub><b>Salman Chishti</b></sub></a><br />🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/GronuJ"><img src="https://avatars.githubusercontent.com/u/152858896?v=4?v=4?s=80" width="80px;" alt="GronuJ"/><br /><sub><b>GronuJ</b></sub></a><br />🪲 ✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/gustaf-hammarberg"><img src="https://avatars.githubusercontent.com/u/46937826?v=4?v=4?s=80" width="80px;" alt="Gustaf Hammarberg"/><br /><sub><b>Gustaf Hammarberg</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/obsessor-ak1"><img src="https://avatars.githubusercontent.com/u/56510780?v=4?v=4?s=80" width="80px;" alt="Aayush Kumar"/><br /><sub><b>Aayush Kumar</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/tddg"><img src="https://avatars.githubusercontent.com/u/1696190?v=4?v=4?s=80" width="80px;" alt="Yue Cheng"/><br /><sub><b>Yue Cheng</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/s3rg3ysh"><img src="https://avatars.githubusercontent.com/u/122926347?v=4?v=4?s=80" width="80px;" alt="s3rg3ysh"/><br /><sub><b>s3rg3ysh</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/JOhnsonKC201"><img src="https://avatars.githubusercontent.com/u/176641612?v=4?v=4?s=80" width="80px;" alt="Johnson K C"/><br /><sub><b>Johnson K C</b></sub></a><br />🧑‍💻 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/MBK-fr"><img src="https://avatars.githubusercontent.com/u/41642346?v=4?v=4?s=80" width="80px;" alt="mehdi B"/><br /><sub><b>mehdi B</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ShivtejG236"><img src="https://avatars.githubusercontent.com/u/91597404?v=4?v=4?s=80" width="80px;" alt="Shivtej Gaikwad"/><br /><sub><b>Shivtej Gaikwad</b></sub></a><br />🪲 🧑‍💻</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jasonjabbour"><img src="https://avatars.githubusercontent.com/jasonjabbour?v=4?s=80" width="80px;" alt="Jason Jabbour"/><br /><sub><b>Jason Jabbour</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/uchendui"><img src="https://avatars.githubusercontent.com/uchendui?v=4?s=80" width="80px;" alt="Ikechukwu Uchendu"/><br /><sub><b>Ikechukwu Uchendu</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Naeemkh"><img src="https://avatars.githubusercontent.com/Naeemkh?v=4?s=80" width="80px;" alt="Naeem Khoshnevis"/><br /><sub><b>Naeem Khoshnevis</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Sara-Khosravi"><img src="https://avatars.githubusercontent.com/Sara-Khosravi?v=4?s=80" width="80px;" alt="Sara Khosravi"/><br /><sub><b>Sara Khosravi</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/V0XNIHILI"><img src="https://avatars.githubusercontent.com/V0XNIHILI?v=4?s=80" width="80px;" alt="Douwe den Blanken"/><br /><sub><b>Douwe den Blanken</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/18jeffreyma"><img src="https://avatars.githubusercontent.com/18jeffreyma?v=4?s=80" width="80px;" alt="Jeffrey Ma"/><br /><sub><b>Jeffrey Ma</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/shanzehbatool"><img src="https://avatars.githubusercontent.com/shanzehbatool?v=4?s=80" width="80px;" alt="shanzehbatool"/><br /><sub><b>shanzehbatool</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/eliasab16"><img src="https://avatars.githubusercontent.com/eliasab16?v=4?s=80" width="80px;" alt="Elias"/><br /><sub><b>Elias</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/JaredP94"><img src="https://avatars.githubusercontent.com/JaredP94?v=4?s=80" width="80px;" alt="Jared Ping"/><br /><sub><b>Jared Ping</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ishapira1"><img src="https://avatars.githubusercontent.com/ishapira1?v=4?s=80" width="80px;" alt="Itai Shapira"/><br /><sub><b>Itai Shapira</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/8863743b4f26c1a20e730fcf7ebc3bc0?d=identicon&s=100?v=4?s=80" width="80px;" alt="Maximilian Lam"/><br /><sub><b>Maximilian Lam</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jaysonzlin"><img src="https://avatars.githubusercontent.com/jaysonzlin?v=4?s=80" width="80px;" alt="Jayson Lin"/><br /><sub><b>Jayson Lin</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/sophiacho1"><img src="https://avatars.githubusercontent.com/sophiacho1?v=4?s=80" width="80px;" alt="Sophia Cho"/><br /><sub><b>Sophia Cho</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/andreamurillomtz"><img src="https://avatars.githubusercontent.com/andreamurillomtz?v=4?s=80" width="80px;" alt="Andrea"/><br /><sub><b>Andrea</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/alxrod"><img src="https://avatars.githubusercontent.com/alxrod?v=4?s=80" width="80px;" alt="Alex Rodriguez"/><br /><sub><b>Alex Rodriguez</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/korneelf1"><img src="https://avatars.githubusercontent.com/korneelf1?v=4?s=80" width="80px;" alt="Korneel Van den Berghe"/><br /><sub><b>Korneel Van den Berghe</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/foundingnimo"><img src="https://avatars.githubusercontent.com/foundingnimo?v=4?s=80" width="80px;" alt="Nimo"/><br /><sub><b>Nimo</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/colbybanbury"><img src="https://avatars.githubusercontent.com/colbybanbury?v=4?s=80" width="80px;" alt="Colby Banbury"/><br /><sub><b>Colby Banbury</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/zishenwan"><img src="https://avatars.githubusercontent.com/zishenwan?v=4?s=80" width="80px;" alt="Zishen Wan"/><br /><sub><b>Zishen Wan</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/mmaz"><img src="https://avatars.githubusercontent.com/mmaz?v=4?s=80" width="80px;" alt="Mark Mazumder"/><br /><sub><b>Mark Mazumder</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ma3mool"><img src="https://avatars.githubusercontent.com/ma3mool?v=4?s=80" width="80px;" alt="Abdulrahman Mahmoud"/><br /><sub><b>Abdulrahman Mahmoud</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/DivyaAmirtharaj"><img src="https://avatars.githubusercontent.com/DivyaAmirtharaj?v=4?s=80" width="80px;" alt="Divya Amirtharaj"/><br /><sub><b>Divya Amirtharaj</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/srivatsankrishnan"><img src="https://avatars.githubusercontent.com/srivatsankrishnan?v=4?s=80" width="80px;" alt="Srivatsan Krishnan"/><br /><sub><b>Srivatsan Krishnan</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/arnaumarin"><img src="https://avatars.githubusercontent.com/arnaumarin?v=4?s=80" width="80px;" alt="marin-llobet"/><br /><sub><b>marin-llobet</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aptl26"><img src="https://avatars.githubusercontent.com/aptl26?v=4?s=80" width="80px;" alt="Aghyad Deeb"/><br /><sub><b>Aghyad Deeb</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/James-QiuHaoran"><img src="https://avatars.githubusercontent.com/James-QiuHaoran?v=4?s=80" width="80px;" alt="Haoran Qiu"/><br /><sub><b>Haoran Qiu</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Ekhao"><img src="https://avatars.githubusercontent.com/Ekhao?v=4?s=80" width="80px;" alt="Emil Njor"/><br /><sub><b>Emil Njor</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ELSuitorHarvard"><img src="https://avatars.githubusercontent.com/ELSuitorHarvard?v=4?s=80" width="80px;" alt="ELSuitorHarvard"/><br /><sub><b>ELSuitorHarvard</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/kaiM0ves"><img src="https://avatars.githubusercontent.com/kaiM0ves?v=4?s=80" width="80px;" alt="kaiM0ves"/><br /><sub><b>kaiM0ves</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/oishib"><img src="https://avatars.githubusercontent.com/oishib?v=4?s=80" width="80px;" alt="oishib"/><br /><sub><b>oishib</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jared-ni"><img src="https://avatars.githubusercontent.com/jared-ni?v=4?s=80" width="80px;" alt="Jared Ni"/><br /><sub><b>Jared Ni</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AditiR-42"><img src="https://avatars.githubusercontent.com/AditiR-42?v=4?s=80" width="80px;" alt="Aditi Raju"/><br /><sub><b>Aditi Raju</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/MichaelSchnebly"><img src="https://avatars.githubusercontent.com/MichaelSchnebly?v=4?s=80" width="80px;" alt="Michael Schnebly"/><br /><sub><b>Michael Schnebly</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/VThuong99"><img src="https://avatars.githubusercontent.com/VThuong99?v=4?s=80" width="80px;" alt="Thuong Duong"/><br /><sub><b>Thuong Duong</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/leo47007"><img src="https://avatars.githubusercontent.com/leo47007?v=4?s=80" width="80px;" alt="Yu-Shun Hsiao"/><br /><sub><b>Yu-Shun Hsiao</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/BaeHenryS"><img src="https://avatars.githubusercontent.com/BaeHenryS?v=4?s=80" width="80px;" alt="Henry Bae"/><br /><sub><b>Henry Bae</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/eimlav"><img src="https://avatars.githubusercontent.com/eimlav?v=4?s=80" width="80px;" alt="Eimhin Laverty"/><br /><sub><b>Eimhin Laverty</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jaywonchung"><img src="https://avatars.githubusercontent.com/jaywonchung?v=4?s=80" width="80px;" alt="Jae-Won Chung"/><br /><sub><b>Jae-Won Chung</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ShvetankPrakash"><img src="https://avatars.githubusercontent.com/ShvetankPrakash?v=4?s=80" width="80px;" alt="Shvetank Prakash"/><br /><sub><b>Shvetank Prakash</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/marcozennaro"><img src="https://avatars.githubusercontent.com/marcozennaro?v=4?s=80" width="80px;" alt="Marco Zennaro"/><br /><sub><b>Marco Zennaro</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aryatschand"><img src="https://avatars.githubusercontent.com/aryatschand?v=4?s=80" width="80px;" alt="Arya Tschand"/><br /><sub><b>Arya Tschand</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/arbass22"><img src="https://avatars.githubusercontent.com/arbass22?v=4?s=80" width="80px;" alt="Andrew Bass"/><br /><sub><b>Andrew Bass</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/pongtr"><img src="https://avatars.githubusercontent.com/pongtr?v=4?s=80" width="80px;" alt="Pong Trairatvorakul"/><br /><sub><b>Pong Trairatvorakul</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/euranofshin"><img src="https://avatars.githubusercontent.com/euranofshin?v=4?s=80" width="80px;" alt="Eura Nofshin"/><br /><sub><b>Eura Nofshin</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/0c931fcfd03cd548d44c90602dd773ba?d=identicon&s=100?v=4?s=80" width="80px;" alt="Matthew Stewart"/><br /><sub><b>Matthew Stewart</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/af39c27c6090c50a1921a9b6366e81cc?d=identicon&s=100?v=4?s=80" width="80px;" alt="Emeka Ezike"/><br /><sub><b>Emeka Ezike</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jianqingdu"><img src="https://avatars.githubusercontent.com/jianqingdu?v=4?s=80" width="80px;" alt="jianqingdu"/><br /><sub><b>jianqingdu</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jzhou1318"><img src="https://avatars.githubusercontent.com/jzhou1318?v=4?s=80" width="80px;" alt="Jennifer Zhou"/><br /><sub><b>Jennifer Zhou</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/vitasam"><img src="https://avatars.githubusercontent.com/vitasam?v=4?s=80" width="80px;" alt="The Random DIY"/><br /><sub><b>The Random DIY</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/468ef35acc69f3266efd700992daa369?d=identicon&s=100?v=4?s=80" width="80px;" alt="Fatima Shah"/><br /><sub><b>Fatima Shah</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/BrunoScaglione"><img src="https://avatars.githubusercontent.com/BrunoScaglione?v=4?s=80" width="80px;" alt="Bruno Scaglione"/><br /><sub><b>Bruno Scaglione</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Allen-Kuang"><img src="https://avatars.githubusercontent.com/Allen-Kuang?v=4?s=80" width="80px;" alt="Allen-Kuang"/><br /><sub><b>Allen-Kuang</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/taunoe"><img src="https://avatars.githubusercontent.com/taunoe?v=4?s=80" width="80px;" alt="Tauno Erik"/><br /><sub><b>Tauno Erik</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/gnodipac886"><img src="https://avatars.githubusercontent.com/gnodipac886?v=4?s=80" width="80px;" alt="gnodipac886"/><br /><sub><b>gnodipac886</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/serco425"><img src="https://avatars.githubusercontent.com/serco425?v=4?s=80" width="80px;" alt="Sercan Aygün"/><br /><sub><b>Sercan Aygün</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/TheHiddenLayer"><img src="https://avatars.githubusercontent.com/TheHiddenLayer?v=4?s=80" width="80px;" alt="TheHiddenLayer"/><br /><sub><b>TheHiddenLayer</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Gjain234"><img src="https://avatars.githubusercontent.com/Gjain234?v=4?s=80" width="80px;" alt="Gauri Jain"/><br /><sub><b>Gauri Jain</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/FinAminToastCrunch"><img src="https://avatars.githubusercontent.com/FinAminToastCrunch?v=4?s=80" width="80px;" alt="Fin Amin"/><br /><sub><b>Fin Amin</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/alex-oesterling"><img src="https://avatars.githubusercontent.com/alex-oesterling?v=4?s=80" width="80px;" alt="Alex Oesterling"/><br /><sub><b>Alex Oesterling</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AbenezerKb"><img src="https://avatars.githubusercontent.com/AbenezerKb?v=4?s=80" width="80px;" alt="Abenezer Angamo"/><br /><sub><b>Abenezer Angamo</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/BravoBaldo"><img src="https://avatars.githubusercontent.com/BravoBaldo?v=4?s=80" width="80px;" alt="Baldassarre Cesarano"/><br /><sub><b>Baldassarre Cesarano</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aethernavshulkraven-allain"><img src="https://avatars.githubusercontent.com/aethernavshulkraven-allain?v=4?s=80" width="80px;" alt="अरनव शुक्ला | Arnav Shukla"/><br /><sub><b>अरनव शुक्ला | Arnav Shukla</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/RinZ27"><img src="https://avatars.githubusercontent.com/RinZ27?v=4?s=80" width="80px;" alt="Rin"/><br /><sub><b>Rin</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/bilgeacun"><img src="https://avatars.githubusercontent.com/bilgeacun?v=4?s=80" width="80px;" alt="Bilge Acun"/><br /><sub><b>Bilge Acun</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/atcheng2"><img src="https://avatars.githubusercontent.com/atcheng2?v=4?s=80" width="80px;" alt="Andy Cheng"/><br /><sub><b>Andy Cheng</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/arighosh05"><img src="https://avatars.githubusercontent.com/arighosh05?v=4?s=80" width="80px;" alt="Aritra Ghosh"/><br /><sub><b>Aritra Ghosh</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/abigailswallow"><img src="https://avatars.githubusercontent.com/abigailswallow?v=4?s=80" width="80px;" alt="abigailswallow"/><br /><sub><b>abigailswallow</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/YangZhou1997"><img src="https://avatars.githubusercontent.com/YangZhou1997?v=4?s=80" width="80px;" alt="Yang Zhou"/><br /><sub><b>Yang Zhou</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/XaicuL"><img src="https://avatars.githubusercontent.com/XaicuL?v=4?s=80" width="80px;" alt="JEON HYUNJUN(Luciano)"/><br /><sub><b>JEON HYUNJUN(Luciano)</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/emmanuel2406"><img src="https://avatars.githubusercontent.com/emmanuel2406?v=4?s=80" width="80px;" alt="Emmanuel Rassou"/><br /><sub><b>Emmanuel Rassou</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jasonlyik"><img src="https://avatars.githubusercontent.com/jasonlyik?v=4?s=80" width="80px;" alt="Jason Yik"/><br /><sub><b>Jason Yik</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jessicaquaye"><img src="https://avatars.githubusercontent.com/jessicaquaye?v=4?s=80" width="80px;" alt="Jessica Quaye"/><br /><sub><b>Jessica Quaye</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/cursoragent"><img src="https://avatars.githubusercontent.com/cursoragent?v=4?s=80" width="80px;" alt="Cursor Agent"/><br /><sub><b>Cursor Agent</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/happyappledog"><img src="https://avatars.githubusercontent.com/happyappledog?v=4?s=80" width="80px;" alt="happyappledog"/><br /><sub><b>happyappledog</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/snuggs"><img src="https://avatars.githubusercontent.com/snuggs?v=4?s=80" width="80px;" alt="Snuggs"/><br /><sub><b>Snuggs</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/swilcock0"><img src="https://avatars.githubusercontent.com/swilcock0?v=4?s=80" width="80px;" alt="Sam Wilcock"/><br /><sub><b>Sam Wilcock</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/sjohri20"><img src="https://avatars.githubusercontent.com/sjohri20?v=4?s=80" width="80px;" alt="Shreya Johri"/><br /><sub><b>Shreya Johri</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/skmur"><img src="https://avatars.githubusercontent.com/skmur?v=4?s=80" width="80px;" alt="Sonia Murthy"/><br /><sub><b>Sonia Murthy</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/fc4f3460cdfb9365ab59bdeafb06413e?d=identicon&s=100?v=4?s=80" width="80px;" alt="Costin-Andrei Oncescu"/><br /><sub><b>Costin-Andrei Oncescu</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/0d6b8616427d8b19d425c9808692e347?d=identicon&s=100?v=4?s=80" width="80px;" alt="formlsysbookissue"/><br /><sub><b>formlsysbookissue</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/7cd8d5dfd83071f23979019d97655dc5?d=identicon&s=100?v=4?s=80" width="80px;" alt="Annie Laurie Cook"/><br /><sub><b>Annie Laurie Cook</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/5aa037840c0ca11ee42784ed4843c655?d=identicon&s=100?v=4?s=80" width="80px;" alt="Parampreet Singh"/><br /><sub><b>Parampreet Singh</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/b15b6e0e9adf58099905c1a0fd474cb9?d=identicon&s=100?v=4?s=80" width="80px;" alt="Vijay Edupuganti"/><br /><sub><b>Vijay Edupuganti</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/f88052cca4f401d9b0f43aed0a53434a?d=identicon&s=100?v=4?s=80" width="80px;" alt="Jothi Ramaswamy"/><br /><sub><b>Jothi Ramaswamy</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/35a8d9ffd03f05e79a2c6ce6206a56f2?d=identicon&s=100?v=4?s=80" width="80px;" alt="Batur Arslan"/><br /><sub><b>Batur Arslan</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/bd53d146aa888548c8db4da02bf81e7a?d=identicon&s=100?v=4?s=80" width="80px;" alt="Curren Iyer"/><br /><sub><b>Curren Iyer</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/8d8410338458e08bd5e4b96f58e1c217?d=identicon&s=100?v=4?s=80" width="80px;" alt="Edward Jin"/><br /><sub><b>Edward Jin</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/f5d58ba6aa9b00189d4c018d370e8f43?d=identicon&s=100?v=4?s=80" width="80px;" alt="yanjingl"/><br /><sub><b>yanjingl</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/a5a47df988ab1720dd706062e523ca32?d=identicon&s=100?v=4?s=80" width="80px;" alt="a-saraf"/><br /><sub><b>a-saraf</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/c2dc311aa8122d5f5f061e1db14682b1?d=identicon&s=100?v=4?s=80" width="80px;" alt="songhan"/><br /><sub><b>songhan</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/4814aad67982ab07a69006a1ce9d2a72?d=identicon&s=100?v=4?s=80" width="80px;" alt="jvijay"/><br /><sub><b>jvijay</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harvard-edge/cs249r_book/graphs/contributors"><img src="https://www.gravatar.com/avatar/43b1feff77c8a95fd581774fb8ec891f?d=identicon&s=100?v=4?s=80" width="80px;" alt="Zishen"/><br /><sub><b>Zishen</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/BunningsWarehouseOfficial"><img src="https://avatars.githubusercontent.com/u/49220945?v=4?v=4?s=80" width="80px;" alt="Kristian Radoš"/><br /><sub><b>Kristian Radoš</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/minhdang26403"><img src="https://avatars.githubusercontent.com/u/86156224?v=4?v=4?s=80" width="80px;" alt="Dang Truong"/><br /><sub><b>Dang Truong</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/pipme"><img src="https://avatars.githubusercontent.com/pipme?v=4?s=80" width="80px;" alt="pipme"/><br /><sub><b>pipme</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/paolo-estavillo"><img src="https://avatars.githubusercontent.com/u/95209078?v=4?v=4?s=80" width="80px;" alt="Paolo Estavillo"/><br /><sub><b>Paolo Estavillo</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Pratham-ja"><img src="https://avatars.githubusercontent.com/u/114498234?v=4?v=4?s=80" width="80px;" alt="Pratham Chaudhary"/><br /><sub><b>Pratham Chaudhary</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/arulk"><img src="https://avatars.githubusercontent.com/u/616070?v=4?v=4?s=80" width="80px;" alt="Arul Kumaravel"/><br /><sub><b>Arul Kumaravel</b></sub></a><br />🪲</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/bl00dny"><img src="https://avatars.githubusercontent.com/u/106136390?v=4?v=4?s=80" width="80px;" alt="STG"/><br /><sub><b>STG</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/xizhuomengcontin"><img src="https://avatars.githubusercontent.com/u/319346922?v=4?v=4?s=80" width="80px;" alt="Xizhuo"/><br /><sub><b>Xizhuo</b></sub></a><br />🧠</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Ben-Home"><img src="https://avatars.githubusercontent.com/u/238533482?v=4?v=4?s=80" width="80px;" alt="CorpusIQ"/><br /><sub><b>CorpusIQ</b></sub></a><br />🧠</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/vivaan1304"><img src="https://avatars.githubusercontent.com/u/25113132?v=4?v=4?s=80" width="80px;" alt="Vivaan Gupta"/><br /><sub><b>Vivaan Gupta</b></sub></a><br />🧑‍💻</td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

**Recognize a contributor:** Comment on any issue or PR:
```text
@all-contributors please add @username for doc, review, translation, or design
```

---

## License

Binder is licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** (CC BY-NC-SA 4.0); see [LICENSE](LICENSE). The textbook it builds is published by MIT Press under CC BY-NC-ND 4.0; see [LICENSE.md](../LICENSE.md).
