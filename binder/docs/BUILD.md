# 🛠 How to Build the Book Locally

Welcome! 👋 If you’re here, you’re probably trying to **build the Machine Learning Systems book locally** on your own machine.

This guide will walk you through **how to get set up manually**, especially if you're not using GitHub Actions or Docker. We'll cover what tools you need, why you need them, and how to test everything is working.

## 🚀 Quick Start (Recommended)

For most users, the easiest way is using our **Book Binder CLI**:

```bash
# First time setup
./binder/binder setup

# System health check
./binder/binder doctor

# Quick chapter preview (HTML with live reload)
./binder/binder preview vol1/01_introduction

# Build single chapter or full volume
./binder/binder build html 01_introduction --vol1             # Single chapter (HTML)
./binder/binder build html 01_introduction,02_system_paradigms --vol1  # Multiple chapters (HTML)
./binder/binder build html --vol1                             # Volume I website (or --vol2, --vol3, --vol4, --all)
./binder/binder build pdf --vol1                              # Volume I PDF
./binder/binder build epub --vol1                             # Volume I EPUB

# Get help
./binder/binder --help                                        # Also -h or help
```

The `binder` tool automatically handles all dependencies, configuration, and build processes for you!

---

## 🔧 Manual Setup (Advanced)

## 📚 What Are We Trying to Build?

This project is written using [**Quarto**](https://quarto.org), which lets us render:

- A website (HTML version of the book)
- A typeset PDF (for printable reading)

By default, Quarto can build the HTML version pretty easily. But **building the PDF version** is a bit trickier — it requires LaTeX, Inkscape, and a few other tools to properly render graphics and fonts.

---

## ✅ What You'll Need (And Why)

| Tool | Why It's Needed | Version |
|------|------------------|---------|
| **Quarto** | Converts `.qmd` sources into HTML, PDF, and EPUB | Latest stable release |
| **Python** | Required for Book Binder CLI and build/check scripts | 3.10+ |
| **Python packages** | Dependencies (see `binder/tools/dependencies/requirements.txt`) | See below |
| **R** | Some chapters include R code chunks and R-based plots | 4.0+ |
| **R packages** | Supporting packages (defined in `binder/tools/dependencies/install_packages.R`) | Latest |
| **TinyTeX + TeX Live** | Needed for LaTeX → PDF rendering | Latest |
| **Inkscape** | Converts `.svg` diagrams into `.pdf` (especially TikZ) | 1.0+ |
| **Ghostscript** | Compresses large PDF files | Latest |
| **Java (JRE 8+)** | Optional locally; required for W3C `epubcheck` validation | 8+ |
| **System libraries** | Fonts and rendering support (Linux systems) | Various |

Don't worry — this guide walks through installing all of them step by step. For CI-identical Linux/Windows Docker images with everything pre-installed, see [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md).

### Python Dependencies

Core dependencies live in `binder/tools/dependencies/requirements.txt` (referenced by root `requirements.txt`) and `pyproject.toml`. Key packages include:

- **Quarto & Jupyter:** `jupyterlab-quarto`, `jupyter`, `pypandoc`, `attrs`
- **CLI & config:** `rich`, `pyyaml`, `jsonschema`, `pydantic`, `linkml`, `linkml-runtime`
- **Data & figures:** `numpy`, `pandas`, `matplotlib`, `scipy`, `Pillow`, `pint`
- **PDF layout & inspection:** `pdfplumber`, `pypdf`, `pypdfium2`, `pymupdf`
- **Bibliography, formatting & checks:** `bibtexparser`, `betterbib`, `black`, `pre-commit`, `epubcheck`

For the complete pinned list used in containers, see `binder/tools/dependencies/requirements.lock.txt`.

---

## 🐧 Setting Things Up on **Linux**

### 1. 🔧 Install Quarto

Quarto is what drives the entire build process.

```sh
# Latest stable release, as listed in Quarto's release feed
QUARTO_VERSION=$(curl -fsSL https://quarto.org/docs/download/_download.json | jq -r '.version')
wget "https://github.com/quarto-dev/quarto-cli/releases/download/v${QUARTO_VERSION}/quarto-${QUARTO_VERSION}-linux-amd64.deb"
sudo dpkg -i "quarto-${QUARTO_VERSION}-linux-amd64.deb"
```

Test it with:

```sh
quarto --version
```

---

### 2. 📊 Install R

If you're using Ubuntu or Debian:

```sh
sudo apt-get update
sudo apt-get install -y r-base
```

Test R:

```sh
R --version
```

---

### 3. 📦 Install Required R Packages

Once R is installed, open it by typing `R`, then run:

```r
install.packages("remotes")
source("binder/tools/dependencies/install_packages.R")
```

This installs everything the book needs to render code, plots, etc. The R package dependencies are centrally managed in `binder/tools/dependencies/install_packages.R` and `binder/tools/dependencies/required_r_packages.R`.

---

### 4. ✒️ Install TinyTeX (LaTeX Distribution)

TinyTeX is a lightweight version of TeX Live, which Quarto uses to generate PDFs.

```sh
quarto install tinytex
```

Then add it to your shell:

```sh
echo 'export PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH' >> ~/.bashrc
source ~/.bashrc
```

---

### 5. 🧰 Install Additional TeX Live Packages (for diagrams, fonts, etc.)

These give us broader LaTeX support:

```sh
sudo apt-get install -y texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra \
  texlive-pictures texlive-luatex
```

---

### 6. 🖼️ Install Inkscape

This is needed to convert `.svg` images into `.pdf` (especially for TikZ diagrams).

```sh
sudo add-apt-repository ppa:inkscape.dev/stable -y
sudo apt-get update
sudo apt-get install -y inkscape
```

Test with:

```sh
inkscape --version
```

---

### 7. 📉 Install Ghostscript (for compressing the final PDF)

```sh
sudo apt-get install -y ghostscript
```

---

### 8. 🐍 Install Python 3.10+ and Dependencies

```sh
sudo apt-get install -y python3 python3-pip python3-venv
```

Test with:

```sh
python3 --version    # Should be 3.10 or higher
pip3 --version
```

### 9. 📦 Install Python Dependencies

Install all build and validation dependencies into a virtual environment (recommended):

```sh
# Option 1: Using a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Option 2: Direct install in an active Python environment
pip install -r requirements.txt
```

**What gets installed:**
- Book Binder CLI and validation dependencies
- Jupyter and Quarto integration packages
- Scientific computing and figure libraries (`numpy`, `pandas`, `matplotlib`, `pint`)
- Pre-commit hooks and EPUB/BibTeX tooling

The root `requirements.txt` forwards to `binder/tools/dependencies/requirements.txt`.

---

### 10. 🧪 Test That It All Works

Once you've installed everything, run the health check:

```sh
./binder/binder doctor
```

This will verify:
- ✅ Quarto installation
- ✅ Python and dependencies
- ✅ R and required packages
- ✅ LaTeX and TinyTeX
- ✅ Inkscape and Ghostscript
- ✅ Configuration files
- ✅ Build directory structure

If everything passes, you're ready to build the book!

---

## 🧱 How to Build the Book

Navigate to the root folder of the project:

```sh
cd path/to/MLSysBook
```

### 🚀 **Multi-Volume Configuration System (Volumes I–IV)**

The four-volume book (`books/vol1`–`books/vol4`, 71 chapters) uses format-specific configs under `books/config/`:

- **`books/config/_quarto-html-vol{1..4}.yml`** → Interactive website (clean navigation, TikZ→SVG, cross-references)
- **`books/config/_quarto-pdf-vol{1..4}.yml`** → Academic PDF (full citations, LuaLaTeX rendering, book structure)
- **`books/config/_quarto-epub-vol{1..4}.yml`** → EPUB (e-reader format, reflowable content)

Quarto reads `books/_quarto.yml`, so each build copies the chosen config there and generates `books/index.qmd` from the volume's canonical source. For Volume IV, edit `books/vol4/index.qmd` for the HTML homepage and `books/vol4/frontmatter/about.qmd` for the PDF/EPUB preface. The HTML site renders that preface separately; PDF/EPUB include it once through the generated index. Volumes I–III retain `books/index-volN.qmd`. Both root build files are generated and gitignored. Binder and Linux/Windows CI use the same entry-point generator, so **no manual file management is needed.**

---

### 🔹 **Build Commands (Book Binder CLI)**

The **recommended way** to build the book is using the Book Binder CLI:

#### Build Complete Book
```sh
./binder/binder build                  # Complete website (HTML)
./binder/binder build pdf              # Complete book (PDF)
./binder/binder build epub             # Complete e-book (EPUB)
```

#### Build a Volume
```sh
./binder/binder build pdf --vol1                        # Volume I (PDF)
./binder/binder build html --vol3                       # Volume III (HTML)
./binder/binder build pdf --vol4                        # Volume IV (PDF)
./binder/binder build html --all                        # All four volumes, one after another
./binder/binder build html,pdf --all --parallel 4       # All volumes and formats in parallel worktrees
```

#### Build Specific Chapter(s)
```sh
./binder/binder build html 01_introduction --vol1                 # Single chapter (HTML)
./binder/binder build html 01_introduction,02_system_paradigms --vol1  # Several chapters in one build
./binder/binder build pdf 08_training --vol1 --skip-validate      # Single chapter (PDF, selective build)
./binder/binder build pdf --vol1 --each-chapter --parallel 4      # Every chapter on its own, four at a time
```

Builds in one checkout run one at a time; `--parallel` gives each build its own
git worktree. See [Parallel builds](BINDER.md#parallel-builds) and
[Debugging a failing build](BINDER.md#debugging-a-failing-build).

#### Preview Mode (Live Reload)
```sh
./binder/binder preview                        # Preview complete Volume I
./binder/binder preview vol1/01_introduction   # Preview a single chapter with live reload
```

#### Management Commands
```sh
./binder/binder clean                  # Clean build artifacts and stale worktrees
./binder/binder status                 # Show current status
./binder/binder list --vol1            # List chapters (--vol1 through --vol4)
./binder/binder doctor                 # Run comprehensive health check
./binder/binder --help                 # Show all commands (also -h or help)
```

**Output Locations:**
- **Volume builds:** `books/_build/<format>-<volume>/` (for example `books/_build/pdf-vol1/`)
- **Chapter builds:** `books/_build/<format>-<volume>/chapters/<chapter>/`
- **Parallel runs:** `books/_build/parallel/<run-id>/<job>/`

---

### 🔹 **Advanced: Direct Quarto Commands**

If you need direct control without the Binder CLI:

#### Website (HTML) version:
```sh
cd books
cp config/_quarto-html-vol1.yml _quarto.yml
cp index-vol1.qmd index.qmd
quarto render --to html
```

#### PDF version:
```sh
cd books
cp config/_quarto-pdf-vol1.yml _quarto.yml
cp index-vol1.qmd index.qmd
quarto render --to=titlepage-pdf
```

#### EPUB version:
```sh
cd books
cp config/_quarto-epub-vol1.yml _quarto.yml
cp index-vol1.qmd index.qmd
quarto render --to epub
```

**Important:** The Binder CLI is strongly recommended as it:
- ✅ Handles configuration switching automatically
- ✅ Manages build artifacts and cleanup
- ✅ Provides progress indicators
- ✅ Validates system health
- ✅ Supports selective chapter builds and parallel builds in separate worktrees

---

## 🪟 Setup on **Windows**

### Prerequisites
- Windows 10 or later
- Administrator access for some installations

### 1. Install Quarto
Download and install from [quarto.org](https://quarto.org/docs/download/)

### 2. Install Python 3.10+
Download from [python.org](https://www.python.org/downloads/) or use Windows Store.

**Important:** Check "Add Python to PATH" during installation.

### 3. Install R
Download from [CRAN](https://cran.r-project.org/)

### 4. Install R Packages
Open R and run:
```r
install.packages("remotes")
source("binder/tools/dependencies/install_packages.R")
```

### 5. Install TinyTeX
From R console:
```r
install.packages("tinytex")
tinytex::install_tinytex()
```

### 6. Install Inkscape, Ghostscript (Using Chocolatey)
Open PowerShell (as Administrator):
```powershell
# Install Chocolatey if not already installed
Set-ExecutionPolicy Bypass -Scope Process -Force
[System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072
iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))

# Install tools
choco install inkscape ghostscript -y
```

### 7. Install Python Dependencies
Open Command Prompt or PowerShell in the project directory:
```powershell
# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 8. Test Everything Works
Run the health check from the repository root:
```powershell
python binder/binder doctor
```

Or test building:
```powershell
python binder/binder build html 01_introduction --vol1
python binder/binder build pdf --vol1
```

---

## 💡 Troubleshooting Tips

### Common Installation Issues

**Quarto not found?**
```sh
# Verify installation
quarto --version

# Check PATH (Linux/macOS)
echo $PATH | grep quarto

# Reinstall if needed
# Linux: sudo dpkg -i quarto-*.deb
# macOS: brew install --cask quarto
# Windows: Download from quarto.org
```

**Python version issues?**
```sh
# Check Python version (must be 3.10+)
python --version
python3 --version
```

**Dependencies not installing?**
```sh
# Upgrade pip first
pip install --upgrade pip setuptools wheel

# Try with verbose output
pip install -r requirements.txt -v

# If SSL errors occur
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

### Build Issues

**PDF build fails?**
- Verify LaTeX is installed: `pdflatex --version`
- Verify Inkscape is installed: `inkscape --version`
- Check TinyTeX path: `tinytex::tinytex_root()` in R
- Try rebuilding from scratch:
  ```sh
  ./binder/binder clean
  ./binder/binder build pdf
  ```

**Chapter not found?**
```sh
# List all available chapters for a volume (--vol1 through --vol4)
./binder/binder list --vol1

# Pass format, chapter name or unique partial stem, and volume flag
./binder/binder build html 01_introduction --vol1   # ✓ exact chapter stem
./binder/binder build html intro --vol1             # ✓ unique partial match
```

**Build artifacts detected?**
```sh
# Clean all build artifacts
./binder/binder clean

# Check status
./binder/binder status

# Run health check
./binder/binder doctor
```

**Configuration issues?**
```sh
# Check which config is active (the first line names its source)
head -1 books/_quarto.yml

# Regenerate it from a config file:
./binder/binder switch html
```

### System-Specific Issues

**macOS: Inkscape not in PATH?**
```sh
# Add Inkscape to PATH
echo 'export PATH="/Applications/Inkscape.app/Contents/MacOS:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

**Linux: Missing system libraries?**
```sh
# Install common missing libraries
sudo apt-get install -y libcairo2-dev libharfbuzz-dev libfribidi-dev \
  libfreetype6-dev libpng-dev libtiff5-dev libjpeg-dev
```

**Windows: Permission errors?**
```powershell
# Run PowerShell as Administrator
# Disable execution policy temporarily
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

### Getting Help

If you're still having issues:

1. **Run the health check**: `./binder/binder doctor`
2. **Check the logs**: Look for detailed error messages
3. **Consult documentation**:
   - [BINDER.md](BINDER.md) - Binder CLI reference
   - [ARCHITECTURE.md](ARCHITECTURE.md) - Binder architecture and internals
   - [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md) - Pre-built Linux and Windows Docker containers
4. **Ask for help**:
   - GitHub Discussions: https://github.com/harvard-edge/cs249r_book/discussions
   - GitHub Issues: https://github.com/harvard-edge/cs249r_book/issues

---

## 📦 Toolchain & Dependency Layout

```text
.
├── pyproject.toml                       # Python project configuration
├── requirements.txt                     # Points to binder/tools/dependencies/requirements.txt
└── binder/
    ├── binder                           # CLI launcher (./binder/binder)
    ├── cli/                             # Modular CLI package (main.py, core/, commands/, checks/, layout/, data/)
    ├── docker/                          # Linux and Windows container builds
    └── tools/
        └── dependencies/
            ├── requirements.txt         # Book toolchain Python dependencies
            ├── requirements.lock.txt    # Pinned container Python dependencies
            ├── install_packages.R       # R dependency installer
            ├── required_r_packages.R    # R package list
            └── tl_packages              # TeX Live package list
```

See [binder/tools/dependencies/README.md](../tools/dependencies/README.md) for dependency manifest details and [ARCHITECTURE.md](ARCHITECTURE.md) for Binder's module boundaries (including why `binder/requirements.txt` belongs to `mybinder.org` / TinyTorch rather than the book build).

---

## 🎉 That's It!

Once everything is set up, you'll be able to:

### Development Workflow
- 🚀 **Preview changes locally** with live reload: `./binder/binder preview vol1/01_introduction`
- 🔨 **Build individual chapters** for fast iteration: `./binder/binder build html 01_introduction --vol1`
- 📚 **Build complete volumes** in multiple formats: `./binder/binder build html --vol1`, `./binder/binder build pdf --vol1`, `./binder/binder build epub --vol1` (or `--vol2`–`--vol4`, `--all`)
- 🔍 **Validate your setup** anytime: `./binder/binder doctor`
- 🧹 **Clean up artifacts**: `./binder/binder clean`

### Contributing
- 📝 **Make edits** to chapter content in `books/vol1/` through `books/vol4/`
- ✅ **Test locally** before committing
- 🤝 **Follow best practices** with pre-commit hooks (`./binder/binder setup`)

### Next Steps
1. Read [BINDER.md](BINDER.md) for the complete CLI reference
2. Read [ARCHITECTURE.md](ARCHITECTURE.md) for Binder internals, check scopes, caching, and profiling
3. Review [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines
4. Join discussions at [GitHub Discussions](https://github.com/harvard-edge/cs249r_book/discussions)

---

## 📖 Additional Resources

### Documentation
- **[BINDER.md](BINDER.md)** - Complete Book Binder CLI reference
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Binder module layout, check architecture, and caching
- **[CONTAINER_BUILDS.md](CONTAINER_BUILDS.md)** - Pre-built Linux and Windows Docker containers
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Contribution guidelines
- **[`book-publish-live.yml`](../../.github/workflows/book-publish-live.yml)** - Publishing workflow definition

### Community
- **[GitHub Discussions](https://github.com/harvard-edge/cs249r_book/discussions)** - Ask questions and share knowledge
- **[GitHub Issues](https://github.com/harvard-edge/cs249r_book/issues)** - Report bugs and request features
- **[MLSysBook.ai](https://mlsysbook.ai)** - Main website and learning platform

### Tools and Scripts
The `binder/tools/scripts/` directory contains supporting automation:
- **`audit/`** - Citation-claim audit packet workflow documentation
- **`content/`** - Content and formatting helpers
- **`maintenance/`** - Baseline regeneration helpers (`regen_captions_baseline.py`, supports `--dry-run`)
- **`publish/`** - Release and media-deployment helpers (`extract_figures.py`, `fetch_audio_overviews.py`)
- **`structure/`** - Volume bibliography and structure generators (`build_volume_bib.py`, `gen_structure.py`)
- **`utilities/`** - Pipe-table alignment utility (`prettify_pipe_tables.py`)

CI workflow and GHCR container cleanup helpers live under [`scripts/infra/`](../../scripts/infra/README.md).
See [binder/tools/scripts/README.md](../tools/scripts/README.md) or run `./binder/binder --help` to see all available commands.

---

## 🙏 Contributing

We welcome contributions! The easiest way to get started:

1. **Fork and clone** the repository
2. **Set up your environment**: `./binder/binder setup`
3. **Make your changes** to content or code
4. **Test locally**: `./binder/binder preview <chapter>`
5. **Submit a pull request**

For detailed contribution guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

**Project**: Machine Learning Systems - Principles and Practices
**Website**: https://mlsysbook.ai
