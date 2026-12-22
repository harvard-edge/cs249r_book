# Linux Quarto Build Container (`binder/docker/linux/`)

Ubuntu 24.04 build container definition for MLSysBook.

For GHCR registry paths, workflow triggers, weekly schedules, and `gh workflow run` examples, see [`binder/docs/CONTAINER_BUILDS.md`](../../docs/CONTAINER_BUILDS.md).

## Files

```text
binder/docker/linux/
├── Dockerfile                  # Ubuntu 24.04 container definition (Phases 0–12)
├── README.md                   # This file
├── install-texlive-base.sh     # TeX Live base installer (CTAN tlnet)
├── install-tl-collections.sh   # TeX Live collection and tl_packages installer
└── verify_r_packages.R         # Post-install R package verification
```

All shared dependency manifests (`requirements.lock.txt`, `install_packages.R`, `required_r_packages.R`, `tl_packages`) live in [`binder/tools/dependencies/`](../../tools/dependencies/README.md).

## Build Phases (`Dockerfile`)

- **Phase 0 — Copy dependency manifests**: Copies `requirements.lock.txt`, R scripts, `tl_packages`, and TeX Live installer scripts into `/tmp` and `/opt` early for Buildx cache efficiency.
- **Phase 1 — Locale configuration**: Installs `locales` and generates `en_US.UTF-8`.
- **Phase 2 — System dependencies**: Installs Cairo, Pango, `librsvg2-bin` (`rsvg-convert`), Graphviz, Poppler (`poppler-utils`), image/XML/curl/GDAL libraries, fonts (`fonts-dejavu`, `fonts-freefont-ttf`), CMake, and Git.
- **Phase 3 — Inkscape and fonts**: Installs Inkscape from `ppa:inkscape.dev/stable`, adds `fonts-liberation` and `fontconfig`, and runs an Inkscape SVG-to-PDF smoke test.
- **Phase 4 — Ghostscript**: Installs `ghostscript` and checks `gs --version`.
- **Phase 5 — TeX Live**: Installs `perl`/`wget`/`xzdec`, runs `install-texlive-base.sh` (`ARG TEXLIVE_INSTALLER_REVISION=7`), configures `/usr/local/texlive/bin/x86_64-linux` on `PATH`, runs `install-tl-collections.sh` over `tl_packages`, cleans installer files, and verifies `lualatex`.
- **Phase 6 — R installation**: Adds the CRAN `noble-cran40` repository, installs R 4.5 (`r-base`, `r-base-dev`, `r-recommended`, `libuv1-dev`), creates `$R_LIBS_USER`, and verifies the R build toolchain (`cmake`, `pkg-config`, `libuv`).
- **Phase 7 — R packages**: Runs `install_packages.R`, verifies installed libraries with `verify_r_packages.R`, and removes temporary R scripts.
- **Phase 8 — Python installation**: Installs Ubuntu Python 3.12 (`python3`, `python3-pip`, `python3-dev`, `python3-venv`) and creates `/opt/venv`.
- **Phase 9 — Quarto installation**: Resolves the latest stable Quarto `.deb` from `quarto.org/docs/download/_download.json` (honoring optional `ARG QUARTO_VERSION=`), verifies its SHA-256 checksum, installs it, and checks `quarto --version`.
- **Phase 10 — Python packages**: Upgrades `pip` inside `/opt/venv`, installs pinned dependencies from `binder/tools/dependencies/requirements.lock.txt`, and purges pip/bytecode caches.
- **Phase 11 — Comprehensive cleanup**: Removes `/tmp/*`, apt/pip/R/TeX caches, and system docs/man pages.
- **Phase 12 — Final verification**: Sets `WORKDIR /workspace` and verifies `quarto`, `python3`, `R`, and `lualatex` in `PATH`.

## Local Build and Smoke Test

Run from the **repository root** (so `COPY binder/tools/dependencies/...` resolves identically to [`.github/workflows/infra-container-linux.yml`](../../../.github/workflows/infra-container-linux.yml)):

```bash
docker build -f binder/docker/linux/Dockerfile -t mlsysbook-linux .
docker run --rm mlsysbook-linux sh -c "quarto --version && python3 --version && R --version | head -1 && lualatex --version | head -1"
```
