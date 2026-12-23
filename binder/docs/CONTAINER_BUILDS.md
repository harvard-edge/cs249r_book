# Containerized Build System

This document is the single source of truth for MLSysBook's Linux and Windows
Quarto build containers: workflow triggers, GHCR registry paths, schedules,
installed toolchains, and local build commands.

For platform-specific Dockerfile details and build phases, see:

- [`binder/docker/README.md`](../docker/README.md) — container directory index
- [`binder/docker/linux/README.md`](../docker/linux/README.md) — Ubuntu 24.04 image (Phases 0–12)
- [`binder/docker/windows/README.md`](../docker/windows/README.md) — Windows Server 2022 LTSC image (Phases 0–15)
- [`binder/tools/dependencies/README.md`](../tools/dependencies/README.md) — shared Python, R, and TeX Live manifests

## Overview

Pre-built container images bundle Quarto, TeX Live, R, Python, Inkscape,
Ghostscript, Poppler, Graphviz, and `rsvg-convert` so CI book builds pull a
ready toolchain from GitHub Container Registry (`ghcr.io`) instead of
reinstalling TeX Live and CRAN packages on every run.

## Registry Paths, Tags, and Approximate Sizes

| Platform | Dockerfile | GHCR Image | Default Tags | Approximate Size |
|---|---|---|---|---|
| **Linux (Ubuntu 24.04)** | `binder/docker/linux/Dockerfile` | `ghcr.io/harvard-edge/cs249r_book/quarto-linux` | `latest` (plus workflow/branch tags) | ~2–3 GB compressed; larger unpacked locally |
| **Windows (Server 2022 LTSC)** | `binder/docker/windows/Dockerfile` | `ghcr.io/harvard-edge/cs249r_book/quarto-windows` | `latest` (plus workflow/branch tags) | ~4–6 GB compressed in GHCR; ~8–12 GB unpacked locally (Windows Server LTSC base + full toolchain) |

> **Size note:** Reported sizes vary between compressed registry layers and
> unpacked local container storage, especially on Windows Server 2022 LTSC.

## Workflows, Triggers, and Schedules

| Workflow | Role | Triggers |
|---|---|---|
| [`infra-container-linux.yml`](../../.github/workflows/infra-container-linux.yml) | Build and push `quarto-linux` (Buildx with layer caching) | Weekly Sunday `00:00` UTC (`0 0 * * 0`); `push` to `dev` on `binder/tools/dependencies/**`, `binder/docker/linux/**`, or the workflow file; `workflow_dispatch`; `workflow_call` |
| [`infra-container-windows.yml`](../../.github/workflows/infra-container-windows.yml) | Build and push `quarto-windows` (native Docker) | Weekly Sunday `02:00` UTC (`0 2 * * 0`); `push` to `dev` on `binder/tools/dependencies/**`, `binder/docker/windows/**`, or the workflow file; `workflow_dispatch`; `workflow_call` |
| [`book-build-container.yml`](../../.github/workflows/book-build-container.yml) | Reusable matrix build (HTML, PDF, EPUB across volumes and Linux/Windows) | `workflow_call` (from `book-validate-dev.yml` and `book-publish-live.yml`); `workflow_dispatch` |

## Container Contents

### Linux Container (`binder/docker/linux/Dockerfile`)

- **Base**: Ubuntu 24.04 (`ubuntu:24.04`), `en_US.UTF-8` locale, `WORKDIR /workspace`
- **Python**: Ubuntu system Python 3.12 with `/opt/venv` virtual environment installed from pinned `binder/tools/dependencies/requirements.lock.txt`
- **R**: R 4.5 from CRAN (`noble-cran40`); CRAN packages installed via `binder/tools/dependencies/install_packages.R` into `/usr/local/lib/R/library` and verified by `binder/tools/dependencies/verify_r_packages.R`
- **TeX Live**: Installed via `binder/docker/linux/install-texlive-base.sh` (`ARG TEXLIVE_INSTALLER_REVISION=7`), `binder/docker/linux/install-tl-collections.sh`, and `binder/tools/dependencies/tl_packages`
- **Quarto**: Latest stable release resolved from `quarto.org/docs/download/_download.json` (SHA-256 checksum verified; optional `ARG QUARTO_VERSION=`)
- **Graphics & PDF tools**: Inkscape (`ppa:inkscape.dev/stable`), Ghostscript, Poppler (`poppler-utils`), Graphviz, `librsvg2-bin` (`rsvg-convert`), DejaVu/FreeFont/Liberation fonts

Environment variables set in the Linux image:

```bash
VIRTUAL_ENV=/opt/venv
R_LIBS_USER=/usr/local/lib/R/library
QUARTO_LOG_LEVEL=INFO
PYTHONIOENCODING=utf-8
LANG=en_US.UTF-8
LC_ALL=en_US.UTF-8
```

### Windows Container (`binder/docker/windows/Dockerfile`)

- **Base**: Windows Server 2022 LTSC (`mcr.microsoft.com/windows/server:ltsc2022`), `WORKDIR C:/workspace`
- **Shell & package managers**: PowerShell 7.4.1 (ZIP install), Chocolatey (for `vcredist-all` and fallback), Scoop (`main`, `extras`, `r-bucket`)
- **Python**: Unpinned Scoop Python (`scoop install main/python`, with `python3.exe` alias) installing `binder/tools/dependencies/requirements.txt` (not `requirements.lock.txt`, because the lockfile is compiled for Linux x86_64 / Python 3.12)
- **R**: R 4.5.2 (`scoop install main/r@4.5.2`) with packages installed into `C:/r-lib` via `binder/tools/dependencies/install_packages.R` and verified by `binder/tools/dependencies/verify_r_packages.R`
- **TeX Live**: Installed via `binder/docker/windows/install_texlive.ps1` (`ARG TEXLIVE_VERSION=latest`, `scheme-basic` + `binder/tools/dependencies/tl_packages`)
- **Quarto**: Latest stable release via Scoop (`r-bucket/quarto`; honors optional `ARG QUARTO_VERSION=`)
- **Graphics & PDF tools**: Ghostscript, Poppler (`pdftotext`), Inkscape, Graphviz (`dot`), and `rsvg-convert` (Scoop, with Chocolatey fallback for `rsvg-convert`)

## Building and Testing Locally

Always run `docker build` from the **repository root** so `COPY binder/tools/dependencies/...` paths resolve identically to CI:

```bash
# Linux container
docker build -f binder/docker/linux/Dockerfile -t mlsysbook-linux .

# Windows container (on a Windows host configured for Windows containers)
docker build -f binder/docker/windows/Dockerfile -t mlsysbook-windows .
```

Trigger a container image rebuild or containerized book build via GitHub CLI:

```bash
# Rebuild Linux or Windows image on GitHub Actions
gh workflow run infra-container-linux.yml
gh workflow run infra-container-windows.yml

# Test containerized book build (build_target: vol1, vol2, vol3, vol4, or all)
gh workflow run book-build-container.yml \
  --field build_linux=true \
  --field build_windows=false \
  --field build_html=true \
  --field build_pdf=false \
  --field build_epub=false \
  --field build_target=vol1 \
  --field target=dev
```

## Troubleshooting and Recovery

1. **Container build failure**: Inspect the failed phase in Actions (`infra-container-linux.yml` or `infra-container-windows.yml`), confirm manifests under `binder/tools/dependencies/` are current, and reproduce locally from the repository root with `docker build`.
2. **Book build failure inside a container**: Verify the pulled image tag (`ghcr.io/harvard-edge/cs249r_book/quarto-linux:latest` or `quarto-windows:latest`), review container preflight logs, and trigger a fresh image rebuild (`force_rebuild=true`, optionally `no_cache=true`) if upstream packages or mirrors drifted.
3. **TeX Live annual CTAN rollover (Linux)**: Bump `ARG TEXLIVE_INSTALLER_REVISION` in `binder/docker/linux/Dockerfile` so Buildx invalidates the cached base installer layer.
