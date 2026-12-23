# Windows Quarto Build Container (`binder/docker/windows/`)

Windows Server 2022 LTSC build container definition for MLSysBook.

For GHCR registry paths, workflow triggers, weekly schedules, image size notes, and `gh workflow run` examples, see [`binder/docs/CONTAINER_BUILDS.md`](../../docs/CONTAINER_BUILDS.md).

## Files

```text
binder/docker/windows/
├── Dockerfile             # Windows Server 2022 LTSC container definition (Phases 0–15)
├── README.md              # This file
├── install_texlive.ps1    # Direct CTAN install-tl runner + tl_packages + cleanup
└── verify_r_packages.R    # Post-install R package verification
```

All shared dependency manifests (`requirements.txt`, `install_packages.R`, `required_r_packages.R`, `tl_packages`) live in [`binder/tools/dependencies/`](../../tools/dependencies/README.md).

## Key Toolchain Details

- **Base image**: `mcr.microsoft.com/windows/server:ltsc2022`
- **PowerShell**: 7.4.1 via container-safe ZIP install (`C:\Program Files\PowerShell\7\pwsh.exe`)
- **Quarto**: Latest stable release via Scoop (`r-bucket/quarto`; honors optional `ARG QUARTO_VERSION=`)
- **Python**: Unpinned Scoop Python (`scoop install main/python`, with `python3.exe` alias) installing `binder/tools/dependencies/requirements.txt` (not `requirements.lock.txt`, which is compiled for Linux x86_64 / Python 3.12)
- **R**: R 4.5.2 (`scoop install main/r@4.5.2`) + CRAN packages in `C:/r-lib`
- **TeX Live**: Installed via `install_texlive.ps1` (`ARG TEXLIVE_VERSION=latest`, `scheme-basic` + `tl_packages`, stable junction at `C:\texlive\bin\windows`)
- **Graphics & PDF tools**: Ghostscript, Poppler (`pdftotext`), Inkscape, Graphviz (`dot`), and `rsvg-convert` (Scoop, Chocolatey fallback for `rsvg-convert`)

## Build Phases (`Dockerfile`)

- **Phase 0 — Base setup**: Creates `C:\temp` and `C:\r-lib`; sets `R_LIBS_USER`, `QUARTO_LOG_LEVEL`, `PYTHONIOENCODING`, `LANG`, `LC_ALL`, and `TMP`/`TEMP`.
- **Phase 1 — PowerShell 7**: Downloads and extracts PowerShell 7.4.1 ZIP into `C:\Program Files\PowerShell\7`, adds it to `PATH`, and switches Docker `SHELL` to `pwsh.exe`.
- **Phase 2 — Chocolatey**: Installs Chocolatey and configures CI timeouts/progress settings.
- **Phase 3 — Copy dependency manifests**: Copies `requirements.txt`, R scripts, `tl_packages`, `verify_r_packages.R`, and `install_texlive.ps1` to `C:/temp/`.
- **Phase 4 — Scoop**: Installs Scoop, Git, `r-bucket`, and `extras`, and adds Scoop shims to `PATH`.
- **Phase 5 — Quarto**: Installs Quarto via Scoop (`r-bucket/quarto`, latest stable or `QUARTO_VERSION`).
- **Phase 6 — Ghostscript and Poppler**: Installs `main/ghostscript` and `main/poppler` (`pdftotext`) via Scoop.
- **Phase 7 — Inkscape, Graphviz, and `rsvg-convert`**: Installs SVG and diagram tools via Scoop (with Chocolatey fallback for `rsvg-convert`).
- **Phase 8 — Python**: Installs unpinned `main/python` via Scoop and creates a `python3.exe` alias.
- **Phase 9 — Python packages**: Installs dependencies from `binder/tools/dependencies/requirements.txt`.
- **Phase 10 — Visual C++ Redistributable**: Installs `vcredist-all` via Chocolatey (required for Quarto DLLs on Windows).
- **Phase 11 — R**: Installs `main/r@4.5.2` via Scoop.
- **Phase 12 — R packages**: Installs packages into `C:/r-lib` via `install_packages.R` and verifies them with `verify_r_packages.R`.
- **Phase 13 — TeX Live**: Runs `install_texlive.ps1` (trying three CTAN mirrors, installing `tl_packages`, removing TeX docs/sources) and verifies `lualatex`.
- **Phase 14 — Cleanup and environment setup**: Deletes temporary manifests and Scoop/Chocolatey/pip caches; sets `QUARTO_LOG_LEVEL=DEBUG`.
- **Phase 15 — Commit `PATH` metadata**: Writes the consolidated `PATH` via Docker `ENV` so runtime containers inherit every tool shim.
- **Final checks**: Sets `WORKDIR C:/workspace` and runs isolated verification steps for Quarto, Python, Python3, R, LaTeX (`lualatex`), Ghostscript, Inkscape, and `rsvg-convert`.

## Local Build and Smoke Test

Prerequisites: Windows host with Docker configured for Windows containers (allow 8+ GB RAM and 20+ GB free disk space; a cold build can take 1–2+ hours). Run from the **repository root** (same context as [`.github/workflows/infra-container-windows.yml`](../../../.github/workflows/infra-container-windows.yml)):

```powershell
docker build -f binder/docker/windows/Dockerfile -t mlsysbook-windows .
docker run --rm mlsysbook-windows pwsh -NoProfile -Command "quarto --version; python --version; Rscript --version; lualatex --version"
```
