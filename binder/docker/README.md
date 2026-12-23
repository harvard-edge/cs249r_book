# MLSysBook Build Containers (`binder/docker/`)

Docker container definitions used by CI to build HTML, PDF, and EPUB outputs for MLSysBook without reinstalling TeX Live, R, Python, and Quarto on every run.

## Contents

| Path | Description |
|---|---|
| [`linux/`](linux/README.md) | Ubuntu 24.04 image (`quarto-linux`), Python 3.12 + `/opt/venv` (`requirements.lock.txt`), R 4.5, TeX Live, Quarto, Inkscape, Ghostscript, Poppler, Graphviz |
| [`windows/`](windows/README.md) | Windows Server 2022 LTSC image (`quarto-windows`), Scoop Python (`requirements.txt`), R 4.5.2, TeX Live, Quarto, Inkscape, Ghostscript, Poppler, Graphviz |

## Related Documentation

- [`binder/docs/CONTAINER_BUILDS.md`](../docs/CONTAINER_BUILDS.md) — Single source of truth for GHCR registry paths, workflow triggers, weekly rebuild schedules, and local `docker build` / `gh workflow run` commands.
- [`binder/tools/dependencies/README.md`](../tools/dependencies/README.md) — Canonical Python (`requirements.txt`, `requirements.lock.txt`), R (`install_packages.R`, `required_r_packages.R`), and TeX Live (`tl_packages`) manifests consumed by both Dockerfiles.
