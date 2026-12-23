# Book Toolchain Dependencies

This directory holds the canonical Python, R, and TeX Live dependency manifests for building and validating MLSysBook locally and in Docker containers.

> **Note (`mybinder.org` / TinyTorch):** Do not confuse these files with `binder/requirements.txt`, which exists for `repo2docker` (`mybinder.org`) to launch TinyTorch student notebooks. Book toolchain dependencies belong here.

## Files

| File | Role |
|------|------|
| `requirements.txt` | Top-level Python dependencies for building, formatting, and checking the book (referenced by root `requirements.txt` via `-r binder/tools/dependencies/requirements.txt`). |
| `requirements.lock.txt` | Fully pinned Python lockfile (compiled for Linux x86_64 / Python 3.12) used by CI validation and the Linux build container (refreshed via `.github/workflows/infra-deps-resolve.yml`). |
| `install_packages.R` | Installs the R packages required by Quarto chapters with R code chunks. |
| `required_r_packages.R` | Canonical list of required R packages consumed by `install_packages.R` and `verify_r_packages.R`. |
| `verify_r_packages.R` | Fails if a package in that list is not installed. Both container images run it. |
| `tl_packages` | Canonical list of TeX Live packages installed in Linux (`binder/docker/linux/install-tl-collections.sh`) and Windows (`binder/docker/windows/install_texlive.ps1`) containers. |

## Usage

### Local Development (Python)

From the repository root (inside a virtual environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Or directly:
pip install -r binder/tools/dependencies/requirements.txt
```

For reproducible container-equivalent versions:

```bash
pip install -r binder/tools/dependencies/requirements.lock.txt
```

### Local Development (R)

From the repository root in an R session:

```r
install.packages("remotes")
source("binder/tools/dependencies/install_packages.R")
```

### Container Builds

`binder/docker/linux/Dockerfile` copies and installs `requirements.lock.txt` (pinned for Linux x86_64 / Python 3.12), whereas `binder/docker/windows/Dockerfile` copies and installs `requirements.txt` (because the lockfile is compiled for Linux x86_64 / Python 3.12). Both Dockerfiles copy `install_packages.R`, `required_r_packages.R`, `verify_r_packages.R`, and `tl_packages` from this directory during image builds. See [`binder/docs/CONTAINER_BUILDS.md`](../../docs/CONTAINER_BUILDS.md) for container details.
