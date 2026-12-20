# Containerized Build System

## Overview

This document describes the containerized build system for MLSysBook that significantly reduces build times from 45 minutes to 5-10 minutes for Linux builds.

## Architecture

### Container Strategy
- **Linux builds**: Use pre-built Ubuntu 24.04 container (`binder/docker/linux/Dockerfile`) with all dependencies
- **Windows builds**: Use pre-built Windows Server 2022 container (`binder/docker/windows/Dockerfile`) with all dependencies
- **Container registry**: GitHub Container Registry (ghcr.io)

### Performance Benefits
```
Current Linux Build (45 minutes):
├── Install system packages (5-10 min)
├── Install TeX Live (15-20 min)
├── Install R packages (5-10 min)
├── Install Python packages (2-5 min)
├── Install Quarto (1-2 min)
└── Build content (5-10 min)

Containerized Linux Build (5-10 minutes):
├── Pull container (30 seconds)
├── Checkout code (30 seconds)
└── Build content (5-10 min)
```

## Files

### Core Files
- `binder/docker/linux/Dockerfile` - Linux build container definition
- `binder/docker/linux/README.md` - Linux container documentation
- `binder/docker/linux/.dockerignore` - Linux build exclusions
- `binder/docker/windows/Dockerfile` - Windows build container definition
- `binder/docker/windows/README.md` - Windows container documentation
- `binder/docker/windows/.dockerignore` - Windows build exclusions

### Container Lifecycle
1. **Build**: Weekly automatic rebuilds + manual triggers
   - Linux container: Sunday 12am
   - Windows container: Sunday 2am
2. **Storage**: GitHub Container Registry (ghcr.io)
3. **Usage**: Pulled fresh for each build job
4. **Cleanup**: GitHub manages old images automatically

## Usage

### Registry Paths
- **Linux Registry**: `ghcr.io/harvard-edge/cs249r_book/quarto-linux`
- **Windows Registry**: `ghcr.io/harvard-edge/cs249r_book/quarto-windows`

### Manual Builds
You can build the containers locally using these commands:
- **Linux**:
  ```bash
  docker build -f binder/docker/linux/Dockerfile -t mlsysbook-linux .
  ```
- **Windows**:
  ```powershell
  docker build -f binder/docker/windows/Dockerfile -t mlsysbook-windows .
  ```

### Manual Build Test
```bash
# Test containerized build (build_target: vol1, vol2, vol3, vol4, or all)
gh workflow run book-build-container.yml \
  --field build_linux=true \
  --field build_windows=false \
  --field build_html=true \
  --field build_pdf=false \
  --field build_epub=false \
  --field build_target=vol1 \
  --field target=dev
```

### Container Information
- **Linux Registry**: `ghcr.io/harvard-edge/cs249r_book/quarto-linux`
- **Windows Registry**: `ghcr.io/harvard-edge/cs249r_book/quarto-windows`
- **Tags**: `latest`, `main`, `dev`, branch-specific tags
- **Linux Size**: ~2-3GB (includes TeX Live, R, Python packages)
- **Windows Size**: ~4-5GB (includes Windows Server Core + dependencies)

## Workflow Integration

### Current Workflows
- `book-build-container.yml` - Containerized book build matrix
- `infra-container-linux.yml` - Linux container image management
- `infra-container-windows.yml` - Windows container image management

### Migration Status
1. **✅ Phase 1**: Containerized builds tested and validated
2. **✅ Phase 2**: Performance significantly improved (45min → 5-10min)
3. **✅ Phase 3**: Container workflow is the only build method

## Container Contents

### Pre-installed Dependencies

#### Linux Container
- **System**: Ubuntu 24.04 (`FROM ubuntu:24.04` in `binder/docker/linux/Dockerfile`) with required rendering and font libraries
- **TeX Live**: Installed via `binder/docker/linux/install-texlive-base.sh`, `binder/docker/linux/install-tl-collections.sh`, and `binder/tools/dependencies/tl_packages`
- **R**: R-base with packages installed via `binder/tools/dependencies/install_packages.R` and verified by `binder/docker/linux/verify_r_packages.R`
- **Python**: Python 3.12 (system Python + `/opt/venv` venv from `binder/tools/dependencies/requirements.lock.txt`)
- **Quarto**: Latest stable release, resolved at build time
- **Tools**: Inkscape, Ghostscript, Poppler (`poppler-utils`), fonts

#### Windows Container
- **System**: Windows Server 2022 LTSC (`mcr.microsoft.com/windows/server:ltsc2022` in `binder/docker/windows/Dockerfile`)
- **TeX Live**: TeX Live installed via `binder/docker/windows/install_texlive.ps1` and `binder/tools/dependencies/tl_packages`
- **R**: R 4.5.2 with packages installed via `binder/tools/dependencies/install_packages.R` and verified by `binder/docker/windows/verify_r_packages.R`
- **Python**: Python 3.13.1 with packages from `binder/tools/dependencies/requirements.lock.txt`
- **Quarto**: Latest stable release, resolved at build time (via Scoop)
- **Tools**: Inkscape, Ghostscript, Poppler, Chocolatey/Scoop package managers

### Environment Variables (Linux Container)
```bash
VIRTUAL_ENV=/opt/venv
R_LIBS_USER=/usr/local/lib/R/library
QUARTO_LOG_LEVEL=INFO
PYTHONIOENCODING=utf-8
LANG=en_US.UTF-8
LC_ALL=en_US.UTF-8
```

## Troubleshooting

### Container Build Issues
1. Check container build logs in Actions (`.github/workflows/infra-container-linux.yml` or `.github/workflows/infra-container-windows.yml`)
2. Verify dependency files under `binder/tools/dependencies/` are up to date
3. Test locally from the repo root with `docker build -f binder/docker/linux/Dockerfile -t mlsysbook-linux .`

### Build Issues
1. Check if container exists: `ghcr.io/harvard-edge/cs249r_book/quarto-linux:latest`
2. Verify container has all dependencies
3. Review container preflight/toolchain logs first

### Performance Issues
1. Monitor container pull times
2. Check disk space in container
3. Verify memory allocation

## Future Enhancements

### Potential Improvements
1. **Multi-stage builds** for smaller images
2. **Layer optimization** for faster pulls
3. **Parallel builds** for multiple formats

### Monitoring
- Container build frequency
- Build time improvements
- Error rates vs traditional builds
- Resource usage optimization

## Recovery Plan

If issues arise:
1. Rebuild and republish the container image
2. Fix preflight failures before render starts
3. Re-run the container workflow
4. Investigate dependency drift in Dockerfiles

## Security

### Container Security
- Uses official Ubuntu base image
- Minimal attack surface
- Regular base image updates
- GitHub security scanning enabled

### Access Control
- Container registry access via GitHub Actions
- No external dependencies
- All builds run in isolated containers

### Building the Containers

To build the containers, use the standard `docker build` command:

```bash
# For Linux
docker build -f binder/docker/linux/Dockerfile -t mlsysbook-linux .

# For Windows
docker build -f binder/docker/windows/Dockerfile -t mlsysbook-windows .
```
