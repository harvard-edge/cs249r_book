# MLSysBook Quarto Build Container
# Based on Ubuntu 24.04 (Python 3.12) with all dependencies pre-installed
# This container eliminates the 30-45 minute setup time for Linux builds
# RUN uses /bin/sh: inside double quotes, $$ is the shell PID, so $${VAR} and backticks, not $().

FROM ubuntu:24.04

# === PATH CONFIGURATION ===
# Paths are hardcoded since they're stable and ARG scope causes issues in multi-layer builds

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV R_LIBS_USER=/usr/local/lib/R/library
ENV QUARTO_LOG_LEVEL=INFO
ENV PYTHONIOENCODING=utf-8
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
# Prepend TeX; keep a full system PATH (BuildKit can expand $PATH in RUN to nothing).
# /opt/venv holds the Python packages: Ubuntu 24.04 marks its system Python as
# externally managed (PEP 668), so pip installs go into a venv placed first on PATH.
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:/usr/local/texlive/bin/x86_64-linux:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# === PHASE 0: COPY DEPENDENCY FILES EARLY (for better cache efficiency) ===
# Copy dependency files early for better cache efficiency
COPY binder/tools/dependencies/requirements.lock.txt /tmp/requirements.txt
COPY binder/tools/dependencies/install_packages.R /tmp/install_packages.R
COPY binder/tools/dependencies/required_r_packages.R /tmp/required_r_packages.R
COPY binder/tools/dependencies/tl_packages /tmp/tl_packages
COPY binder/tools/dependencies/verify_r_packages.R /tmp/verify_r_packages.R
COPY binder/docker/linux/install-texlive-base.sh /opt/install-texlive-base.sh
COPY binder/docker/linux/install-tl-collections.sh /opt/install-tl-collections.sh

# Note: Python packages are installed later in Phase 10

# Early cleanup
RUN rm -rf /var/lib/apt/lists/* && \
    apt-get clean

# === PHASE 1: LOCALE CONFIGURATION ===
RUN echo "🚀 === STARTING LOCALE CONFIGURATION ===" && \
    echo "🔍 Checking system readiness..." && \
    if [ -f /etc/os-release ]; then \
        echo "✅ OS release file found"; \
        cat /etc/os-release | grep PRETTY_NAME; \
    else \
        echo "❌ OS release file not found"; \
        exit 1; \
    fi && \
    echo "📦 Installing locales package..." && \
    apt-get update && apt-get install -y locales && \
    echo "📦 Locales package installed" && \
    echo "🔧 Generating en_US.UTF-8 locale..." && \
    locale-gen en_US.UTF-8 && \
    echo "📄 Locale generated" && \
    echo "🔧 Updating system locale..." && \
    update-locale LANG=en_US.UTF-8 && \
    echo "🔧 System locale updated" && \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ Locale configuration complete"

# === PHASE 2: SYSTEM DEPENDENCIES ===
RUN echo "🚀 === STARTING SYSTEM DEPENDENCIES INSTALLATION ===" && \
    echo "⏰ Estimated time: 2-3 minutes" && \
    echo "🔄 Updating package lists..." && \
    apt-get update && \
    \
    echo "📦 Installing core system packages (fonts, Cairo, RSVG, XML, image libs, build tools)..." && \
    apt-get install -y \
    fonts-dejavu \
    fonts-freefont-ttf \
    gdk-pixbuf2.0-bin \
    graphviz \
    libcairo2 \
    libfontconfig1 \
    libfontconfig1-dev \
    libfreetype6 \
    libfreetype6-dev \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libpangoft2-1.0-0 \
    libxml2-dev \
    libcurl4-openssl-dev \
    libjpeg-dev \
    libtiff-dev \
    libpng-dev \
    libharfbuzz-dev \
    libfribidi-dev \
    librsvg2-dev \
    librsvg2-bin \
    libgdal-dev \
    libudunits2-dev \
    wget \
    curl \
    git \
    cmake \
    poppler-utils \
    pkg-config && \
    echo "📦 All system packages installed successfully" && \
    \
    echo "🔍 Verifying critical packages..." && \
    if command -v wget >/dev/null 2>&1; then \
        echo "📦 wget available"; \
    else \
        echo "❌ wget not found"; \
        exit 1; \
    fi && \
    if command -v curl >/dev/null 2>&1; then \
        echo "📦 curl available"; \
    else \
        echo "❌ curl not found"; \
        exit 1; \
    fi && \
    if command -v git >/dev/null 2>&1; then \
        echo "📦 git available"; \
    else \
        echo "❌ git not found"; \
        exit 1; \
    fi && \
    if command -v rsvg-convert >/dev/null 2>&1; then \
        echo "📦 rsvg-convert available"; \
    else \
        echo "❌ rsvg-convert not found"; \
        exit 1; \
    fi && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ === SYSTEM DEPENDENCIES COMPLETE ==="

# === PHASE 3: INKSCAPE INSTALLATION ===
RUN echo "🚀 === STARTING INKSCAPE INSTALLATION ===" && \
    echo "⏰ Estimated time: 1-2 minutes" && \
    echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries && \
    echo "🔄 Adding Inkscape PPA repository..." && \
    apt-get update && \
    echo "📦 Installing software-properties-common..." && \
    apt-get install -y software-properties-common && \
    echo "📦 software-properties-common installed" && \
    echo "🔧 Adding Inkscape PPA..." && \
    add-apt-repository ppa:inkscape.dev/stable -y && \
    echo "📦 Inkscape PPA added" && \
    \
    echo "📦 Installing Inkscape..." && \
    apt-get update && \
    apt-get install -y inkscape && \
    echo "📦 Inkscape installed" && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ === INKSCAPE INSTALLATION COMPLETE ==="

# Install font dependencies (note: fonts-freefont-ttf already installed above)
RUN echo "🚀 === STARTING FONT INSTALLATION ===" && \
    echo "📦 Installing additional fonts..." && \
    apt-get update && apt-get install -y \
    fonts-liberation \
    fontconfig && \
    echo "📦 Fonts installed" && \
    echo "🔧 Updating font cache..." && \
    fc-cache -fv && \
    echo "📄 Font cache updated" && \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ Font installation complete"

# Test Inkscape SVG to PDF conversion (same as your workflow)
RUN echo "🚀 === STARTING INKSCAPE TEST ===" && \
    echo "📋 Creating test SVG file..." && \
    echo '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><circle cx="50" cy="50" r="40" fill="red"/></svg>' > test.svg && \
    echo "📄 Test SVG created" && \
    echo "🔄 Converting SVG to PDF..." && \
    inkscape --export-type=pdf --export-filename=test.pdf test.svg && \
    echo "📦 Conversion completed" && \
    if [ -f test.pdf ]; then \
        echo "✅ Inkscape SVG to PDF conversion successful!"; \
        echo "📊 PDF file details:"; \
        ls -lh test.pdf; \
    else \
        echo "❌ Inkscape SVG to PDF conversion failed."; \
        exit 1; \
    fi && \
    echo "🧹 Cleaning up test files..." && \
    rm -f test.svg test.pdf && \
    echo "✅ Inkscape test complete"

# === PHASE 4: GHOSTSCRIPT INSTALLATION ===
RUN echo "🚀 === STARTING GHOSTSCRIPT INSTALLATION ===" && \
    echo "⏰ Estimated time: 30 seconds" && \
    echo "📦 Installing Ghostscript..." && \
    apt-get update && apt-get install -y ghostscript && \
    echo "📦 Ghostscript installed" && \
    echo "📊 Ghostscript version:" && \
    gs --version && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ === GHOSTSCRIPT INSTALLATION COMPLETE ==="

# === PHASE 5: TEX LIVE INSTALLATION ===
# Step 5.1: Install TeX Live prerequisites
RUN echo "🚀 === STARTING TEX LIVE INSTALLATION ===" && \
    echo "⏰ Estimated time: 8-12 minutes (largest phase)" && \
    echo "📊 Free disk space before: `df -h / | tail -1 | awk '{print $$4}'`" && \
    \
    echo "📦 Installing TeX Live prerequisites..." && \
    echo "📋 Prerequisites:" && \
    echo "  - perl" && \
    echo "  - wget" && \
    echo "  - xzdec" && \
    apt-get update && apt-get install -y \
    perl \
    wget \
    xzdec && \
    echo "📦 Prerequisites installed" && \
    \
    echo "🔍 Verifying prerequisites..." && \
    if command -v perl >/dev/null 2>&1; then \
        echo "📦 perl available"; \
    else \
        echo "❌ perl not found"; \
        exit 1; \
    fi && \
    if command -v wget >/dev/null 2>&1; then \
        echo "📦 wget available"; \
    else \
        echo "❌ wget not found"; \
        exit 1; \
    fi && \
    if command -v xzdec >/dev/null 2>&1; then \
        echo "📦 xzdec available"; \
    else \
        echo "❌ xzdec not found"; \
        exit 1; \
    fi && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    echo "✅ TeX Live prerequisites installed"

# Step 5.2+5.3: install-tl download + base install in ONE layer.
# GHA buildx cache can otherwise reuse an old "download only" layer (TL year N) while
# a later layer passes -repository for year N+1 — install-tl fails in seconds.
# Bump TEXLIVE_INSTALLER_REVISION when the annual CTAN rollover requires a fresh
# install-tl-unx.tar.gz for this image.
# install-tl -repository must point at a base URL whose tlpdb is at .../tlpkg/texlive.tlpdb.
# As of 2026-06, mirror.ctan.org serves install-tl-2026* and the current tlnet repository.
# TeX base install is a separate POSIX script (avoids long RUN + buildx $/() handling on /bin/sh).
ARG TEXLIVE_INSTALLER_REVISION=7
RUN chmod 0755 /opt/install-texlive-base.sh && /opt/install-texlive-base.sh ${TEXLIVE_INSTALLER_REVISION}

# Step 5.4: Configure TeX Live PATH
RUN echo "🔧 Setting up TeX Live PATH..." && \
    echo 'export PATH="/usr/local/texlive/bin/x86_64-linux:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$$PATH"' >> /etc/bash.bashrc && \
    export PATH="/usr/local/texlive/bin/x86_64-linux:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" && \
    echo "🔧 TeX Live PATH configured" && \
    \
    echo "📍 Checking if tlmgr is available..." && \
    if command -v tlmgr >/dev/null 2>&1; then \
        echo "📦 tlmgr available"; \
        tlmgr --version; \
    else \
        echo "❌ tlmgr not found or not working"; \
        exit 1; \
    fi && \
    echo "✅ TeX Live PATH and tlmgr verified"

# Step 5.5: Install TeX Live collection packages (POSIX script; long RUN + $$ breaks dash on CI)
RUN chmod 0755 /opt/install-tl-collections.sh && /opt/install-tl-collections.sh

# Step 5.6: TeX Live cleanup and completion
RUN echo "🧹 Cleaning up TeX Live installer..." && \
    rm -rf /tmp/install-tl-* /tmp/texlive.profile /tmp/install-tl-unx.tar.gz && \
    echo "✅ === TEX LIVE INSTALLATION COMPLETE ===" && \
    echo "📊 Free disk space after: `df -h / | tail -1 | awk '{print $$4}'`" && \
    echo "📊 TeX Live disk usage: `du -sh /usr/local/texlive 2>/dev/null || echo 'N/A'`"

# Verify TeX Live installation (with error handling)
RUN echo "🔄 Verifying TeX Live installation..." && \
    export PATH="/usr/local/texlive/bin/x86_64-linux:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" && \
    echo "📍 PATH: $${PATH}" && \
    echo "📍 Checking TeX Live directory:" && \
    ls -la /usr/local/texlive/ || echo "❌ TeX Live directory not found" && \
    ls -la /usr/local/texlive/bin/ || echo "❌ TeX Live bin directory not found" && \
    if [ -f /usr/local/texlive/bin/x86_64-linux/lualatex ]; then \
        echo "✅ lualatex found"; \
        /usr/local/texlive/bin/x86_64-linux/lualatex --version; \
    else \
        echo "❌ lualatex not found, checking for alternative locations"; \
        find /usr/local/texlive -name "lualatex" -type f 2>/dev/null || echo "No lualatex found anywhere"; \
    fi && \
    echo "✅ TeX Live verification complete (allowing partial failures)"

# === PHASE 6: R INSTALLATION (R 4.5 from CRAN) ===
RUN echo "🚀 === STARTING R INSTALLATION ===" && \
    echo "⏰ Estimated time: 1-2 minutes" && \
    echo "📦 Adding CRAN repository for R 4.5..." && \
    apt-get update && apt-get install -y --no-install-recommends software-properties-common dirmngr && \
    wget -qO- https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc | tee -a /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc > /dev/null && \
    add-apt-repository "deb https://cloud.r-project.org/bin/linux/ubuntu noble-cran40/" && \
    apt-get update && \
    \
    echo "📦 Installing R and development packages..." && \
    echo "📋 R packages (system) + build deps for CRAN (e.g. R package fs → libuv1-dev):" && \
    echo "  - r-base" && \
    echo "  - r-base-dev" && \
    echo "  - r-recommended" && \
    echo "  - libuv1-dev" && \
    apt-get install -y --no-install-recommends \
    r-base \
    r-base-dev \
    r-recommended \
    libuv1-dev && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to install R packages"; \
        exit 1; \
    fi && \
    echo "📦 R packages installed" && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    \
    echo "📊 R version: `R --version 2>&1 | head -1`" && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to verify R installation"; \
        exit 1; \
    fi && \
    echo "✅ === R INSTALLATION COMPLETE ==="

# R may omit R_LIBS_USER from .libPaths() if the directory is missing, so install and verify
# can disagree on where packages were written. Create it before any Rscript package step.
RUN mkdir -p $R_LIBS_USER

# Fail fast: CRAN source build of rmarkdown deps (e.g. fs) needs libuv (libuv1-dev) + cmake.
# See e12d7dc4a8; log 24964853614: fs "Package libuv was not found in the pkg-config search path".
RUN echo "🔎 Pre-flight: R build toolchain (cmake, pkg-config, libuv)…" && \
    test -d "$R_LIBS_USER" || { echo "❌ R_LIBS_USER dir missing: $R_LIBS_USER"; exit 1; } && \
    command -v cmake >/dev/null 2>&1 || { echo "❌ cmake not in PATH (required for R package fs, needed by rmarkdown/tidyverse)"; exit 1; } && \
    command -v pkg-config >/dev/null 2>&1 || { echo "❌ pkg-config not in PATH"; exit 1; } && \
    pkg-config --print-errors --exists libuv || { echo "❌ libuv not found (install libuv1-dev for R package fs)"; exit 1; } && \
    echo "✅ Pre-flight OK"

# === PHASE 7: R PACKAGE INSTALLATION ===
RUN echo "🚀 === STARTING R PACKAGE INSTALLATION ===" && \
    echo "⏰ Cold build: this step compiles many CRAN packages; expect 20–60+ min (cache shortens reruns)" && \
    echo "Running R setup script with the following files:" && \
    echo "  - /tmp/install_packages.R (from binder/tools/dependencies/install_packages.R)" && \
    echo "  - /tmp/required_r_packages.R (from binder/tools/dependencies/required_r_packages.R)" && \
    echo "  - /tmp/verify_r_packages.R (from binder/tools/dependencies/verify_r_packages.R)" && \
    \
    echo "📦 Installing R packages..." && \
    Rscript /tmp/install_packages.R && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to install R packages"; \
        exit 1; \
    fi && \
    echo "✅ R packages installed successfully" && \
    \
    echo "🔍 Verifying R packages..." && \
    Rscript /tmp/verify_r_packages.R && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to verify R packages"; \
        exit 1; \
    fi && \
    echo "✅ R packages verified successfully" && \
    \
    echo "🧹 Cleaning up R installation files..." && \
    rm -f /tmp/install_packages.R /tmp/required_r_packages.R /tmp/verify_r_packages.R && \
    echo "✅ === R PACKAGE INSTALLATION COMPLETE ==="

# === PHASE 8: PYTHON INSTALLATION ===
RUN echo "🚀 === STARTING PYTHON INSTALLATION ===" && \
    echo "⏰ Estimated time: 1 minute" && \
    echo "📦 Installing Python 3 and development packages..." && \
    echo "📋 Python packages:" && \
    echo "  - python3" && \
    echo "  - python3-pip" && \
    echo "  - python3-dev" && \
    echo "  - python3-venv" && \
    apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to install Python packages"; \
        exit 1; \
    fi && \
    echo "📦 Python packages installed" && \
    \
    echo "🔧 Creating the venv at /opt/venv..." && \
    /usr/bin/python3 -m venv /opt/venv && \
    test -x /opt/venv/bin/pip3 && \
    \
    echo "🧹 Cleaning package cache..." && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean && \
    \
    echo "📊 Python version: `python3 --version 2>&1`" && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to verify Python installation"; \
        exit 1; \
    fi && \
    echo "📊 Pip version: `pip3 --version 2>&1`" && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to verify pip installation"; \
        exit 1; \
    fi && \
    echo "✅ === PYTHON INSTALLATION COMPLETE ==="

# === PHASE 9: QUARTO INSTALLATION ===
# Installs the latest stable Quarto as published in quarto.org's release feed,
# the same feed quarto-actions/setup reads for `version: release`. The
# container workflow resolves the version first and passes it in, so the
# cached layer is reused until Quarto ships a new stable release. A local
# `docker build` without the argument still gets the latest stable release.
ARG QUARTO_VERSION=
RUN set -eu && \
    echo "🚀 === STARTING QUARTO INSTALLATION ===" && \
    wget -q -O /tmp/quarto-release.json https://quarto.org/docs/download/_download.json && \
    release=$(python3 -c 'import json; d = json.load(open("/tmp/quarto-release.json")); a = [x for x in d["assets"] if x["name"].endswith("linux-amd64.deb")][0]; print(d["version"], a["download_url"], a["checksum"])') && \
    set -- $release && latest="$1" && url="$2" && sha256="$3" && \
    if [ -n "${QUARTO_VERSION:-}" ] && [ "${QUARTO_VERSION:-}" != "${latest}" ]; then \
        echo "⚠️ Workflow resolved Quarto ${QUARTO_VERSION}, but the feed now lists ${latest}; installing ${latest}"; \
    fi && \
    echo "📦 Downloading Quarto ${latest} (latest stable)..." && \
    wget -q -O /tmp/quarto.deb "${url}" && \
    echo "${sha256}  /tmp/quarto.deb" | sha256sum -c - && \
    dpkg -i /tmp/quarto.deb && \
    rm /tmp/quarto.deb /tmp/quarto-release.json && \
    installed=$(quarto --version) && \
    if [ "${installed}" != "${latest}" ]; then \
        echo "❌ quarto --version reports ${installed}, expected ${latest}"; \
        exit 1; \
    fi && \
    echo "✅ === QUARTO ${installed} INSTALLATION COMPLETE ==="

# === PHASE 10: PYTHON PACKAGES ===
RUN echo "🚀 === STARTING PYTHON PACKAGE INSTALLATION ===" && \
    echo "⏰ Estimated time: 1-2 minutes" && \
    echo "🔄 Upgrading pip..." && \
    pip3 install --upgrade pip && \
    \
    echo "📊 Analyzing requirements.txt..." && \
    package_count=`grep -v '^#' /tmp/requirements.txt | grep -v '^$' | wc -l` && \
    echo "📦 Found $${package_count} Python packages to install" && \
    \
    echo "🔄 Installing Python packages with space optimization..." && \
    pip3 install --no-cache-dir -r /tmp/requirements.txt && \
    if [ $$? -ne 0 ]; then \
        echo "❌ Failed to install Python packages"; \
        exit 1; \
    fi && \
    \
    echo "🧹 Cleaning Python installation caches..." && \
    pip3 cache purge && \
    find /usr /opt/venv -name "*.pyc" -delete && \
    { find /usr /opt/venv -name "__pycache__" -type d -exec rm -rf {} + || true; } && \
    \
    echo "📊 Installed Python packages:" && \
    pip3 list | head -10 && \
    echo "📊 Total packages: `pip3 list | wc -l`" && \
    echo "✅ === PYTHON PACKAGES COMPLETE ==="

# R CRAN packages: Phase 7 only (install_packages.R + verify_r_packages.R; /tmp copies removed after verify).

# === PHASE 11: COMPREHENSIVE CLEANUP ===
RUN echo "🚀 === STARTING COMPREHENSIVE CLEANUP ===" && \
    echo "📊 Disk space before cleanup: `df -h / | tail -1 | awk '{print $$4}'`" && \
    echo "🧹 Removing temporary files..." && \
    rm -rf /tmp/* && \
    rm -rf /var/tmp/* && \
    \
    echo "🧹 Cleaning package caches..." && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    rm -rf /var/cache/apt/* && \
    \
    echo "🧹 Cleaning Python caches..." && \
    find /usr /opt/venv -name "*.pyc" -delete && \
    { find /usr /opt/venv -name "__pycache__" -type d -exec rm -rf {} + || true; } && \
    { pip3 cache purge || true; } && \
    \
    echo "🧹 Cleaning R temporary files..." && \
    rm -rf /tmp/Rtmp* || true && \
    rm -rf /var/lib/R/site-library/*/help || true && \
    \
    echo "🧹 Cleaning TeX Live caches and docs..." && \
    rm -rf /usr/local/texlive/*/texmf-var/luatex-cache/* || true && \
    rm -rf /usr/local/texlive/*/texmf-var/web2c/* || true && \
    \
    echo "🧹 Removing unnecessary system files..." && \
    rm -rf /usr/share/doc/* && \
    rm -rf /usr/share/man/* && \
    rm -rf /usr/share/info/* && \
    rm -rf /var/log/* && \
    echo "✅ === COMPREHENSIVE CLEANUP COMPLETE ===" && \
    echo "📊 Final disk space: `df -h / | tail -1 | awk '{print $$4}'`"

# Set working directory
WORKDIR /workspace

# === PHASE 12: FINAL VERIFICATION ===
RUN echo "🚀 === STARTING FINAL VERIFICATION ===" && \
    echo "📊 Checking Quarto..." && \
    if command -v quarto >/dev/null 2>&1; then \
        quarto --version && \
        echo "✅ Quarto verified"; \
    else \
        echo "❌ Quarto not found in PATH"; \
        echo "📍 Checking for quarto in common locations:"; \
        find /usr -name "quarto" -type f 2>/dev/null || echo "No quarto found"; \
        exit 1; \
    fi && \
    echo "📊 Checking Python..." && \
    if command -v python3 >/dev/null 2>&1; then \
        python3 --version && \
        echo "✅ Python verified"; \
    else \
        echo "❌ Python3 not found"; \
        exit 1; \
    fi && \
    echo "📊 Checking R..." && \
    if command -v R >/dev/null 2>&1; then \
        R --version && \
        echo "✅ R verified"; \
    else \
        echo "❌ R not found"; \
        exit 1; \
    fi && \
    echo "📊 Checking LaTeX..." && \
    if command -v lualatex >/dev/null 2>&1; then \
        lualatex --version && \
        echo "✅ LaTeX verified"; \
    else \
        echo "❌ lualatex not found"; \
        echo "📍 Checking for lualatex in TeX Live:"; \
        find /usr/local/texlive -name "lualatex" -type f 2>/dev/null || echo "No lualatex found"; \
        exit 1; \
    fi && \
    echo "✅ Final verification complete"

# Health check
RUN echo "✅ Container build completed successfully" && \
    echo "📊 Quarto version: `quarto --version 2>&1`" && \
    echo "📊 Python version: `python3 --version 2>&1`" && \
    echo "📊 R version: `R --version 2>&1 | head -1`" && \
    echo "📊 TeX Live: `lualatex --version 2>&1 | head -1`"
