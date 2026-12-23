# escape=`
# MLSysBook Windows Quarto Build Container (Windows Server 2022)
# - PowerShell 7 via ZIP (no MSI)
# - Quarto: latest stable via Scoop (r-bucket); overridable via QUARTO_VERSION build arg
# - Python 3.13.1 + requirements
# - Ghostscript + Poppler + Inkscape (Scoop)
# - TeX Live (latest by default; overridable via TEXLIVE_VERSION build arg) + packages from tl_packages
# - R 4.5.2 + packages via install_packages.R
# - Verifications: versions, kpsewhich font files, TikZ smoke test

FROM mcr.microsoft.com/windows/server:ltsc2022
ARG TEXLIVE_VERSION=latest
ENV TEXLIVE_VERSION=${TEXLIVE_VERSION}

# Use Windows PowerShell initially
SHELL ["powershell.exe", "-NoLogo", "-ExecutionPolicy", "Bypass", "-Command"]

# === PATH CONFIGURATION ===
# Paths are hardcoded since they're stable and ARG scope causes issues in multi-layer builds

# ------------------------------------------------------------
# PHASE 0: Base dirs and env (same as quarto-build workflow)
# ------------------------------------------------------------
ENV R_LIBS_USER="C:/r-lib"
ENV QUARTO_LOG_LEVEL="INFO"
ENV PYTHONIOENCODING="utf-8"
ENV LANG="en_US.UTF-8"
ENV LC_ALL="en_US.UTF-8"
# Explicitly set TMP/TEMP so the TeX Live Perl installer always has a valid temp dir
ENV TMP="C:/temp"
ENV TEMP="C:/temp"

RUN Write-Host '=== STARTING BASE SETUP ===' ; `
    Write-Host 'Creating base directories...' ; `
    New-Item -ItemType Directory -Force -Path 'C:\temp' | Out-Null ; `
    Write-Host '📁 Created C:\temp' ; `
    New-Item -ItemType Directory -Force -Path 'C:\r-lib' | Out-Null ; `
    Write-Host '📁 Created C:\r-lib' ; `
    Write-Host 'Environment variables set:' ; `
    Write-Host "  R_LIBS_USER: $env:R_LIBS_USER" ; `
    Write-Host "  QUARTO_LOG_LEVEL: $env:QUARTO_LOG_LEVEL" ; `
    Write-Host "  PYTHONIOENCODING: $env:PYTHONIOENCODING" ; `
    Write-Host "  LANG: $env:LANG" ; `
    Write-Host "  LC_ALL: $env:LC_ALL" ; `
    Write-Host '✅ Base setup complete'

# ------------------------------------------------------------
# PHASE 1: PowerShell 7 (ZIP install, container-safe)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING POWERSHELL 7 INSTALLATION ===' ; `
    Write-Host 'Using ZIP install for container compatibility' ; `
    Write-Host 'Download URL: https://github.com/PowerShell/PowerShell/releases/download/v7.4.1/PowerShell-7.4.1-win-x64.zip' ; `
    $Url = 'https://github.com/PowerShell/PowerShell/releases/download/v7.4.1/PowerShell-7.4.1-win-x64.zip' ; `
    $Zip = 'C:\PowerShell-7.4.1.zip' ; `
    Write-Host "Downloading PowerShell 7 to: $Zip" ; `
    Invoke-WebRequest -Uri $Url -OutFile $Zip -UseBasicParsing ; `
    Write-Host '📥 Download completed' ; `
    Write-Host 'Creating PowerShell directory...' ; `
    New-Item -ItemType Directory -Force -Path 'C:\Program Files\PowerShell\7' | Out-Null ; `
    Write-Host '📁 Directory created' ; `
    Write-Host 'Extracting ZIP file...' ; `
    Expand-Archive -Path $Zip -DestinationPath 'C:\Program Files\PowerShell\7' -Force ; `
    Write-Host '📦 Extraction completed' ; `
    Write-Host 'Cleaning up ZIP file...' ; `
    Remove-Item $Zip -Force ; `
    Write-Host '🧹 Cleanup completed' ; `
    Write-Host 'Adding PowerShell to PATH...' ; `
    $mach = [Environment]::GetEnvironmentVariable('PATH','Machine') ; `
    Write-Host "Current PATH: $mach" ; `
    if ($mach -notmatch [regex]::Escape('C:\Program Files\PowerShell\7')) { `
      [Environment]::SetEnvironmentVariable('PATH', ('C:\Program Files\PowerShell\7;' + $mach), 'Machine') ; `
      Write-Host '🔗 PowerShell added to PATH' ; `
    } else { `
      Write-Host '⚠️ PowerShell already in PATH' ; `
    } ; `
    Write-Host 'Verifying PowerShell installation...' ; `
    & 'C:\Program Files\PowerShell\7\pwsh.exe' -NoLogo -Command '$PSVersionTable.PSVersion ; Write-Host ''PowerShell 7 installation verified ✅'''

# Switch to PowerShell 7 for subsequent layers
SHELL ["C:\\Program Files\\PowerShell\\7\\pwsh.exe", "-NoLogo", "-ExecutionPolicy", "Bypass", "-Command"]

# ------------------------------------------------------------
# PHASE 2: Chocolatey (package manager for Windows)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING CHOCOLATEY INSTALLATION ===' ; `
    Write-Host 'Installing Chocolatey package manager...' ; `
    Write-Host 'Setting TLS 1.2 for download...' ; `
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 ; `
    Write-Host '🔒 TLS 1.2 enabled' ; `
    Write-Host 'Downloading and executing Chocolatey install script...' ; `
    iex ((New-Object Net.WebClient).DownloadString('https://chocolatey.org/install.ps1')) ; `
    Write-Host '📦 Chocolatey install script executed' ; `
    Write-Host 'Verifying Chocolatey installation...' ; `
    choco --version ; `
    Write-Host '🔧 Configuring Chocolatey for CI stability...' ; `
    choco config set --name commandExecutionTimeoutSeconds --value 14400 ; `
    choco feature disable --name showDownloadProgress ; `
    Write-Host '✅ Chocolatey timeout/progress settings applied' ; `
    Write-Host '✅ Chocolatey installation complete'

# ------------------------------------------------------------
# PHASE 3: Copy dependency files (same as quarto-build workflow)
# ------------------------------------------------------------
COPY binder/tools/dependencies/requirements.txt C:/temp/requirements.txt
COPY binder/tools/dependencies/install_packages.R C:/temp/install_packages.R
# install_packages.R reads the package list from its own directory, so the
# list has to travel with it or every R install silently resolves to nothing.
COPY binder/tools/dependencies/required_r_packages.R C:/temp/required_r_packages.R
COPY binder/tools/dependencies/tl_packages C:/temp/tl_packages
COPY binder/tools/dependencies/verify_r_packages.R C:/temp/verify_r_packages.R
COPY binder/docker/windows/install_texlive.ps1 C:/temp/install_texlive.ps1
RUN Write-Host '✅ Dependency file copy complete'

# ------------------------------------------------------------
# PHASE 4: Install Scoop (Package manager setup)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING SCOOP INSTALLATION ===' ; `
    Write-Host 'Setting UTF-8 encoding...' ; `
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 ; `
    $OutputEncoding = [System.Text.Encoding]::UTF8 ; `
    Write-Host '🔤 UTF-8 encoding set' ; `
    Write-Host 'Setting execution policy...' ; `
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force ; `
    Write-Host '🔐 Execution policy set' ; `
    Write-Host 'Installing Scoop package manager...' ; `
    Invoke-WebRequest -useb get.scoop.sh -outfile 'install.ps1' ; `
    Write-Host '📥 Scoop install script downloaded' ; `
    & .\install.ps1 -RunAsAdmin ; `
    Write-Host '📦 Scoop installed' ; `
    Write-Host 'Adding Scoop shims to PATH...' ; `
    $scoopShims = Join-Path (Resolve-Path ~).Path 'scoop\shims' ; `
    Write-Host "Scoop shims path: $scoopShims" ; `
    $mach = [Environment]::GetEnvironmentVariable('PATH','Machine') ; `
    [Environment]::SetEnvironmentVariable('PATH', ($scoopShims + ';' + $mach), 'Machine') ; `
    Write-Host '🔗 Added Scoop shims to PATH' ; `
    Write-Host 'Installing Git (required for buckets)...' ; `
    scoop install git ; `
    Write-Host '📦 Git installed' ; `
    Write-Host 'Adding r-bucket...' ; `
    scoop bucket add r-bucket https://github.com/cderv/r-bucket.git ; `
    Write-Host '📦 r-bucket added' ; `
    Write-Host 'Adding extras bucket...' ; `
    scoop bucket add extras ; `
    Write-Host '📦 extras bucket added' ; `
    Write-Host '✅ Scoop installation completed!'

# ------------------------------------------------------------
# PHASE 5: Install the latest stable Quarto via r-bucket
# The container workflow passes QUARTO_VERSION, resolved from quarto.org's
# latest-stable feed, so the Linux and Windows images install the same
# release. Without the argument Scoop installs the newest r-bucket version.
# ------------------------------------------------------------
ARG QUARTO_VERSION=
RUN Write-Host '=== STARTING QUARTO INSTALLATION ===' ; `
    Write-Host 'Adding r-bucket for Quarto...' ; `
    scoop bucket add r-bucket https://github.com/cderv/r-bucket ; `
    if ($env:QUARTO_VERSION) { `
        Write-Host "📦 Installing Quarto $env:QUARTO_VERSION (latest stable)" ; `
        scoop install "r-bucket/quarto@$env:QUARTO_VERSION" ; `
    } else { `
        Write-Host '📦 Installing the newest Quarto in r-bucket' ; `
        scoop install r-bucket/quarto ; `
    } ; `
    if (-not (Get-Command quarto -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ Quarto install failed: executable not found in PATH' ; `
        exit 1 ; `
    } ; `
    $qv = quarto --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ Quarto install failed: version check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    if ($env:QUARTO_VERSION -and ($qv.Trim() -ne $env:QUARTO_VERSION)) { `
        Write-Host "❌ quarto --version reports $qv, expected $env:QUARTO_VERSION" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 Quarto installed: $qv" ; `
    Write-Host '✅ Quarto installation completed!'

# ------------------------------------------------------------
# PHASE 6: Install Ghostscript (required for PDF generation)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING GHOSTSCRIPT INSTALLATION ===' ; `
    Write-Host 'Installing Ghostscript via Scoop...' ; `
    scoop install main/ghostscript ; `
    $gsCmd = Get-Command gs -ErrorAction SilentlyContinue ; `
    if (-not $gsCmd) { `
        Write-Host '❌ Ghostscript install failed: gs shim not found in PATH' ; `
        exit 1 ; `
    } ; `
    Write-Host "Resolved Ghostscript: $($gsCmd.Source)" ; `
    Write-Host '📦 Ghostscript installed (runtime check deferred to final verification)' ; `
    Write-Host '✅ Ghostscript installation complete'

# Poppler supplies pdftotext, which the rendered-PDF verification step
# (./binder/binder check pdf --scope verify) requires. Linux gets it from poppler-utils.
RUN scoop install main/poppler ; `
    if (-not (Get-Command pdftotext -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ Poppler install failed: pdftotext shim not found in PATH' ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 Poppler installed: $((Get-Command pdftotext).Source)"

# ------------------------------------------------------------
# PHASE 7: Install Inkscape and rsvg-convert (required for SVG processing)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING INKSCAPE INSTALLATION ===' ; `
    Write-Host 'Installing Inkscape via Scoop...' ; `
    scoop install inkscape ; `
    if (-not (Get-Command inkscape -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ Inkscape install failed: executable not found in PATH' ; `
        exit 1 ; `
    } ; `
    $iv = inkscape --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ Inkscape install failed: version check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 Inkscape installed: $iv" ; `
    Write-Host '✅ Inkscape installation complete'

# Chapter concept-map generation uses Graphviz; Scoop provides dot through its shims.
RUN scoop install graphviz ; `
    if (-not (Get-Command dot -ErrorAction SilentlyContinue)) { exit 1 }

RUN Write-Host '=== STARTING RSVG-CONVERT INSTALLATION ===' ; `
    Write-Host 'Installing rsvg-convert via Scoop (required by Quarto for SVG-to-PDF)...' ; `
    scoop install rsvg-convert ; `
    if (-not (Get-Command rsvg-convert -ErrorAction SilentlyContinue)) { `
        Write-Host '⚠️ Scoop install failed or package unavailable from current buckets; trying Chocolatey...' ; `
        choco install rsvg-convert -y ; `
    } ; `
    if (-not (Get-Command rsvg-convert -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ rsvg-convert install failed via both Scoop and Chocolatey' ; `
        exit 1 ; `
    } ; `
    $rv = rsvg-convert --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ rsvg-convert install failed: version check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 rsvg-convert installed: $rv" ; `
    Write-Host '✅ rsvg-convert installation complete'

# ------------------------------------------------------------
# PHASE 8: Install Python (Medium complexity)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING PYTHON INSTALLATION ===' ; `
    Write-Host 'Installing Python via Scoop (same as quarto-build workflow)...' ; `
    Write-Host 'Installing Python from main bucket...' ; `
    scoop install main/python ; `
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ Python install failed: executable not found in PATH' ; `
        exit 1 ; `
    } ; `
    $pv = python --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ Python install failed: version check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    $pyExe = (python -c 'import sys; print(sys.executable)').Trim() ; `
    $pyDir = Split-Path $pyExe -Parent ; `
    $py3Exe = Join-Path $pyDir 'python3.exe' ; `
    if (-not (Test-Path $py3Exe)) { `
        Copy-Item $pyExe $py3Exe -Force ; `
    } ; `
    $pv3 = python3 --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ Python install failed: python3 alias check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 Python installed: $pv" ; `
    Write-Host "📦 Python3 alias verified: $pv3" ; `
    Write-Host '✅ Python installation complete'

# ------------------------------------------------------------
# PHASE 9: Install Python packages (Medium complexity)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING PYTHON PACKAGE INSTALLATION ===' ; `
    Write-Host 'Installing Python packages from requirements.txt (same as quarto-build workflow)...' ; `
    Write-Host 'Using bundled pip (skip upgrade to avoid WinError 3 shim lock)...' ; `
    Write-Host 'Installing packages from requirements.txt...' ; `
    Write-Host 'Requirements file contents:' ; `
    Get-Content C:/temp/requirements.txt | Write-Host ; `
    python -m pip install -r C:/temp/requirements.txt ; `
    Write-Host '✅ Python package installation complete'

# ------------------------------------------------------------
# PHASE 10: Install Visual C++ Redistributable (Required for Quarto DLLs)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING VISUAL C++ REDISTRIBUTABLE INSTALLATION ===' ; `
    Write-Host 'Installing Microsoft Visual C++ Redistributable...' ; `
    Write-Host 'This is required for Quarto DLL dependencies on Windows' ; `
    choco install vcredist-all -y ; `
    Write-Host '📦 Visual C++ Redistributable installed' ; `
    Write-Host '✅ Visual C++ Redistributable installation complete'

# ------------------------------------------------------------
# PHASE 11: Install R (Medium complexity)
# ------------------------------------------------------------
RUN Write-Host '=== STARTING R INSTALLATION ===' ; `
    Write-Host 'Installing R 4.5.2 via Scoop (main bucket)...' ; `
    scoop install main/r@4.5.2 ; `
    if (-not (Get-Command Rscript -ErrorAction SilentlyContinue)) { `
        Write-Host '❌ R install failed: Rscript not found in PATH' ; `
        exit 1 ; `
    } ; `
    $rv = Rscript --version ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host "❌ R install failed: version check exited $LASTEXITCODE" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 R installed: $rv" ; `
    Write-Host '✅ R installation complete'

# ------------------------------------------------------------
# PHASE 12: Install R packages (Medium complexity)
# ------------------------------------------------------------
RUN Write-Host '=== INSTALLING R PACKAGES ===' ; `
    Write-Host 'Installing R packages from install_packages.R (same as quarto-build workflow)...' ; `
    Write-Host 'Setting up R environment...' ; `
    Write-Host "R_LIBS_USER: $env:R_LIBS_USER" ; `
    Write-Host 'Installing R packages...' ; `
    Rscript -e 'options(repos=c(CRAN=\"https://cran.rstudio.com\"))' ; `
    Rscript -e 'dir.create(Sys.getenv(\"R_LIBS_USER\"), recursive=TRUE, showWarnings=FALSE)' ; `
    Rscript -e '.libPaths(Sys.getenv(\"R_LIBS_USER\"))' ; `
    Rscript -e 'install.packages(\"remotes\")' ; `
    if (Test-Path 'C:/temp/install_packages.R') { `
        Write-Host 'Found install_packages.R, sourcing it...' ; `
        Rscript 'C:/temp/install_packages.R' ; `
    } else { `
        Write-Host 'No install_packages.R found, installing basic packages...' ; `
        Rscript -e 'install.packages(c(\"rmarkdown\",\"knitr\",\"ggplot2\"))' ; `
    } ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host '❌ R package installation failed' ; `
        exit 1 ; `
    } ; `
    Rscript -e 'for (p in c(\"rmarkdown\",\"knitr\")) if (!require(p, character.only=TRUE, quietly=TRUE)) stop(\"missing: \", p)' ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host '❌ R package check failed' ; `
        exit 1 ; `
    } ; `
    Write-Host '📦 R packages installed' ; `
    Write-Host 'Verifying R packages...' ; `
    Rscript C:/temp/verify_r_packages.R ; `
    if ($LASTEXITCODE -ne 0) { `
        Write-Host '❌ R package verification failed' ; `
        exit 1 ; `
    } ; `
    Write-Host '✅ R package installation complete'

# ------------------------------------------------------------
# PHASE 13: Install TeX Live LAST (largest/slowest install)
# Direct install-tl approach via standalone script:
# - Bypasses Chocolatey's ErrorActionPreference=Stop wrapper
# - Pins mirror in profile, tries 3 mirrors in order
# ------------------------------------------------------------
RUN & 'C:\temp\install_texlive.ps1'

RUN Write-Host '=== VERIFY TEX LIVE INSTALLATION ===' ; `
    $cmd = Get-Command lualatex -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { `
        Write-Host '❌ TeX Live verification failed: lualatex not found in PATH' ; `
        exit 1 ; `
    } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $lvAll = & lualatex --version 2>&1 ; `
    $lv = $lvAll | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { `
        Write-Host "❌ TeX Live verification failed: lualatex --version exited $exitCode" ; `
        exit 1 ; `
    } ; `
    Write-Host "📦 LaTeX verified: $lv" ; `
    Write-Host '✅ TeX Live verification complete'

# ------------------------------------------------------------
# PHASE 14: Cleanup and Environment Setup
# ------------------------------------------------------------
RUN Write-Host '=== STARTING CLEANUP AND ENVIRONMENT SETUP ===' ; `
    Write-Host 'Cleaning temporary files and setting up environment...' ; `
    Write-Host 'Removing temporary files...' ; `
    Remove-Item C:/temp/requirements.txt -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/install_packages.R -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/required_r_packages.R -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/verify_r_packages.R -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/tl_packages -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/requirements/ -Recurse -Force -ErrorAction SilentlyContinue ; `
    Remove-Item C:/temp/install_texlive.ps1 -ErrorAction SilentlyContinue ; `
    Write-Host '🗑️ temp files removed' ; `
    Write-Host 'Cleaning Scoop caches...' ; `
    scoop cache rm * 2>$null ; `
    Remove-Item -Recurse -Force "$env:USERPROFILE\scoop\cache\*" -ErrorAction SilentlyContinue ; `
    Write-Host '🗑️ Scoop cache cleared' ; `
    Write-Host 'Cleaning Chocolatey caches...' ; `
    Remove-Item -Recurse -Force 'C:\ProgramData\chocolatey\lib\*.nupkg' -ErrorAction SilentlyContinue ; `
    Remove-Item -Recurse -Force "$env:TEMP\chocolatey" -ErrorAction SilentlyContinue ; `
    Write-Host '🗑️ Chocolatey cache cleared' ; `
    Write-Host 'Cleaning pip cache...' ; `
    python -m pip cache purge 2>$null ; `
    Write-Host '🗑️ pip cache cleared' ; `
    Write-Host 'Setting up environment variables for Quarto...' ; `
    $env:QUARTO_LOG_LEVEL = 'DEBUG' ; `
    [Environment]::SetEnvironmentVariable('QUARTO_LOG_LEVEL', 'DEBUG', 'Machine') ; `
    Write-Host '🔧 QUARTO_LOG_LEVEL set to DEBUG' ; `
    Write-Host '✅ Cleanup and environment setup complete'

# ------------------------------------------------------------
# PHASE 15: Commit PATH into Docker image metadata
# [Environment]::SetEnvironmentVariable writes to the registry but Docker does
# not re-read HKLM between RUN steps — each new layer inherits the *previous
# layer's* Docker ENV, not registry changes made mid-layer.  Using the Docker
# ENV directive here guarantees these paths are committed into the image and
# visible to every subsequent RUN step and to containers at runtime.
# ------------------------------------------------------------
ENV PATH="C:\\Users\\ContainerAdministrator\\scoop\\shims;C:\\Users\\ContainerAdministrator\\scoop\\apps\\python\\current\\Scripts;C:\\Users\\ContainerAdministrator\\scoop\\apps\\python\\current;C:\\Users\\ContainerAdministrator\\scoop\\apps\\ghostscript\\current\\lib;C:\\Users\\ContainerAdministrator\\scoop\\apps\\r\\current\\bin;C:\\Users\\ContainerAdministrator\\scoop\\apps\\git\\current\\cmd;C:\\texlive\\bin\\windows;C:\\Program Files\\PowerShell\\7;C:\\ProgramData\\chocolatey\\bin;C:\\Windows\\system32;C:\\Windows;C:\\Windows\\System32\\Wbem;C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\;C:\\Windows\\System32\\OpenSSH\\"

# ------------------------------------------------------------
# FINAL CHECKS: Comprehensive verification with diagnostics
# ------------------------------------------------------------
WORKDIR C:/workspace
RUN Write-Host '=== FINAL VERIFICATION ===' ; `
    Write-Host 'PATH environment variable:' ; `
    Write-Host $env:PATH ; `
    Write-Host '' ; `
    Write-Host 'Tool checks run in separate Docker steps below for isolated reporting'

RUN Write-Host '=== VERIFY: Quarto ===' ; `
    $cmd = Get-Command quarto -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ Quarto FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & quarto --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ Quarto FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ Quarto verified'

RUN Write-Host '=== VERIFY: Python ===' ; `
    $cmd = Get-Command python -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ Python FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & python --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ Python FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ Python verified'

RUN Write-Host '=== VERIFY: Python3 ===' ; `
    $cmd = Get-Command python3 -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ Python3 FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & python3 --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ Python3 FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ Python3 verified'

RUN Write-Host '=== VERIFY: R ===' ; `
    $cmd = Get-Command Rscript -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ R FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & Rscript --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ R FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ R verified'

RUN Write-Host '=== VERIFY: LaTeX ===' ; `
    $cmd = Get-Command lualatex -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ LaTeX FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & lualatex --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ LaTeX FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ LaTeX verified'

RUN Write-Host '=== VERIFY: Ghostscript ===' ; `
    $cmd = Get-Command gs -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { $cmd = Get-Command gswin64c -ErrorAction SilentlyContinue } ; `
    if (-not $cmd) { Write-Host "❌ Ghostscript FAILED: gs/gswin64c not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & $cmd.Source --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ Ghostscript FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ Ghostscript verified'

RUN Write-Host '=== VERIFY: Inkscape ===' ; `
    $cmd = Get-Command inkscape -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ Inkscape FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & inkscape --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ Inkscape FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ Inkscape verified'

RUN Write-Host '=== VERIFY: rsvg-convert ===' ; `
    $cmd = Get-Command rsvg-convert -ErrorAction SilentlyContinue ; `
    if (-not $cmd) { Write-Host "❌ rsvg-convert FAILED: command not found"; exit 1 } ; `
    Write-Host "Resolved: $($cmd.Source)" ; `
    $out = & rsvg-convert --version 2>&1 | Select-Object -First 1 ; `
    $exitCode = if ($null -eq $LASTEXITCODE) { if ($?) { 0 } else { 1 } } else { [int]$LASTEXITCODE } ; `
    if ($exitCode -ne 0) { Write-Host "❌ rsvg-convert FAILED: exited $exitCode"; exit 1 } ; `
    Write-Host "  $out" ; `
    Write-Host '✅ rsvg-convert verified'
