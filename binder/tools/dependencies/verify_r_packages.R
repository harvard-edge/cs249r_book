#!/usr/bin/env Rscript
# Library path and requireNamespace only. Do not source install_packages.R (re-runs install + tinytex).

# Docker/CI: R_LIBS_USER is ignored if the path does not exist, so we mirror install_packages.R
lib <- Sys.getenv("R_LIBS_USER", unset = NA_character_)
if (!is.na(lib) && nzchar(lib)) {
  dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths()))
}

a <- commandArgs()
fa <- a[grepl("^--file=", a)]
script_dir <- if (length(fa)) {
  normalizePath(dirname(sub("^--file=", "", fa[1])), mustWork = FALSE)
} else {
  "."
}
# The list is beside this script, in the repository and where the Dockerfiles copy both.
source(file.path(script_dir, "required_r_packages.R"), local = FALSE)

missing_packages <- required_packages[!sapply(required_packages, requireNamespace, quietly = TRUE)]

if (length(missing_packages) > 0) {
  cat('❌ Missing packages:', paste(missing_packages, collapse = ', '), '\n')
  quit(status = 1)
} else {
  cat('✅ All required R packages installed successfully\n')
}
