# MLSysBook Git Hooks

Git commit hooks for MLSysBook are managed through [pre-commit](https://pre-commit.com/) and `.pre-commit-config.yaml` rather than custom shell scripts in this directory.

## Setup (One-Time)

From the repository root:

```bash
./binder/binder setup
```

This installs the standard pre-commit hook into `.git/hooks/pre-commit`. To run every hook across the full repository (matching CI):

```bash
pre-commit run --all-files
```

If a previous setup set `core.hooksPath`, reset it before reinstalling:

```bash
git config --unset core.hooksPath
./binder/binder setup
```
