"""Compatibility entry for the local development fixture. Prefer npm run dev."""

import os
from pathlib import Path


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    os.execlp("npm", "npm", "run", "dev")
