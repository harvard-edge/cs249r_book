#!/usr/bin/env python3
"""Generate the main README.md contributor section from all project configs.

Purpose:
    Read each project's ``.all-contributorsrc`` file in the order defined by
    ``projects.json`` (the single source of truth for project keys, dirs,
    emojis, titles, and markers) and rewrite the ``## Contributors`` section of
    the root ``README.md``.

Called by:
    - .github/workflows/update-contributors.yml
    - .github/scripts/contributors/add_contributor.py
    - Manual run: ``python generate_main_readme.py [--dry-run]``

Inputs / Env:
    - ``--dry-run`` (optional): print generated section preview without writing
    - Reads ``projects.json``, ``<project_dir>/.all-contributorsrc``, and
      root ``README.md``

Outputs / Exit codes:
    - Updates root ``README.md`` in-place (unless ``--dry-run``)
    - 0: Updated (or dry-run succeeded)
    - 1: Root ``README.md`` or ``## Contributors`` section not found
"""

import json
import re
import sys
from pathlib import Path


# Listed first in every contributor table.
MAINTAINER_LOGIN = "profvjreddi"

# Local import: projects.py sits next to this file.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from projects import projects as get_projects  # noqa: E402

# Emoji mapping for contribution types (only types actually in use)
# Synced with generate_readme_tables.py
CONTRIBUTION_EMOJIS = {
    "bug": "🪲",             # Bug Hunter
    "code": "🧑‍💻",            # Code Contributor
    "design": "🎨",          # Design Artist
    "doc": "✍️",             # Doc Wizard
    "ideas": "🧠",           # Idea Spark
    "review": "🔎",          # Code Reviewer
    "test": "🧪",            # Test Tinkerer
    "tool": "🛠️",           # Tool Builder
}

# Legend for contribution types (shown in README)
# Only includes types currently in use across all projects
CONTRIBUTION_LEGEND = {
    "bug": ("🪲", "Bug Hunter"),
    "code": ("🧑‍💻", "Code Contributor"),
    "doc": ("✍️", "Doc Wizard"),
    "design": ("🎨", "Design Artist"),
    "ideas": ("🧠", "Idea Spark"),
    "review": ("🔎", "Code Reviewer"),
    "test": ("🧪", "Test Tinkerer"),
    "tool": ("🛠️", "Tool Builder"),
}


def load_config(path: Path) -> dict:
    """Load a .all-contributorsrc file."""
    if not path.exists():
        return {"contributors": []}
    with open(path) as f:
        return json.load(f)


def generate_contributor_cell(contributor: dict, show_badges: bool = True, image_size: int = 50, width_pct: str = "11.11%") -> str:
    """Generate HTML for a single contributor cell."""
    login = contributor.get("login", "")
    name = contributor.get("name", login)
    avatar_url = contributor.get("avatar_url", "")
    profile = contributor.get("profile", f"https://github.com/{login}")
    contributions = contributor.get("contributions", [])

    # Generate badge string
    badges = ""
    if show_badges and contributions:
        badges = " ".join(CONTRIBUTION_EMOJIS.get(c, "") for c in contributions)
        badges = f"<br />{badges}" if badges.strip() else ""

    return f'''      <td align="center" valign="top" width="{width_pct}"><a href="{profile}"><img src="{avatar_url}?v=4?s={image_size}" width="{image_size}px;" alt="{name}"/><br /><sub><b>{name}</b></sub></a>{badges}</td>'''


def generate_contributor_table(contributors: list, show_badges: bool = True, cols: int = 7, image_size: int = 50) -> str:
    """Generate an HTML table for contributors.

    Args:
        contributors: List of contributor dicts
        show_badges: Whether to show contribution badges
        cols: Number of columns per row (default 7 for readable wrapping)
        image_size: Size of avatar images in pixels (default 50 for compact display)
    """
    if not contributors:
        return "<p><em>Coming soon!</em></p>"

    # The maintainer leads each table; everyone else follows by number of
    # contribution types (most first), ties keeping the config order.
    sorted_contributors = sorted(
        contributors,
        key=lambda c: (c.get("login") != MAINTAINER_LOGIN, -len(c.get("contributions", []))),
    )

    # Calculate width percentage based on columns
    width_pct = f"{100/cols:.2f}%"

    rows = []
    row_cells = []

    for i, contributor in enumerate(sorted_contributors):
        row_cells.append(generate_contributor_cell(contributor, show_badges, image_size, width_pct))

        # Dynamic columns per row
        if len(row_cells) == cols:
            rows.append("    <tr>\n" + "\n".join(row_cells) + "\n    </tr>")
            row_cells = []

    # Add remaining cells
    if row_cells:
        rows.append("    <tr>\n" + "\n".join(row_cells) + "\n    </tr>")

    return f'''<table width="100%" style="width:100%">
  <tbody>
{chr(10).join(rows)}
  </tbody>
</table>'''


def generate_legend() -> str:
    """Generate a compact legend for contribution types."""
    items = [f"{emoji} {title}" for emoji, title in CONTRIBUTION_LEGEND.values()]
    return " · ".join(items)


def _render_section(emoji: str, title: str, marker_id: str, table_html: str) -> str:
    return (
        f"### {emoji} {title}\n"
        "\n"
        f"<!-- {marker_id}-CONTRIBUTORS-START -->\n"
        "<!-- prettier-ignore-start -->\n"
        "<!-- markdownlint-disable -->\n"
        f"{table_html}\n"
        "\n"
        "<!-- markdownlint-restore -->\n"
        "<!-- prettier-ignore-end -->\n"
        f"<!-- {marker_id}-CONTRIBUTORS-END -->"
    )


def generate_sectioned_contributors(repo_root: Path) -> str:
    """Generate the full sectioned contributor section showing ALL contributors."""
    rendered_sections = []
    for project in get_projects():
        section = project["section"]
        config = load_config(repo_root / project["dir"] / ".all-contributorsrc")
        contributors = config.get("contributors", [])
        table_html = generate_contributor_table(contributors)
        rendered_sections.append(
            _render_section(section["emoji"], section["title"], section["marker"], table_html)
        )

    legend = generate_legend()
    body = "\n\n---\n\n".join(rendered_sections)

    return (
        "## Contributors\n"
        "\n"
        "These people have improved the textbooks, the software, and the teaching materials.\n"
        "\n"
        f"**Legend:** {legend}\n"
        "\n"
        f"{body}"
    )


def update_readme(repo_root: Path, dry_run: bool = False) -> bool:
    """Update the main README.md with sectioned contributors."""
    readme_path = repo_root / "README.md"

    if not readme_path.exists():
        print(f"ERROR: README.md not found at {readme_path}")
        return False

    content = readme_path.read_text()

    # Generate new contributor section
    new_section = generate_sectioned_contributors(repo_root)

    # Pattern to match the entire Contributors section
    # From "## Contributors" to just before the next "---" followed by a div or end of file
    pattern = r'## Contributors\n.*?(?=\n---\n\n<div align="center">|\Z)'

    if not re.search(pattern, content, re.DOTALL):
        print("ERROR: Could not find Contributors section in README.md")
        return False

    # Replace the section
    new_content = re.sub(pattern, new_section, content, flags=re.DOTALL)

    if dry_run:
        print("=== DRY RUN - Would update README.md with: ===")
        print(new_section[:2000] + "..." if len(new_section) > 2000 else new_section)
        return True

    readme_path.write_text(new_content)
    print(f"Updated {readme_path}")
    return True


def main():
    dry_run = "--dry-run" in sys.argv

    # Find repo root (this script is in .github/scripts/contributors/)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent.parent

    # Verify we're in the right place
    if not (repo_root / "README.md").exists():
        print(f"ERROR: Cannot find README.md in {repo_root}")
        sys.exit(1)

    success = update_readme(repo_root, dry_run)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
