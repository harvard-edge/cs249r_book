# Selfcheck

These checks are about Binder, not the book.

| Run with | File | Rule |
|---|---|---|
| `check cli --scope contract` | `commands.py` | Binder's commands answer as documented |
| `check cli --scope volume-entrypoints` | `entry_points.py` | The files that a build generates from each volume's index are correct |
| `check cli --scope binder-canonical` | `hooks.py` | Commit hooks for the book run Binder, not scripts |
| `check cli --scope boundary` | `boundary.py` | `binder/` has the tool, and `books/` has everything about the book |

`boundary` has two more parts: `project_file.py` checks that the paths in
`books/config/binder/binder.yaml` exist, and `private_names.py` keeps private notes out of public
files.
