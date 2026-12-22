# MLSysIM

MLSysIM is the source of every number in the book. These checks find numbers that were
copied instead of read from it, and confirm that its own values hold.

| Run with | File | Rule |
|---|---|---|
| `check registry --scope sources` | `sources.py` | Cells read the registry, and the paths they name exist |
| `check registry --scope pins` | `pins.py` | Numbers typed in quizzes, alt text, and TeX match their source |
| `check registry --scope appendix` | `appendix.py` | The appendix tables of assumptions run |
| `check registry --scope drift-table` | `drift_table.py` | The table used to find copied values is current |
| `check registry --scope tests` | `tests.py` | The registry's tests pass |
| `check registry --scope anchors` | `anchors.py` | MLSysIM reproduces the results its paper compares against |
| `check units --scope physics` | `physics.py` | Unit conversions give the magnitudes that the book prints |

Only `sources` reads chapters. The others define `find_in_repo(root)` and run a program or
tests, through `program.py`, whatever `--path` says. The programs are in
`binder/tools/audit/`, because they can also be run alone.

`code/lego_units.py` and `code/lego_load_pint.py` check how a cell handles units.
