"""The PDF layout scans behind ``binder layout``.

- ``whitespace.py``: pages that end with a large gap; ``whitespace_report.py`` prints them
- ``page_break_cause.py``: which block forced a page break
- ``margin_geometry_report.py``: margin material that overlaps or overflows, and how to repair it
- ``margin_overflow.py``: the older margin scan (``margins --legacy``)
- ``margin_boxes.py``: the margin text and pictures of one page
- ``collisions.py``: body text in the header or footer
- ``plan.py``: all findings of a volume as one ordered list of repairs
- ``source_map.py``: the chapter source behind a place in the PDF
- ``table_audit.py``: a PDF of a volume's tables, with their widths
"""
