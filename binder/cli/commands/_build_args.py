"""The options of ``binder build``."""

from __future__ import annotations

import re


def parse_build_args(args):
    """Parse ``binder build`` arguments into format, scope, and target components.

    Extracts output format ('html', 'pdf', 'epub'), volume selectors
    (e.g., '--vol1', '--vol4', '-1'), multi-volume flags ('--all'),
    chapter targets, and execution toggles ('--skip-hygiene', '--skip-validate',
    '--layout', '--no-cover', '--print-marks').

    Args:
        args: Raw CLI argument list.

    Returns:
        Tuple of:
            format_type (str): "html", "pdf", or "epub".
            volume (Optional[str]): Volume identifier or None.
            build_all (bool): True if full multi-volume build requested.
            chapters_arg (Optional[str]): Space/comma separated chapter specifications.
            skip_hygiene (bool): True if EPUB hygiene preflight should be bypassed.
            skip_validate (bool): True if post-render validation should be bypassed.
            layout_after (bool): True if auto-layout analysis should run after build.
            no_cover (bool): True if PDF cover page should be omitted.
            print_marks (bool): True if printer crop/trim marks should be included.

    Raises:
        ValueError: If more than one volume is explicitly specified.
    """
    format_type = None
    volume = None
    build_all = False
    skip_hygiene = False
    skip_validate = False
    layout_after = False
    no_cover = False
    print_marks = False
    remaining = []
    normalized_args = []
    i = 0
    while i < len(args):
        arg = args[i]
        lower = arg.lower()
        if lower == "--vol" and i + 1 < len(args):
            val = args[i + 1]
            v_num = val.removeprefix("vol").removeprefix("v")
            normalized_args.append(f"--vol{v_num}")
            i += 2
            continue
        elif lower.startswith("--vol="):
            val = arg.split("=", 1)[1]
            v_num = val.removeprefix("vol").removeprefix("v")
            normalized_args.append(f"--vol{v_num}")
            i += 1
            continue
        elif lower == "--chapter" and i + 1 < len(args):
            normalized_args.append(args[i + 1])
            i += 2
            continue
        elif lower.startswith("--chapter="):
            normalized_args.append(arg.split("=", 1)[1])
            i += 1
            continue
        normalized_args.append(arg)
        i += 1
    args = normalized_args

    explicit_volumes = set()
    for arg in args:
        lower = arg.lower()
        m_vol = re.match(r"^--(vol\d+)$", lower) or re.match(r"^-(\d+)$", lower)
        if m_vol:
            val = m_vol.group(1)
            explicit_volumes.add(val if val.startswith("vol") else f"vol{val}")
        elif lower == "--physical":
            explicit_volumes.add("vol4")

    if len(explicit_volumes) > 1:
        raise ValueError("Select only one volume for a build")

    for arg in args:
        lower = arg.lower()
        previous_volume = volume
        m_vol = (
            re.match(r"^--(vol\d+)$", lower)
            or re.match(r"^-(\d+)$", lower)
            or re.match(r"^(vol\d+)$", lower)
            or re.match(r"^v(\d+)$", lower)
        )
        if m_vol:
            v = m_vol.group(1)
            volume = v if v.startswith("vol") else f"vol{v}"
        elif lower == "--physical":
            volume = "vol4"
        elif lower == "--all":
            build_all = True
        elif lower == "--isolated":
            skip_validate = True
        elif lower == "--skip-hygiene":
            # Emergency bypass for the EPUB pre-render hygiene check
            # added in the fix/epub-issues work. See
            # BuildCommand._preflight_epub_hygiene for context.
            skip_hygiene = True
        elif lower == "--skip-validate":
            # Bypass the post-render smoke + epubcheck validation
            # added in the fix/epub-issues work. See
            # BuildCommand._postflight_epub_validation for context.
            # Use when iterating on a known-broken build or when
            # Java / epubcheck is unavailable locally.
            skip_validate = True
        elif lower == "--layout":
            layout_after = True
        elif lower == "--no-cover":
            no_cover = True
        elif lower == "--print-marks":
            print_marks = True
        elif lower == "--json":
            pass
        elif format_type is None and lower in ("html", "pdf", "epub"):
            format_type = lower
        else:
            remaining.append(arg)
        if previous_volume and volume != previous_volume:
            raise ValueError("Select only one volume for a build")

    if build_all and volume:
        raise ValueError("Choose --all or one volume for a build")
    if format_type is None:
        format_type = "html"

    chapters_arg = " ".join(remaining) if remaining else None
    return (
        format_type,
        volume,
        build_all,
        chapters_arg,
        skip_hygiene,
        skip_validate,
        layout_after,
        no_cover,
        print_marks,
    )


def extract_parallel_options(args):
    """Separate parallel-build flags from the rest of a ``build`` or ``debug`` argument list.

    Recognizes ``--parallel`` (optionally followed by a worker count, or
    written ``--parallel=N``), ``--each-chapter``, and ``--keep-workspaces``.
    The last two imply the worktree runner with one worker when
    ``--parallel`` is absent.

    Args:
        args: Raw arguments after the command name.

    Returns:
        Tuple of (worker count, or None when none of the flags is present;
        keep_workspaces; each_chapter; remaining arguments).

    Raises:
        ValueError: If the worker count is not a positive integer.
    """
    from binder.cli.core.parallel import DEFAULT_WORKERS

    workers = None
    keep_workspaces = each_chapter = False
    remaining = []
    index = 0
    while index < len(args):
        arg = args[index]
        lower = arg.lower()
        if lower == "--parallel" or lower.startswith("--parallel="):
            value = lower.partition("=")[2] or None
            if value is None and index + 1 < len(args) and args[index + 1].isdigit():
                index += 1
                value = args[index]
            if value is not None and (not value.isdigit() or int(value) < 1):
                raise ValueError(f"--parallel expects a positive worker count, got {value!r}")
            workers = int(value) if value is not None else DEFAULT_WORKERS
        elif lower == "--keep-workspaces":
            keep_workspaces = True
        elif lower == "--each-chapter":
            each_chapter = True
        else:
            remaining.append(arg)
        index += 1
    if workers is None and (keep_workspaces or each_chapter):
        workers = 1
    return workers, keep_workspaces, each_chapter, remaining
