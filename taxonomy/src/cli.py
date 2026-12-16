"""Validate, review, or build the standalone ML Systems Taxonomy."""

import argparse
import sys

import yaml

from .review import add_arguments, run_review
from .standalone import SOURCE, compile_edition, publish, stale_files


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mlsys_taxonomy", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "check", help="Validate sources, history, coverage and agreement"
    )
    add_arguments(
        commands.add_parser(
            "review", help="Preview or apply a source-backed draft correction"
        )
    )
    build = commands.add_parser(
        "build", help="Compile the standalone edition into _build/"
    )
    build.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in memory and compare every output without writing",
    )
    args = parser.parse_args()
    try:
        if args.command == "review":
            run_review(SOURCE, args)
            return 0
        summary, files = compile_edition(SOURCE, render=args.command == "build")
        print(
            f"Validated {summary['concepts']} concepts and {summary['relationships']} relationships"
        )
        if args.command == "build":
            output = SOURCE / "_build"
            if args.check:
                changed = stale_files(output, files)
                if changed:
                    print(
                        f"{len(changed)} missing, unexpected or changed files:",
                        file=sys.stderr,
                    )
                    for path in changed[:20]:
                        print(f"  {path}", file=sys.stderr)
                    return 1
                print("Standalone build matches every generated file.")
            else:
                publish(output, files)
                print("Built _build/site/index.html and _build/standalone-site.zip")
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f"Taxonomy error: {exc}", file=sys.stderr)
        return 1
    return 0
