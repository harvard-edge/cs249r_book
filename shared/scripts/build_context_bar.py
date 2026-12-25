#!/usr/bin/env python3
"""Write the context bar into every site from shared/config/context-bar.yml.

The bar is the one line under the navbar. Three kinds of target:

  *.yml   A Quarto announcement config. All of them are the same apart from
          the bar's HTML, so the whole file is generated.
  *.ts    StaffML's announcement.ts. Only the one line holding the bar's HTML
          (a template literal) is replaced; the TypeScript around it is kept.
  *.json  The chapter companions list. Each entry names a site by `key`; its
          label and address are filled in from this file's groups.

Everything is validated before anything is written, so a bad entry never
leaves some targets updated and others not.

    python3 shared/scripts/build_context_bar.py           rewrite stale targets
    python3 shared/scripts/build_context_bar.py --check   exit 1 if any is stale
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = "shared/config/context-bar.yml"
MARKER = '<span class="mls-ctx">'
# In a .ts target the bar is the only entry of a `lines: [ ... ]` array, on its
# own line: indentation, a backtick, the markup, a backtick, a comma. A second
# entry would render as a second line of the bar, so it does not match.
TS_LINE = re.compile(
    r'^(?P<open>[ \t]*lines:[ \t]*\[[ \t]*\n)(?P<lead>[ \t]*)`<span class="mls-ctx">(?:[^`\\\n]|\\.)*`,[ \t]*\n(?P<close>[ \t]*\],?[ \t]*)$',
    re.M,
)
PATH_OK = re.compile(r"^/[a-z0-9][a-z0-9/_-]*/$")
# Tracked file types that could carry a hand-written bar.
SCAN_SUFFIXES = (".yml", ".yaml", ".ts", ".tsx", ".js", ".jsx", ".qmd", ".html", ".md")
# A bar however it is written: mls-ctx as a whole class name, either quote style.
ANY_BAR = re.compile(r"""class=(["'])(?:[^"']*\s)?mls-ctx(?:\s[^"']*)?\1""")
# The file books/shared/filters/inject_slides.lua reads; no other may be named.
COMPANIONS_PATH = "books/config/shared/html/chapter-companions.json"
BASE_OK = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)*(?:\.[a-z0-9]+(?:-[a-z0-9]+)*)+")
# First line of every generated announcement file; an existing file without it
# is not ours to overwrite.
GENERATED = "CONTEXT BAR: the one line under the navbar. GENERATED, do not edit."

YML_TEMPLATE = """\
# =============================================================================
# {generated}
# =============================================================================
# Written by shared/scripts/build_context_bar.py from
# shared/config/context-bar.yml. To change this site's name, description, or
# sibling list, edit that file and run the script; a pre-commit check fails if
# this file is out of step. Layout and colors: shared/styles/_context-bar-core.scss.
# It is navigation, not news, so it carries no icon and cannot be dismissed.
# =============================================================================

website:
  announcement:
    dismissable: false
    type: primary
    position: below-navbar
    content: |
      {markup}
"""


class ConfigError(Exception):
    pass


def text(value: object, where: str) -> str:
    """A display string from the config: one line, no control characters."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: expected a non-empty string")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in value):
        raise ConfigError(f"{where}: line breaks and control characters are not allowed")
    return html.escape(value, quote=True)


def links_by_key(config: dict) -> dict:
    found = {}
    for name, group in config["groups"].items():
        for item in group["links"]:
            key = item["key"]
            if key in found:
                raise ConfigError(f'groups.{name}: key "{key}" is used twice')
            if not PATH_OK.fullmatch(item["path"]):
                raise ConfigError(f'groups.{name}.{key}: path "{item["path"]}" must look like /name/')
            text(item["text"], f"groups.{name}.{key}.text")
            if not isinstance(item.get("unreleased", False), bool):
                raise ConfigError(f"groups.{name}.{key}: unreleased must be true or false")
            found[key] = item
        # Every link after the first draws a dot in front of itself. If the
        # first were unreleased and hidden, the row would start with a dot.
        if group["links"][0].get("unreleased", False):
            raise ConfigError(f"groups.{name}: the first link must be a released site")
    return found


def link(item: dict, base: str, current: bool, where: str) -> str:
    label = text(item["text"], f"{where}.text")
    href = html.escape(f'{base}{item["path"]}', quote=True)
    unreleased = item.get("unreleased", False)
    if current and unreleased:
        # An unreleased site names itself without linking to an address that
        # does not resolve on the live host, and is never hidden on its own page.
        return f'<span class="mls-ctx-link is-current no-external" aria-current="true">{label}</span>'
    if current:
        return f'<a class="mls-ctx-link is-current no-external" aria-current="true" href="{href}">{label}</a>'
    anchor = f'<a class="mls-ctx-link no-external" href="{href}">{label}</a>'
    return f'<span class="mls-unreleased">{anchor}</span>' if unreleased else anchor


def bar(site: dict, config: dict) -> str:
    where = site["file"]
    if site["group"] not in config["groups"]:
        raise ConfigError(f'{where}: unknown group "{site["group"]}"')
    group = config["groups"][site["group"]]
    current = site.get("current")
    keys = [item["key"] for item in group["links"]]
    if current is not None and current not in keys:
        raise ConfigError(f'{where}: current "{current}" is not in group "{site["group"]}" ({", ".join(keys)})')
    here = ""
    if site.get("word"):
        here += f'<span class="mls-ctx-group">{text(site["word"], where + ".word")}</span> '
    here += f'<strong>{text(site["name"], where + ".name")}</strong> '
    here += f'<span class="mls-ctx-blurb">{text(site["blurb"], where + ".blurb")}</span>'
    if site.get("status"):
        here += f' <span class="mls-ctx-status">{text(site["status"], where + ".status")}</span>'
    links = "".join(
        link(item, config["base"], item["key"] == current, f'groups.{site["group"]}.{item["key"]}')
        for item in group["links"]
    )
    label = text(group["label"], f'groups.{site["group"]}.label')
    return (
        f'{MARKER}<span class="mls-ctx-here">{here}</span>'
        f'<span class="mls-ctx-next" role="navigation" aria-label="{label}">{links}</span></span>'
    )


def render_ts(current: str, markup: str, where: str) -> str:
    if current.count(MARKER) != 1 or len(TS_LINE.findall(current)) != 1:
        raise ConfigError(
            f"{where}: expected `lines: [` holding exactly one line of the form `{MARKER}...`, and nothing else; "
            f"found {current.count(MARKER)} bar(s) and {len(TS_LINE.findall(current))} such array(s)"
        )
    # Inside a template literal a backslash, a backtick, and ${ are syntax.
    literal = markup.replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${")
    return TS_LINE.sub(lambda m: f'{m.group("open")}{m.group("lead")}`{literal}`,\n{m.group("close")}', current)


def render_companions(current: str, config: dict, where: str) -> str:
    links = links_by_key(config)
    def no_repeats(pairs: list) -> dict:
        keys = [key for key, _ in pairs]
        repeats = sorted({key for key in keys if keys.count(key) > 1})
        if repeats:
            raise ConfigError(f'{where}: key written twice: {", ".join(repeats)}')
        return dict(pairs)

    data = json.loads(current, object_pairs_hook=no_repeats)
    for volume, entries in data.items():
        if volume.startswith("_"):
            continue
        for entry in entries:
            key = entry.get("key")
            if key not in links:
                raise ConfigError(f'{where}: {volume} entry needs a "key" from {CONFIG_PATH} (got {key!r})')
            entry["label"] = links[key]["text"]
            entry["url"] = f'{config["base"]}{links[key]["path"]}'
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def target(name: object) -> Path:
    """A target's path: a repo-relative name of a regular file inside the repo."""
    if not isinstance(name, str) or not name or name != Path(name).as_posix() or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ConfigError(f"{name!r}: targets are plain paths relative to the repository root")
    path = ROOT / name
    # No symlink anywhere along the way, so two names can never be one file.
    step = ROOT
    for part in Path(name).parts:
        step = step / part
        if step.is_symlink():
            raise ConfigError(f"{name}: {step.relative_to(ROOT)} is a symlink; targets must be regular files")
    if path.exists() and not path.is_file():
        raise ConfigError(f"{name}: is not a regular file")
    if not path.parent.is_dir():
        raise ConfigError(f"{name}: its folder does not exist")
    return path


def tracked_files_with_a_bar() -> set[str]:
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    found = set()
    for name in listed:
        path = ROOT / name
        # A tracked file deleted in the working tree is simply absent.
        if not name.endswith(SCAN_SUFFIXES) or path.is_symlink() or not path.exists():
            continue
        try:
            if ANY_BAR.search(path.read_text(encoding="utf-8", errors="ignore")):
                found.add(name)
        except OSError as error:
            raise ConfigError(f"{name}: cannot be read ({error})") from error
    return found


def plan(config: dict) -> dict[str, str]:
    """Every target's path and the content it should have."""
    wanted: dict[str, str] = {}
    declared = [site["file"] for site in config["sites"]]
    repeats = sorted({name for name in declared if declared.count(name) > 1})
    if repeats:
        raise ConfigError(f'sites: listed more than once: {", ".join(repeats)}')
    if not isinstance(config["base"], str) or not BASE_OK.fullmatch(config["base"]):
        raise ConfigError(f'base: {config["base"]!r} must look like https://host')
    links_by_key(config)
    for site in config["sites"]:
        name = site["file"]
        path = target(name)
        markup = bar(site, config)
        if name.endswith(".yml"):
            # Whole-file targets: refuse to replace a file this script did not write.
            if path.is_file() and not path.read_text(encoding="utf-8").startswith(YML_TEMPLATE.split("{markup}")[0].format(generated=GENERATED)):
                raise ConfigError(f"{name}: exists but is not a generated context bar file; not overwriting it")
            wanted[name] = YML_TEMPLATE.format(generated=GENERATED, markup=markup)
        elif name.endswith(".ts"):
            if not path.is_file():
                raise ConfigError(f"{name}: file not found")
            wanted[name] = render_ts(path.read_text(encoding="utf-8"), markup, name)
        else:
            raise ConfigError(f"{name}: only .yml and .ts targets are supported")
    stray = tracked_files_with_a_bar() - set(declared)
    if stray:
        raise ConfigError(
            "these files carry a context bar but are not listed under sites in "
            f'{CONFIG_PATH}: {", ".join(sorted(stray))}'
        )
    companions = config["companions"]
    if companions != COMPANIONS_PATH:
        raise ConfigError(f"companions: must be {COMPANIONS_PATH}, the file the chapter filter reads")
    if companions in wanted:
        raise ConfigError(f"{companions}: listed both as a site and as companions")
    path = target(companions)
    if not path.is_file():
        raise ConfigError(f"{companions}: file not found")
    wanted[companions] = render_companions(path.read_text(encoding="utf-8"), config, companions)
    return wanted


def main() -> int:
    check = "--check" in sys.argv[1:]
    try:
        config = yaml.safe_load((ROOT / CONFIG_PATH).read_text(encoding="utf-8"))
        wanted = plan(config)
    except (ConfigError, KeyError, TypeError, yaml.YAMLError, json.JSONDecodeError) as error:
        print(f"Context bar: {error}", file=sys.stderr)
        return 2
    stale = []
    for name, content in wanted.items():
        path = ROOT / name
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            stale.append(name)
    if not stale:
        print(f"All {len(wanted)} context bar targets up to date.")
        return 0
    if check:
        print(f"Out of step with {CONFIG_PATH}:")
        for name in stale:
            print(f"  {name}")
        print("Run: python3 shared/scripts/build_context_bar.py")
        return 1
    for name in stale:
        (ROOT / name).write_text(wanted[name], encoding="utf-8")
    print(f"Rewrote {len(stale)} of {len(wanted)} context bar targets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
