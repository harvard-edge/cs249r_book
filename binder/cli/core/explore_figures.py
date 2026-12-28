"""Read the records that connect a figure in a chapter to its interactive player on the web.

The records are in ``books/_extensions/mlsysbook-ext/figure-explore``.
``figure-registry.json`` keeps, for each figure, a digest of its chapter and of its player as
they were when someone last reviewed them. `compile_figure_explore.py` writes it, and
``check figures --scope explore-bindings`` compares it with the files.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

ENROLLMENT = re.compile(r'\s+data-explore(?:-key)?="[^"]*"')
_CONTRACT_OPEN = re.compile(r"<!-- # (?:CHAPTER|SECTION) CONTRACT[ \t]*\n")
_SVG_REF = re.compile(
    r'!\[[^\]]*\]\(([^)\s]+\.svg)(?:\s+"[^"]*")?\)|<img\b[^>]*\bsrc=(["\'])([^"\']+\.svg)\2'
)
_PLAYER_FIELDS = {"name", "script", "stylesheet", "bundle", "scope", "question", "shared_player"}
_SHARED_PLAYER = ("player.js", "player.css")


def sha1(data: bytes) -> str:
    """Return the digest that the records use."""
    return hashlib.sha1(data).hexdigest()


def structural_svg(data: bytes) -> str:
    """Return the structural SVG digest matching ``figure-explore.js``'s ``normalizeSvg``."""
    text = data.decode("utf-8")
    text = re.sub(r"<metadata\b[^>]*>[\s\S]*?</metadata\s*>", "", text)
    identifiers: dict[str, str] = {}

    def replace_id(match: re.Match[str]) -> str:
        original = match.group(2)
        if original in identifiers:
            raise ValueError(f"Duplicate SVG ID in canonical artwork: {original}")
        identifiers[original] = f"id{len(identifiers)}"
        return f"id={match.group(1)}{identifiers[original]}{match.group(1)}"

    text = re.sub(r'\bid=(["\'])([^"\']+)\1', replace_id, text)
    text = re.sub(
        r"#([A-Za-z_][\w:.-]*)",
        lambda match: "#" + identifiers.get(match.group(1), match.group(1)),
        text,
    )
    return sha1(text.encode("utf-8"))


def normalized_source(text: str) -> str:
    """Return a chapter's text without the attributes that enroll its figures."""
    return ENROLLMENT.sub("", text)


def without_contracts(text: str) -> str:
    """Return a chapter's text without its contract blocks and the blank line after each.

    ``figure-explore.lua`` and ``reviewed_figure_assets.lua`` do the same on the website.
    """
    kept: list[str] = []
    inside = after = False
    for line in re.findall(r"[^\n]*\n|[^\n]+", text):
        if inside:
            inside = line.strip() != "-->"
            after = not inside
        elif _CONTRACT_OPEN.fullmatch(line):
            inside = True
        elif not (after and not line.strip()):
            kept.append(line)
            after = False
        else:
            after = False
    return "".join(kept)


def reviewed_source(text: str) -> str:
    """Return the part of a chapter that a player was reviewed against.

    It leaves out the outline in the contract blocks. No figure draws on the outline, so a
    change to it does not ask for another review.
    """
    return without_contracts(normalized_source(text))


def figure_match(text: str, figure: str) -> re.Match[str]:
    """Match the start of a figure's block, up to the end of its identifier.

    It stops there because a caption may contain braces.
    """
    matches = list(re.finditer(rf"^:{{3,}}\s*\{{#{re.escape(figure)}(?=[\s}}])", text, re.M))
    if len(matches) != 1:
        raise ValueError(f"{figure}: expected one exact figure wrapper, found {len(matches)}")
    return matches[0]


def enrollment_attributes(text: str, figure: str) -> str:
    """Return the ``data-explore`` attributes, which always come right after the identifier."""
    start = figure_match(text, figure).end()
    return re.match(rf"(?:{ENROLLMENT.pattern})*", text[start:]).group()


def figure_svg_paths(text: str, figure: str) -> list[str]:
    """Return relative ``.svg`` paths directly embedded inside *figure*'s fenced wrapper."""
    match = figure_match(text, figure)
    lines = text[match.start() :].splitlines(keepends=True)
    open_colons = len(re.match(r"^(:{3,})", lines[0]).group(1))
    depth = 0
    end = len(text) - match.start()
    for index, line in enumerate(lines):
        fence = re.match(r"^(:{3,})\s*(.*)$", line)
        if fence and len(fence.group(1)) >= open_colons:
            rest = fence.group(2).strip()
            if index == 0 or rest.startswith("{") or (rest and not rest.startswith("#")):
                depth += 1
            else:
                depth -= 1
                if depth <= 0:
                    end = sum(len(part) for part in lines[: index + 1])
                    break
    block = text[match.start() : match.start() + end]
    paths: list[str] = []
    for found in _SVG_REF.finditer(block):
        rel = found.group(1) or found.group(3)
        if rel and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", rel):
            paths.append(rel)
    return paths


def apply_implementations(
    folder: Path,
    registry: MutableMapping[str, dict[str, Any]],
    implementations: Optional[Mapping[str, dict[str, Any]]] = None,
) -> Mapping[str, dict[str, Any]]:
    """Give each figure in *registry* its own player, and return the players used.

    A figure keeps its source and artwork records. The digests of its player's files replace
    those of the general one. *folder* holds the files. Without *implementations*, it uses
    ``mechanisms/implementations.json``.
    """
    if implementations is None:
        saved = folder / "mechanisms" / "implementations.json"
        implementations = json.loads(saved.read_text()) if saved.exists() else {}
    for key, player in implementations.items():
        if key not in registry:
            raise ValueError(f"{key}: implementation must replace a selected compiled mechanism")
        contents = _player_files(folder, key, player)
        entry = dict(registry[key])
        for field in ("bundle", "bundle_sha1", "lesson_sha1", "runtime_sha1", "shared_player"):
            entry.pop(field, None)
        entry.update({field: player[field] for field in ("name", "script", "stylesheet")})
        entry["runtime_sha1"] = sha1(b"\x00".join(contents))
        if player.get("shared_player"):
            entry["shared_player"] = True
        if player.get("bundle"):
            entry["bundle"] = player["bundle"]
            entry["bundle_sha1"] = sha1((folder / player["bundle"]).read_bytes())
            entry["lesson_sha1"] = entry["bundle_sha1"]
        registry[key] = entry
    return implementations


def _player_files(folder: Path, key: str, player: Mapping[str, Any]) -> list[bytes]:
    """Return the contents of a player's files, or say what is wrong with its record."""
    if set(player) - _PLAYER_FIELDS:
        raise ValueError(f"{key}: unknown implementation manifest field")
    for field in ("name", "script", "stylesheet"):
        if not _is_file_name(player.get(field)) or (field == "name" and "/" in player[field]):
            raise ValueError(f"{key}: invalid implementation {field}")
    contents = []
    for field in ("script", "stylesheet", "bundle"):
        name = player.get(field)
        if name is None:
            continue
        if not _is_file_name(name) or not (folder / name).is_file():
            raise ValueError(f"{key}: missing/invalid implementation {field}")
        contents.append((folder / name).read_bytes())
    if not isinstance(player.get("shared_player", False), bool):
        raise ValueError(f"{key}: shared_player must be boolean")
    if player.get("shared_player"):
        for name in _SHARED_PLAYER:
            if not (folder / name).is_file():
                raise ValueError(f"{key}: missing shared player asset {name}")
            contents.append((folder / name).read_bytes())
    return contents


def _is_file_name(value: object) -> bool:
    """Accept ``name.js``, or a player's file such as ``players/vol4/thermal-hysteresis.js``."""
    return isinstance(value, str) and re.fullmatch(r"(?:players/vol[1-4]/)?[^/\\]+", value) is not None
