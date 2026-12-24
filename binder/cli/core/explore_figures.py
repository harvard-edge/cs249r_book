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
_PLAYER_FIELDS = {"name", "script", "stylesheet", "bundle", "scope", "question", "shared_player"}
_SHARED_PLAYER = ("player.js", "player.css")


def sha1(data: bytes) -> str:
    """Return the digest that the records use."""
    return hashlib.sha1(data).hexdigest()


def normalized_source(text: str) -> str:
    """Return a chapter's text without the attributes that enroll its figures."""
    return ENROLLMENT.sub("", text)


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
