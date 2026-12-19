"""Stage a verified SocratiQ component or check the bytes served by Pages.

The caller controls Git credentials, branch locking and pushing. No file names
come from the manifest. A release can replace only the existing book embeds.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

BUNDLES = ("reader.js", "study.js")
FILES = (*BUNDLES, "release.json")
EMBEDS = tuple(Path(f"vol{i}/shared/assets/scripts/socratiq") for i in range(1, 5))
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
SITES = {
    "main": "https://harvard-edge.github.io/cs249r_book_dev/",
    "gh-pages": "https://mlsysbook.ai/",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def directory(root, relative):
    """Reject aliases, including symlinks inside the destination checkout."""
    current = root
    for part in relative.parts:
        current /= part
        require(not current.is_symlink(), f"Unexpected link at {current}")
    return current


def archive(version):
    require(isinstance(version, str) and VERSION.fullmatch(version), "Invalid version")
    return Path("socratiq/releases") / version


def read_release(folder, *, allow_extra=False):
    require(folder.is_dir() and not folder.is_symlink(), f"Missing release at {folder}")
    if not allow_extra:
        require({p.name for p in folder.iterdir()} == set(FILES), "Unexpected release contents")
    for name in FILES:
        path = folder / name
        require(not path.is_symlink() and path.is_file(), f"Unexpected file {path}")
    payload = {name: (folder / name).read_bytes() for name in FILES}
    manifest = json.loads(payload["release.json"])
    version = manifest["version"]
    archive(version)
    banner = f"/*! SocratiQ {version} */".encode()
    require(all(payload[name].startswith(banner) and len(payload[name]) > len(banner) for name in BUNDLES),
            "Bundle version mismatch")
    expected = {
        name: {"sha256": hashlib.sha256(payload[name]).hexdigest(), "bytes": len(payload[name])}
        for name in BUNDLES
    }
    require(all(payload.values()) and manifest == {
        "component": "socratiq", "schemaVersion": 1, "version": version, "files": expected,
    }, "Release manifest does not match bundles")
    return version, payload


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def stage(root, branch, package, rollback=""):
    require(not root.is_symlink() and git(root, "rev-parse", "--show-toplevel") == str(root.resolve()),
            "Expected a dedicated destination checkout")
    require(branch in SITES and git(root, "branch", "--show-current") == branch, "Unexpected branch")
    require(not git(root, "status", "--porcelain"), "Dirty destination")
    live = branch == "gh-pages"
    if rollback:
        require(live, "Rollback requires a published release")
        package = directory(root, archive(rollback))
    version, payload = read_release(package)
    require(not rollback or version == rollback, "Archive identity mismatch")
    outputs = list(EMBEDS)
    if live:
        history = directory(root, archive(version))
        if history.exists():
            require(read_release(history)[1] == payload, "Published version is immutable")
        else:
            outputs.append(archive(version))

    # Preflight every path before the first write. Do not silently create an
    # empty volume tree if a book is missing or deployment paths have changed.
    paths = {}
    for output in outputs:
        directory(root, output)
        for name in FILES:
            path = directory(root, output / name)
            if path.exists() or (output in EMBEDS and name in BUNDLES):
                require(path.is_file() and path.stat().st_nlink == 1, f"Invalid destination {path}")
            paths[(output / name).as_posix()] = path
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload[path.name])
    git(root, "add", "--", *paths)
    staged = set(git(root, "diff", "--cached", "--name-only", "--no-renames").splitlines())
    require(staged <= paths.keys(), "Unexpected staged change")
    for name, path in paths.items():
        blob = subprocess.check_output(["git", "-C", str(root), "show", ":" + name])
        require(blob == payload[path.name], f"Unexpected staged bytes at {name}")
    print(f"SocratiQ {version} staged for {branch}. Changed files: {sorted(staged)}")
    return version


def matches_public(root, branch, revision):
    folders = list(EMBEDS)
    if branch == "gh-pages":
        version = json.loads((root / EMBEDS[0] / "release.json").read_bytes())["version"]
        folders.append(archive(version))
    for folder in folders:
        for name in FILES:
            path = folder / name
            data = (root / path).read_bytes()
            request = Request(SITES[branch] + path.as_posix() + "?revision=" + revision,
                              headers={"User-Agent": "MLSysBook-SocratiQ-Publish/1.0"})
            with urlopen(request, timeout=10) as response:
                if response.read(len(data) + 1) != data:
                    print(f"Waiting for {path}")
                    return False
    return True


def pages_api(path, method="GET"):
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/pages/{path}"
    return json.loads(subprocess.check_output(["gh", "api", "--method", method, endpoint]))


def verify(root, branch):
    revision = git(root, "rev-parse", "HEAD")
    live = branch == "gh-pages"
    if live:
        latest = pages_api("builds/latest")
        if latest.get("commit") != revision or latest["status"] == "errored":
            pages_api("builds", "POST")
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if live:
            latest = pages_api("builds/latest")
        if not live or (latest.get("commit") == revision and latest.get("status") == "built"):
            try:
                if matches_public(root, branch, revision):
                    print(f"Verified all SocratiQ assets at {revision}")
                    return
            except (URLError, TimeoutError) as exc:
                print(f"Waiting for deployment ({exc})")
        time.sleep(15)
    raise SystemExit(f"Deployment not verified at {revision}. Inspect Pages and CDN status.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "verify"))
    parser.add_argument("branch", choices=SITES)
    parser.add_argument("--rollback", default="")
    args = parser.parse_args()
    destination = Path("destination")
    if args.command == "stage":
        staged_version = stage(destination, args.branch, Path("component"), args.rollback)
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"version={staged_version}", file=output)
    else:
        verify(destination, args.branch)
