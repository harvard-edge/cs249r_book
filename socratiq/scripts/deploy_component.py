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
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

# Reserved recovery handle for the original unversioned browser pair.
BOOTSTRAP = "0.0.0"
BUNDLES = ("reader.js", "study.js")
FILES = (*BUNDLES, "release.json")
EMBEDS = tuple(Path(f"vol{i}/shared/assets/scripts/socratiq") for i in range(1, 5))
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
SITES = {
    "main": "https://harvard-edge.github.io/cs249r_book_dev/",
    "gh-pages": "https://mlsysbook.ai/",
}
# Both sites use the production service. books/config/_quarto-html-vol*.yml sets it.
ENDPOINT = "https://mlsysbook.ai/api/socratiq/ai/stream"
CHAPTER = re.compile(r"[0-9]{2}_[^/]*/[0-9]{2}_[^/]*\.html")
# Any other attribute may stop the script (nomodule, integrity, language, for).
READER_ATTRIBUTES = {"src", "type", "data-volume", "data-endpoint", "defer", "async"}
# Not "module": the reader finds its volume through document.currentScript,
# which is null in a module.
SCRIPT_TYPES = {"text/javascript", "application/javascript"}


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


def release_manifest(version, payload):
    files = {
        name: {"sha256": hashlib.sha256(payload[name]).hexdigest(), "bytes": len(payload[name])}
        for name in BUNDLES
    }
    return {"component": "socratiq", "schemaVersion": 1, "version": version, "files": files}


def unpinned_pair(source):
    """Read a complete pre-release pair without changing either script."""
    pair = {}
    for name in BUNDLES:
        path = directory(source, Path(name))
        require(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size,
                f"Invalid destination {path}")
        pair[name] = path.read_bytes()
    return pair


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
    if version != BOOTSTRAP:
        require(all(payload[name].startswith(banner) and len(payload[name]) > len(banner) for name in BUNDLES),
                "Bundle version mismatch")
    require(all(payload.values()) and manifest == release_manifest(version, payload),
            "Release manifest does not match bundles")
    return version, payload


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


class BookPage(HTMLParser):
    """Collect reader includes and links, but not examples or commented markup."""

    def __init__(self, url):
        super().__init__()
        self.url = url
        self.based = False
        self.scripts = []
        self.unclosed = None
        self.links = set()
        self.redirect = False
        self.inert = 0

    def handle_starttag(self, tag, attrs):
        # Browsers keep the first of any repeated attributes.
        attrs = dict(reversed(attrs))
        src = attrs.get("src")
        if tag in ("noscript", "template"):
            self.inert += 1
        elif tag == "script" and src and src.split("?")[0].endswith("socratiq/reader.js"):
            kind = attrs.get("type") or "text/javascript"
            runs = (not self.inert and attrs.keys() <= READER_ATTRIBUTES
                    and kind.strip().lower() in SCRIPT_TYPES)
            self.unclosed = (urljoin(self.url, src).split("?")[0],
                             attrs.get("data-volume"), attrs.get("data-endpoint"), runs)
        elif self.inert:
            pass
        elif tag == "base" and attrs.get("href") is not None and not self.based:
            # Browsers use the first base only.
            self.based = True
            self.url = urljoin(self.url, attrs["href"])
        elif tag == "a" and attrs.get("href"):
            self.links.add(urljoin(self.url, attrs["href"]).split("#")[0].split("?")[0])
        elif tag == "meta" and (attrs.get("http-equiv") or "").lower() == "refresh":
            # Without another URL the page only reloads itself.
            target = re.search(r"url\s*=\s*['\"]?([^'\"]+)", attrs.get("content") or "", re.I)
            self.redirect |= bool(target) and urljoin(self.url, target[1].strip()) != self.url

    def handle_startendtag(self, tag, attrs):
        # HTML ignores the slash in <script />, so it stays open.
        self.handle_starttag(tag, attrs)
        if tag in self.CDATA_CONTENT_ELEMENTS:
            self.set_cdata_mode(tag)

    def handle_data(self, data):
        # Text here means that an unclosed include swallowed part of the page.
        if self.unclosed and data.strip():
            self.unclosed = (*self.unclosed[:-1], False)

    def handle_endtag(self, tag):
        if tag in ("noscript", "template") and self.inert:
            self.inert -= 1
        elif tag == "script" and self.unclosed:
            # Browsers never run a script that is not closed.
            self.scripts.append(self.unclosed)
            self.unclosed = None


def read_page(root, branch, name):
    page = directory(root, name)
    require(page.is_file(), f"Missing page {page}")
    parser = BookPage(SITES[branch] + name.as_posix())
    parser.feed(page.read_text(encoding="utf-8"))
    parser.close()
    return parser


def check_embed(root, branch, folder):
    """Require one working reader on the volume home and on every chapter."""
    volume = folder.parts[0]
    site = SITES[branch] + volume + "/"
    reader = (SITES[branch] + (folder / "reader.js").as_posix(), volume, ENDPOINT, True)
    home = read_page(root, branch, Path(volume) / "index.html")
    require(home.scripts == [reader], f"Unexpected reader include on {volume}/index.html")
    # The home page lists the chapters that must exist. The files on disk add
    # any chapter it does not link.
    linked = {link.removeprefix(site) for link in home.links if link.startswith(site)}
    names = linked | {path.relative_to(root / volume).as_posix() for path in (root / volume).glob("*/*.html")}
    chapters = 0
    for name in sorted(filter(CHAPTER.fullmatch, names)):
        page = read_page(root, branch, Path(volume) / name)
        # Renumbering a chapter can leave a redirect without a reader at its old
        # URL. The home page links the new one.
        if page.redirect and name not in linked:
            continue
        require(page.scripts == [reader], f"Unexpected reader include on {volume}/{name}")
        chapters += 1
    require(chapters, f"No chapter pages in {volume}")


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
    require(rollback or version != BOOTSTRAP, "Reserved bootstrap version")
    outputs = dict.fromkeys(EMBEDS, payload)
    if live:
        history = directory(root, archive(version))
        if history.exists():
            require(read_release(history)[1] == payload, "Published version is immutable")
        else:
            outputs[archive(version)] = payload

    # Preflight every path before the first write. Do not silently create an
    # empty volume tree if a book is missing or deployment paths have changed.
    paths = {}
    for folder in EMBEDS:
        try:
            check_embed(root, branch, folder)
        except (ValueError, OSError) as problem:
            # A rollback only replaces the bundles, so it cannot repair a page or
            # make it worse. Refusing would keep a bad reader on the working pages.
            if not rollback:
                raise
            print(f"::warning::Rollback continues, but this needs a book deployment: {problem}")
    if live:
        unpinned = [folder for folder in EMBEDS if not directory(root, folder / "release.json").exists()]
        if unpinned:
            require(len(unpinned) == len(EMBEDS), "Mixed pinned and unpinned volumes")
            original = unpinned_pair(directory(root, unpinned[0]))
            for folder in unpinned[1:]:
                require(unpinned_pair(directory(root, folder)) == original,
                        f"Unpinned bundles differ at {folder}")
            require(not directory(root, archive(BOOTSTRAP)).exists(), "Bootstrap archive already exists")
            original["release.json"] = json.dumps(release_manifest(BOOTSTRAP, original), indent=2).encode()
            outputs[archive(BOOTSTRAP)] = original
        elif not rollback:
            # A new promotion must leave a recoverable previous release.
            # A rollback may itself be repairing a broken active deployment.
            previous, active = read_release(directory(root, EMBEDS[0]), allow_extra=True)
            require(read_release(directory(root, archive(previous)))[1] == active,
                    "Previous release differs from archive")
            for folder in EMBEDS[1:]:
                require(read_release(directory(root, folder), allow_extra=True)[1] == active,
                        f"Inconsistent active release at {folder}")
    for output, files in outputs.items():
        directory(root, output)
        for name in FILES:
            path = directory(root, output / name)
            if path.exists() or (output in EMBEDS and name in BUNDLES):
                require(path.is_file() and path.stat().st_nlink == 1, f"Invalid destination {path}")
            paths[(output / name).as_posix()] = files[name]
    for name, contents in paths.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    git(root, "add", "--", *paths)
    staged = set(git(root, "diff", "--cached", "--name-only", "--no-renames").splitlines())
    require(staged <= paths.keys(), "Unexpected staged change")
    for name, contents in paths.items():
        blob = subprocess.check_output(["git", "-C", str(root), "show", ":" + name])
        require(blob == contents, f"Unexpected staged bytes at {name}")
    print(f"SocratiQ {version} staged for {branch}. Changed files: {sorted(staged)}")
    return version


def matches_public(root, branch, revision=None):
    query = "?revision=" + revision if revision else ""
    folders = list(EMBEDS)
    if branch == "gh-pages":
        version = json.loads((root / EMBEDS[0] / "release.json").read_bytes())["version"]
        folders.append(archive(version))
    for folder in folders:
        for name in FILES:
            path = folder / name
            data = (root / path).read_bytes()
            request = Request(SITES[branch] + path.as_posix() + query,
                              headers={"User-Agent": "MLSysBook-SocratiQ-Publish/1.0"})
            with urlopen(request, timeout=10) as response:
                if response.read(len(data) + 1) != data:
                    print(f"Waiting for {path}{query}")
                    return False
    return True


def verify_preview(package):
    """Production must use the exact bytes served on the reviewed mirror."""
    version, payload = read_release(package)
    for folder in EMBEDS:
        for name in FILES:
            request = Request(SITES["main"] + (folder / name).as_posix(),
                              headers={"Cache-Control": "no-cache"})
            with urlopen(request, timeout=15) as response:
                require(response.read(len(payload[name]) + 1) == payload[name],
                        f"Preview mismatch at {folder / name}. Publish and review the preview first.")
    print(f"Preview matches SocratiQ {version} in all volumes")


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
    revision_verified = False
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if live:
            latest = pages_api("builds/latest")
        if not live or (latest.get("commit") == revision and latest.get("status") == "built"):
            try:
                # First establish that the new deployment is reachable. Then
                # verify the URLs read by browsers, which may still be cached.
                if not revision_verified:
                    revision_verified = matches_public(root, branch, revision)
                # On live, the purge workflow starts only after this job
                # succeeds. Its read-only follow-up checks the stable URLs.
                if revision_verified and (live or matches_public(root, branch)):
                    scope = "revision URLs (stable URLs pending purge)" if live else "revision and stable URLs"
                    print(f"Verified SocratiQ {scope} at {revision}")
                    return
            except (URLError, TimeoutError) as exc:
                print(f"Waiting for deployment ({exc})")
        time.sleep(15)
    raise SystemExit(f"Deployment not verified at {revision}. Inspect Pages and CDN status.")


def verify_stable(root):
    """Read-only check after Cloudflare purges the stable asset URLs."""
    version, expected = read_release(directory(root, EMBEDS[0]), allow_extra=True)
    for folder in EMBEDS:
        require(read_release(directory(root, folder), allow_extra=True)[1] == expected,
                f"Inconsistent active release at {folder}")
    require(read_release(directory(root, archive(version)))[1] == expected,
            "Active component differs from its archive")
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            if matches_public(root, "gh-pages"):
                print(f"Verified active SocratiQ {version} at stable URLs, including the archive")
                # Last, so that a rollback on broken pages still confirms its bundles.
                for folder in EMBEDS:
                    check_embed(root, "gh-pages", folder)
                return
        except (URLError, TimeoutError) as exc:
            print(f"Waiting for stable URLs ({exc})")
        time.sleep(15)
    raise SystemExit(f"Stable URLs for SocratiQ {version} failed verification. Inspect the CDN.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "verify", "verify-stable", "verify-preview"))
    parser.add_argument("branch", choices=SITES)
    parser.add_argument("--rollback", default="")
    args = parser.parse_args()
    destination = Path("destination")
    if args.command == "stage":
        staged_version = stage(destination, args.branch, Path("component"), args.rollback)
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"version={staged_version}", file=output)
    elif args.command == "verify-preview":
        require(args.branch == "main", "Expected the dev mirror")
        verify_preview(Path("component"))
    elif args.command == "verify-stable":
        require(args.branch == "gh-pages", "Stable follow-up is for the public site")
        verify_stable(destination)
    else:
        verify(destination, args.branch)
