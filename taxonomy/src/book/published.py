"""Check passage anchors against a pinned copy of the published chapters."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..common import SITE_URL, ConceptGraphError


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and (key == "id" or (tag == "a" and key == "name")):
                self.names.add(value)


class PublishedChapters:
    """Read each chapter once per release. Never request pages over the network."""

    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self._pages: dict[Path, set[str]] = {}
        self._deferred: set[str] = set()

    def __call__(self, url: str) -> bool:
        parsed = urlsplit(url)
        path = (self.root / unquote(parsed.path).lstrip("/")).resolve()
        if (not url.startswith(SITE_URL + "/") or not parsed.fragment
                or not path.is_relative_to(self.root) or path.suffix != ".html"):
            raise ConceptGraphError(f"Invalid chapter passage URL: {url}")
        if path not in self._pages:
            # A missing page can indicate a partial checkout. Fail the release
            # rather than dropping a whole chapter's links without review.
            if not path.is_file():
                raise ConceptGraphError(f"Published chapter is missing: {parsed.path}")
            parser = _Anchors()
            parser.feed(path.read_text(encoding="utf-8"))
            parser.close()
            self._pages[path] = parser.names
        if unquote(parsed.fragment) in self._pages[path]:
            return True
        if url not in self._deferred:
            print(f"Deferring passage until its section is published: {url}")
            self._deferred.add(url)
        return False
