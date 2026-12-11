"""Check generated API member links against IDs on their rendered HTML pages."""

import os
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import yaml


class ApiPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "a" and values.get("href") and "#" in values["href"]:
            if unquote(urlsplit(values["href"]).fragment).startswith("mlsysim."):
                self.links.add(values["href"])


def check_rendered(root, site_url):
    """Return the count checked and any missing page/fragment pairs."""
    root_url = site_url.rstrip("/") + "/"
    ids = {}
    links = []
    for path in root.rglob("*.html"):
        relative = path.relative_to(root)
        if "site_libs" in relative.parts:
            continue
        source = urljoin(root_url, relative.as_posix())
        page = ApiPage()
        page.feed(path.read_text(encoding="utf-8"))
        ids[source] = page.ids
        for href in sorted(page.links):
            target, fragment = urljoin(source, href).split("#", 1)
            if target.startswith(root_url):
                links.append((relative, href, target.split("?", 1)[0], unquote(fragment)))

    errors = [f"{source}: {href}" for source, href, target, fragment in links
              if fragment not in ids.get(target, set())]
    if not (root / "api/index.html").is_file() or not links:
        errors.append("No generated API reference or member links found.")
    return len(links), errors


def main():
    if "QUARTO_PROJECT_OUTPUT_DIR" in os.environ and os.environ.get("QUARTO_PROJECT_RENDER_ALL") != "1":
        return 0
    docs = Path(__file__).resolve().parents[1]
    output = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", docs / "_build"))
    config = yaml.safe_load((docs / "_quarto.yml").read_text(encoding="utf-8"))
    count, errors = check_rendered(output, config["website"]["site-url"])
    if errors:
        print("Rendered API link check failed:\n" + "\n".join(errors), file=sys.stderr)
        return 1
    print(f"Rendered API member links checked: {count}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
