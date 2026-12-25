"""Request a GitHub Pages build when necessary and verify the public taxonomy.

Purpose:
    Trigger a Pages build via ``gh api`` if the latest build does not match
    the pushed ``destination`` commit, then poll ``mlsysbook.ai/taxonomy/``
    until the published page, manifest, checksum, and standalone ZIP match the
    deployed ``dist/`` bytes (allowing only a bounded Cloudflare analytics
    beacon in ``index.html``).

Called by:
    - .github/workflows/taxonomy-publish-live.yml
    - .github/scripts/test_taxonomy_delivery.py (unit tests)

Inputs / Env:
    - ``GITHUB_REPOSITORY`` (required): ``owner/repo`` for Pages API calls
    - Expects ``destination/`` Git checkout and ``dist/`` directory in cwd
    - Requires authenticated ``gh`` CLI

Outputs / Exit codes:
    - Prints verification confirmation to stdout
    - 0: Public taxonomy verified at the destination commit
    - Non-zero (``SystemExit``): Verification timed out after 600s
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PUBLIC = "https://mlsysbook.ai/taxonomy/"


# Cloudflare Web Analytics can insert a single beacon before the closing
# body tag. Match its markup narrowly so other HTML changes still fail.
_BEACON = re.compile(
    rb'<script (?:type="module"|defer) '
    rb'src="https://static\.cloudflareinsights\.com/beacon\.min\.js/v[0-9a-f]+" '
    rb'integrity="sha512-[A-Za-z0-9+/=]+" '
    rb"data-cf-beacon='\{[^'<>\r\n]*\}' "
    rb'crossorigin="anonymous"></script>\r?\n(?=</body>)'
)


def pages_api(path: str, method: str = "GET") -> dict:
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/pages/{path}"
    return json.loads(
        subprocess.check_output(["gh", "api", "--method", method, endpoint])
    )


def matches_public(dist: Path, revision: str) -> bool:
    """Check the public page, manifest, checksum and archive without sending credentials."""
    for name in (
        "downloads/manifest.json",
        "standalone-site.zip.sha256",
        "index.html",
        "standalone-site.zip",
    ):
        expected = (dist / name).read_bytes()
        # The public CDN rejects urllib's anonymous default client.
        request = Request(
            f"{PUBLIC}{name}?revision={revision}",
            headers={"User-Agent": "MLSysBook-Taxonomy-Publish/1.0 (+https://github.com/harvard-edge/cs249r_book)"},
        )
        with urlopen(request, timeout=10) as response:
            # Allow bounded room for the beacon only on the HTML response.
            limit = len(expected) + (4096 if name == "index.html" else 0)
            actual = response.read(limit + 1)
            if len(actual) > limit:
                return False
            if name == "index.html" and actual != expected:
                actual = _BEACON.sub(b"", actual, count=1)
            if actual != expected:
                return False
    return True


def verify(dist: Path, revision: str) -> None:
    """Require successful publication of the destination commit before reporting success."""
    latest = pages_api("builds/latest")
    if latest.get("commit") != revision or latest["status"] == "errored":
        pages_api("builds", "POST")
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        result = pages_api("builds/latest")
        if result.get("commit") == revision and result["status"] == "built":
            try:
                if matches_public(dist, revision):
                    print(f"Verified both taxonomy editions at {revision}")
                    return
            except (URLError, TimeoutError) as exc:
                print(f"Waiting for the public downloads ({exc})")
        time.sleep(15)
    raise SystemExit(f"Unable to verify the public taxonomy at {revision}")


if __name__ == "__main__":
    destination = subprocess.check_output(
        ["git", "-C", "destination", "rev-parse", "HEAD"], text=True
    ).strip()
    verify(Path("dist"), destination)
