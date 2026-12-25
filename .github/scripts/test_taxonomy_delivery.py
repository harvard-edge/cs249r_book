"""Exercise the taxonomy publication boundary in temporary file-only Git repos.

Purpose:
    Verify StaffML sparse-checkout assumptions, ``package_taxonomy_site.py``
    resource localization, ``deploy-taxonomy.sh`` archive retention and
    concurrent-push retries, and ``taxonomy_pages.py`` public byte/beacon
    verification.

Called by:
    - .github/workflows/taxonomy-validate-dev.yml (pytest)

Inputs / Env:
    - Runs under ``pytest`` with temporary directories (``tmp_path``) and
      ``monkeypatch``; copies ``site/scripts/retain_taxonomy_archives.py`` into
      the temp workspace

Outputs / Exit codes:
    - Standard pytest pass/fail exit codes (0 when all tests pass)
"""

import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parent


def write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


@pytest.mark.parametrize("workflow", ["staffml-validate-dev", "staffml-validate-vault"])
def test_staffml_builds_can_resolve_book_links(workflow):
    """The vocabulary stands alone, but StaffML also resolves chapter titles."""
    config = yaml.safe_load((SCRIPTS.parent / "workflows" / f"{workflow}.yml").read_text())
    jobs = [
        job["steps"]
        for job in config["jobs"].values()
        if any("vault build " in step.get("run", "") for step in job.get("steps", []))
    ]
    assert jobs
    for steps in jobs:
        checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout@"))
        paths = checkout.get("with", {}).get("sparse-checkout", "").splitlines()
        if paths:
            assert "/taxonomy/" in paths
            assert "/books/vol[1-4]/[0-9][0-9]_*/*.qmd" in paths


def test_relocate_resources(tmp_path):
    """Keep the landing page's files out of the deployed tree."""
    site = tmp_path / "taxonomy"
    write(tmp_path / "assets/logo.svg", "logo")
    write(tmp_path / "assets/unrelated.svg", "other")
    write(tmp_path / "site_libs/ui.css", "style")
    write(tmp_path / "site_libs/font.woff", "font")
    write(
        site / "index.html", '<img src="../assets/logo.svg?v=2"><!-- edition-note -->'
    )
    write(
        site / "nested/index.html",
        '<link href="/site_libs/ui.css#x"><a href="../../vol1/">',
    )
    subprocess.run(
        [sys.executable, SCRIPTS / "package_taxonomy_site.py", tmp_path], check=True
    )
    page = (site / "index.html").read_text()
    assert '<img src="assets/logo.svg?v=2">' in page
    assert 'href="standalone-site.zip"' in page
    assert 'href="standalone-site.zip.sha256"' in page
    assert "<!-- edition-note -->" not in page
    assert (
        site / "nested/index.html"
    ).read_text() == '<link href="../site_libs/ui.css#x"><a href="../../vol1/">'
    assert (site / "site_libs/font.woff").is_file()
    assert (site / "assets/logo.svg").is_file()
    assert not (site / "assets/unrelated.svg").exists()


def archive(site: Path, value: str) -> Path:
    path = (
        site
        / "releases"
        / f"mlsys-taxonomy-0.4-draft-{sha256(value.encode()).hexdigest()}.zip"
    )
    write(path, value)
    return path


@pytest.mark.parametrize("branch", ["main", "gh-pages"])
def test_publish_isolated_subtree(tmp_path, monkeypatch, branch):
    """Retry after a competing landing-page update without losing archives."""
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("GITHUB_SHA", "source-revision")
    helper = Path("site/scripts/retain_taxonomy_archives.py")
    (tmp_path / helper.parent).mkdir(parents=True)
    shutil.copyfile(SCRIPTS.parents[1] / helper, tmp_path / helper)

    def git(directory, *args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
                *args,
            ],
            cwd=directory,
            text=True,
        ).strip()

    git(tmp_path, "init", "--bare", "-b", branch, "mirror")
    git(tmp_path, "clone", "mirror", "landing")
    landing = tmp_path / "landing"
    write(landing / "taxonomy/stale.html", "remove")
    write(landing / "site_libs/ui.css", "landing")
    git(landing, "add", ".")
    git(landing, "commit", "-m", "initial state")
    git(landing, "push", "origin", branch)
    git(tmp_path, "clone", "mirror", "destination")
    destination = tmp_path / "destination"
    write(landing / "index.html", "new homepage")
    retained = archive(landing / "taxonomy", "previous version")
    git(landing, "add", ".")
    git(landing, "commit", "-m", "concurrent update")
    git(landing, "push", "origin", branch)

    stage = tmp_path / "dist"
    new = archive(stage, "new version")
    for path in (
        "index.html",
        "volume-maps.html",
        "site_libs/ui.css",
    ):
        write(stage / path, "taxonomy")
    manifest = "downloads/manifest.json"
    download = "downloads/mlsys-taxonomy.json"
    write(stage / download, "{}")
    metadata = {
        "content_revision": "current",
        "files": {"mlsys-taxonomy.json": sha256(b"{}").hexdigest()},
    }
    write(stage / manifest, json.dumps(metadata))
    with ZipFile(stage / "standalone-site.zip", "w") as bundle:
        bundle.writestr("index.html", "portable explorer")
        bundle.write(stage / manifest, manifest)
        bundle.write(stage / download, download)
    digest = sha256((stage / "standalone-site.zip").read_bytes()).hexdigest()
    write(stage / "standalone-site.zip.sha256", digest + "  standalone-site.zip\n")
    command = ["bash", SCRIPTS / "deploy-taxonomy.sh", branch]
    subprocess.run(command, check=True)
    published = git(tmp_path / "mirror", "rev-parse", branch)
    assert published == git(destination, "rev-parse", "HEAD")
    assert (destination / "site_libs/ui.css").read_text() == "landing"
    assert (destination / "index.html").read_text() == "new homepage"
    assert (destination / "taxonomy/site_libs/ui.css").read_text() == "taxonomy"
    assert not (destination / "taxonomy/stale.html").exists()
    assert (destination / "taxonomy/releases" / retained.name).is_file()
    assert (destination / "taxonomy/releases" / new.name).is_file()
    subprocess.run(command, check=True)
    write(stage / download, "tampered")
    assert subprocess.run(command, check=False).returncode != 0
    write(stage / download, "{}")
    write(stage / manifest, json.dumps(dict(metadata, content_revision="stale")))
    assert subprocess.run(command, check=False).returncode != 0
    write(stage / manifest, json.dumps(metadata))
    # A new checksum alone cannot make a data-only archive a working site.
    with ZipFile(stage / "standalone-site.zip", "w") as bundle:
        bundle.write(stage / manifest, manifest)
        bundle.write(stage / download, download)
    digest = sha256((stage / "standalone-site.zip").read_bytes()).hexdigest()
    write(stage / "standalone-site.zip.sha256", digest + "  standalone-site.zip\n")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode and "Missing standalone explorer entry page" in result.stderr
    write(stage / "standalone-site.zip", "corruption")
    assert subprocess.run(command, check=False).returncode != 0
    assert published == git(tmp_path / "mirror", "rev-parse", branch)


def test_pages_waits_for_public_files(tmp_path, monkeypatch):
    """A Git push or a previous successful Pages build alone cannot pass."""
    import taxonomy_pages as pages

    calls = []
    replies = iter(
        [
            {"commit": "old", "status": "built"},
            {"status": "queued"},
            {"commit": "new", "status": "building"},
            {"commit": "new", "status": "built"},
            {"commit": "new", "status": "built"},
        ]
    )

    def api(path, method="GET"):
        calls.append((path, method))
        return next(replies)

    visible = iter([False, True])
    monkeypatch.setattr(pages, "pages_api", api)
    monkeypatch.setattr(pages, "matches_public", lambda *_: next(visible))
    monkeypatch.setattr(pages.time, "sleep", lambda _: None)
    pages.verify(tmp_path, "new")
    assert calls.count(("builds", "POST")) == 1
    assert next(visible, None) is None


def test_pages_rejects_stale_downloads(tmp_path, monkeypatch):
    from io import BytesIO
    import taxonomy_pages as pages

    write(tmp_path / "downloads/manifest.json", "checked")
    write(tmp_path / "standalone-site.zip.sha256", "current")
    write(tmp_path / "index.html", "index")
    write(tmp_path / "standalone-site.zip", "archive")
    responses = iter([b"checked", b"old", b"checked", b"current", b"index", b"archive"])

    def read_public(request, timeout):
        assert request.full_url.startswith(pages.PUBLIC)
        assert request.full_url.endswith("?revision=abc")
        assert request.get_header("User-agent").startswith("MLSysBook-Taxonomy-Publish/")
        assert not request.has_header("Authorization")
        return BytesIO(next(responses))

    monkeypatch.setattr(pages, "urlopen", read_public)
    assert not pages.matches_public(tmp_path, "abc")
    assert pages.matches_public(tmp_path, "abc")


def test_pages_allows_only_the_cdn_beacon_in_html(tmp_path, monkeypatch):
    """Serve identical bytes except for one recognized analytics tag."""
    from io import BytesIO
    import taxonomy_pages as pages

    index = b"<body>Taxonomy\n</body></html>"
    beacon = (
        b'<script type="module" src="https://static.cloudflareinsights.com/beacon.min.js/v123abc" '
        b'integrity="sha512-aBc+2/==" data-cf-beacon=\'{"version":"1"}\' '
        b'crossorigin="anonymous"></script>\n'
    )
    files = {
        "downloads/manifest.json": b"manifest",
        "standalone-site.zip.sha256": b"checksum",
        "index.html": index,
        "standalone-site.zip": b"archive",
    }
    for name, data in files.items():
        write(tmp_path / name, data.decode())

    def read_public(request, timeout):
        name = request.full_url.removeprefix(pages.PUBLIC).split("?")[0]
        return BytesIO(files[name])

    monkeypatch.setattr(pages, "urlopen", read_public)
    served = index.replace(b"</body>", beacon + b"</body>")
    files["index.html"] = served
    assert pages.matches_public(tmp_path, "abc")
    for changed in (
        served.replace(b"Taxonomy", b"Stale"),
        served.replace(b"static.cloudflareinsights.com", b"other.example"),
        served.replace(beacon, beacon * 2),
        served.replace(beacon, b"<script>unexpected()</script>" + beacon),
        served.replace(b"</script>", b" unexpected()</script>"),
        beacon + index,
        index + b"x" * 5000,
    ):
        files["index.html"] = changed
        assert not pages.matches_public(tmp_path, "abc")
    files["index.html"] = served
    files["standalone-site.zip"] += b"extra"
    assert not pages.matches_public(tmp_path, "abc")
