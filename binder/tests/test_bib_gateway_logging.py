"""The bibliography gateway never logs the secret parts of a cited URL.

2026-12-18: CodeQL (py/clear-text-logging-sensitive-data) flagged the gateway's
failure log. Authors can cite signed or authenticated links, so the query
string, fragment and user:password@ part are dropped before anything reaches
stderr, and therefore CI logs.
"""

import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binder.cli.core import bib_gateway  # noqa: E402

SECRET_URL = "https://user:pass@files.example.org/paper.pdf?X-Amz-Signature=abc123&token=s3cr3t#frag"


def test_loggable_url_keeps_only_scheme_host_and_path():
    assert bib_gateway._loggable_url(SECRET_URL) == "https://files.example.org/paper.pdf"


def test_failure_log_hides_url_secrets_in_the_label_and_the_exception(capsys):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError(f"cannot reach {SECRET_URL}")

    with patch.object(bib_gateway.urllib.request, "urlopen", refuse):
        assert bib_gateway.fetch_url(SECRET_URL) is None
    err = capsys.readouterr().err
    assert "files.example.org/paper.pdf" in err
    for secret in ("s3cr3t", "abc123", "pass@", "#frag"):
        assert secret not in err


def test_http_status_log_hides_url_secrets(capsys):
    def not_found(*args, **kwargs):
        raise urllib.error.HTTPError(SECRET_URL, 404, "Not Found", {}, None)

    with patch.object(bib_gateway.urllib.request, "urlopen", not_found):
        assert bib_gateway.fetch_url(SECRET_URL) is None
    err = capsys.readouterr().err
    assert "HTTP 404" in err and "s3cr3t" not in err
