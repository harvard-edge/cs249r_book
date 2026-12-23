"""Ask the web whether a link works and whether a DOI is registered."""

from __future__ import annotations

import re
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional, TypeVar
from urllib.parse import quote

import certifi

# Every site we contact sees this. It names the tool, never a person.
USER_AGENT = "mlsysbook-binder/1.0 (+https://mlsysbook.ai)"
_CERTIFICATES = ssl.create_default_context(cafile=certifi.where())
# Some sites refuse HEAD but answer GET, so these replies are worth a second request.
_RETRY_WITH_GET = {400, 401, 403, 404, 405, 410, 501}

Item = TypeVar("Item")
Answer = TypeVar("Answer")


def _request(url: str, method: str, timeout: int) -> int:
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout, context=_CERTIFICATES) as reply:
        return reply.status


def status_of(url: str) -> tuple[Optional[int], str]:
    """Return ``(HTTP status, "")``, or ``(None, reason)`` if the site did not answer."""
    reason = ""
    for method in ("HEAD", "GET"):
        try:
            return _request(url, method, timeout=25), ""
        except urllib.error.HTTPError as exc:
            if method == "GET" or exc.code not in _RETRY_WITH_GET:
                return exc.code, ""
        except (OSError, ValueError) as exc:  # no connection, a timeout, or a malformed URL
            reason = type(exc).__name__
    return None, reason


def bare_doi(doi: str) -> str:
    """Return a DOI without a ``https://doi.org/`` in front."""
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.IGNORECASE)


def why_not_registered(doi: str) -> str:
    """Return why Crossref or DataCite does not know a DOI, or an empty string if one does."""
    if doi.lower().startswith("10.48550/arxiv."):
        url = f"https://api.datacite.org/dois/{quote(doi)}"
    else:
        url = f"https://api.crossref.org/works/{quote(doi)}"
    try:
        _request(url, "GET", timeout=10)
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except (OSError, ValueError) as exc:
        return str(exc)
    return ""


def ask_each(ask: Callable[[Item], Answer], items: Iterable[Item]) -> list[Answer]:
    """Ask about several items at a time, and return the answers in order."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(ask, items))
