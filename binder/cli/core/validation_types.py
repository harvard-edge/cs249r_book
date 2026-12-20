"""Shared validation result types and inline-Python / citation scanning helpers.

Lives in ``cli/core/`` with zero imports from ``cli/checks/`` or
``cli/commands/`` so check modules and ``commands/validate.py`` share the
exact same ``ValidationIssue`` / ``ValidationRunResult`` classes and pure
regex/span helpers in a strictly acyclic dependency graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _check_catalog():
    """Return the central check catalog (binder/cli/data/check_catalog.yaml)."""
    try:
        from .catalog import get_check_catalog
    except ImportError:  # pragma: no cover - alternate import layouts
        try:
            from core.catalog import get_check_catalog
        except ImportError:
            try:
                from cli.core.catalog import get_check_catalog
            except ImportError:
                from binder.cli.core.catalog import get_check_catalog
    return get_check_catalog()


@dataclass
class ValidationIssue:
    """One finding reported by a check scope.

    ``severity`` defaults to ``error``. ``context`` carries the offending source snippet;
    ``suggestion``, ``rule_doc``, and ``auto_fix_cmd`` are optional and serialized only when set.
    """

    file: str
    line: int
    code: str
    message: str
    severity: str = "error"
    context: str = ""
    suggestion: str = ""
    rule_doc: str = ""
    auto_fix_cmd: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return the issue as a JSON-ready dict, omitting empty optional fields."""
        payload = {
            "file": self.file,
            "line": self.line,
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "context": self.context,
        }
        if self.suggestion:
            payload["suggestion"] = self.suggestion
        if self.rule_doc:
            payload["rule_doc"] = self.rule_doc
        if self.auto_fix_cmd:
            payload["auto_fix_cmd"] = self.auto_fix_cmd
        return payload

    @classmethod
    def from_template(
        cls,
        code: str,
        file: str,
        line: int,
        message: Optional[str] = None,
        context: str = "",
        suggestion: Optional[str] = None,
        severity: str = "error",
        rule_doc: Optional[str] = None,
        auto_fix_cmd: Optional[str] = None,
        **kwargs: Any,
    ) -> "ValidationIssue":
        """Construct a ValidationIssue using the central CheckCatalog template.

        If message or suggestion are not supplied, they are populated from the central
        ``check_catalog.yaml`` template. Any extra keyword arguments format message or
        suggestion templates.
        """
        err_def = _check_catalog().get_error(code)

        final_msg = message
        if not final_msg:
            final_msg = (
                err_def.message_template
                if (err_def and err_def.message_template)
                else (err_def.trigger if err_def else code)
            )
        if kwargs and final_msg:
            try:
                final_msg = final_msg.format(**kwargs)
            except (KeyError, IndexError, ValueError):
                pass  # template needs fields the caller did not pass; keep it raw

        final_sug = suggestion
        if final_sug is None and err_def:
            final_sug = err_def.suggestion_template or err_def.fix
            if kwargs and final_sug:
                try:
                    final_sug = final_sug.format(**kwargs)
                except (KeyError, IndexError, ValueError):
                    pass  # template needs fields the caller did not pass; keep it raw

        final_rule_doc = rule_doc if rule_doc is not None else (err_def.rule_doc if err_def else "")
        final_auto_fix = auto_fix_cmd if auto_fix_cmd is not None else (err_def.auto_fix_cmd if err_def else "")

        return cls(
            file=file,
            line=line,
            code=code,
            message=final_msg or code,
            severity=severity,
            context=context,
            suggestion=final_sug or "",
            rule_doc=final_rule_doc,
            auto_fix_cmd=final_auto_fix,
        )


@dataclass
class ValidationRunResult:
    """Outcome of one check scope: its issues, files checked, and elapsed time."""

    name: str
    description: str
    files_checked: int
    issues: List[ValidationIssue]
    elapsed_ms: int
    # Where the run came from, for "rerun just this" hints. Not serialized.
    group: str = field(default="", compare=False)
    scope: str = field(default="", compare=False)

    @property
    def passed(self) -> bool:
        """True when the run reported no issues; warnings count as issues."""
        return len(self.issues) == 0

    def to_dict(self) -> Dict[str, Any]:
        """Return the run as a JSON-ready dict with pass state, issue count, and issues."""
        return {
            "name": self.name,
            "description": self.description,
            "files_checked": self.files_checked,
            "passed": self.passed,
            "issue_count": len(self.issues),
            "elapsed_ms": self.elapsed_ms,
            "issues": [issue.to_dict() for issue in self.issues],
        }


INLINE_REF_PATTERN = re.compile(r"`\{python\}\s+(\w+(?:\.\w+)?)`")
INLINE_EXPR_PATTERN = re.compile(r"`\{python\}\s+([^`]+?)`")
CELL_START_PATTERN = re.compile(r"^```\{python\}|^```python")
CELL_END_PATTERN = re.compile(r"^```\s*$")
ASSIGN_PATTERN = re.compile(r"^([A-Za-z_]\w*)\s*=")
# Tuple unpacking: "a, b = ..." — captures all names on the left side
TUPLE_ASSIGN_PATTERN = re.compile(r"^((?:[A-Za-z_]\w*\s*,\s*)+[A-Za-z_]\w*)\s*=")
CLASS_DEF_PATTERN = re.compile(r"^class\s+(\w+)\s*[:(]")
GRID_TABLE_SEP_PATTERN = re.compile(r"^\+[-:=+]+\+$")
# NOTE: The old LATEX_INLINE_PATTERN regex could treat the closing `$` of one
# math span as the opening `$` of the next, producing false positives on lines
# such as `$P_0$: `{python} x_str`. $P_t$`. Use a scanner so only actual
# `$...$` and `\(...\)` spans are checked for inline Python.


def _is_escaped(text: str, idx: int) -> bool:
    """True when the character at ``idx`` follows an odd number of backslashes."""
    backslashes = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return backslashes % 2 == 1


def _inline_math_spans(text: str) -> List[str]:
    """Return inline math spans from one Markdown source line."""
    spans: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(r"\(", i) and not _is_escaped(text, i):
            end = text.find(r"\)", i + 2)
            if end == -1:
                i += 2
                continue
            spans.append(text[i:end + 2])
            i = end + 2
            continue

        if text[i] == "$" and not _is_escaped(text, i):
            if (i + 1 < n and text[i + 1] == "$") or (i > 0 and text[i - 1] == "$"):
                i += 1
                continue
            j = i + 1
            while j < n:
                if text[j] == "$" and not _is_escaped(text, j):
                    if (j + 1 < n and text[j + 1] == "$") or text[j - 1] == "$":
                        j += 1
                        continue
                    spans.append(text[i:j + 1])
                    i = j + 1
                    break
                j += 1
            else:
                i += 1
            continue

        i += 1
    return spans


def _inline_python_math_spans(text: str) -> List[str]:
    """Return the inline math spans on a line that contain inline Python."""
    return [span for span in _inline_math_spans(text) if "{python}" in span]


LATEX_OPERATOR_AFTER_PATTERN = re.compile(
    r"\s*\$\\(times|approx|ll|gg|mu|le|ge|neq|pm|cdot|div)"
)
CANONICAL_INLINE_SUFFIXES = ("_str", "_math", "_eq", "_frac")


def _inline_python_latex_operator_warnings(text: str) -> List[str]:
    """Refs adjacent to LaTeX operators without a canonical display suffix."""
    refs: List[str] = []
    for match in INLINE_EXPR_PATTERN.finditer(text):
        after = text[match.end():]
        if not LATEX_OPERATOR_AFTER_PATTERN.match(after):
            continue
        expr = match.group(1).strip()
        name = expr.split("[", 1)[0].split("(", 1)[0].strip()
        final = name.split(".")[-1]
        if not final.endswith(CANONICAL_INLINE_SUFFIXES):
            refs.append(match.group(0))
    return refs


# A bibliography citation begins at a token boundary. The negative lookbehind
# prevents MakeIndex sort/display separators such as
# ``\index{DAM Taxonomy@D·A·M Taxonomy}`` from being read as bare citations.
CITATION_REF_PATTERN = re.compile(r"(?<![A-Za-z0-9])@([A-Za-z0-9_:\-.]+)")
CITATION_BRACKET_PATTERN = re.compile(r"\[-?@[A-Za-z0-9_:\-.]+(?:;\s*-?@[A-Za-z0-9_:\-.]+)*\]")

EXCLUDED_CITATION_PREFIXES = (
    "fig-", "tbl-", "sec-", "eq-", "lst-", "alg-", "algo-", "ch-", "nb-",
    "Fig-", "Tbl-", "Sec-", "Eq-", "Lst-", "Alg-", "Algo-",
)

__all__ = [
    "ASSIGN_PATTERN",
    "CANONICAL_INLINE_SUFFIXES",
    "CELL_END_PATTERN",
    "CELL_START_PATTERN",
    "CITATION_BRACKET_PATTERN",
    "CITATION_REF_PATTERN",
    "CLASS_DEF_PATTERN",
    "EXCLUDED_CITATION_PREFIXES",
    "GRID_TABLE_SEP_PATTERN",
    "INLINE_EXPR_PATTERN",
    "INLINE_REF_PATTERN",
    "LATEX_OPERATOR_AFTER_PATTERN",
    "TUPLE_ASSIGN_PATTERN",
    "ValidationIssue",
    "ValidationRunResult",
    "_check_catalog",
    "_inline_math_spans",
    "_inline_python_latex_operator_warnings",
    "_inline_python_math_spans",
    "_is_escaped",
]
