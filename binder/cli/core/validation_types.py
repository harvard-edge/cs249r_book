"""What a check reports: one ``ValidationIssue`` per problem, and one ``ValidationRunResult``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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
        from binder.cli.core.catalog import get_check_catalog

        err_def = get_check_catalog().get_error(code)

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
