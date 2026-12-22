"""Check the approval and revision guards shared by both live release workflows."""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / "socratiq/scripts/release_guard.sh"
WORKFLOWS = ROOT / ".github/workflows"
SHA = "a" * 40

REVIEWER = {"type": "User", "reviewer": {"login": "reviewer"}}
BRANCHES = {"protected_branches": False, "custom_branch_policies": True}


def environment(reviewers=(REVIEWER,), no_self_review=True, branches=BRANCHES):
    rule = {"type": "required_reviewers", "prevent_self_review": no_self_review,
            "reviewers": list(reviewers)}
    return {"protection_rules": [rule], "deployment_branch_policy": branches}


class ReleaseGuard(unittest.TestCase):
    def run_guard(self, *args, response, status=0):
        """Run the real script against a stand-in `gh` that returns one response."""
        with tempfile.TemporaryDirectory() as folder:
            body = Path(folder, "response.json")
            body.write_text(json.dumps(response))
            calls = Path(folder, "calls")
            gh = Path(folder, "gh")
            gh.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\ncat "{body}"\nexit {status}\n')
            gh.chmod(0o755)
            result = subprocess.run(
                ["bash", GUARD, *args], capture_output=True, text=True,
                env={"PATH": f"{folder}:{os.environ['PATH']}",
                     "GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": SHA})
            return result, calls.read_text() if calls.exists() else ""

    def test_protected_environment_passes(self):
        result, calls = self.run_guard("approval", "live", response=environment())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("repos/owner/repo/environments/live", calls)

    def test_unprotected_environments_stop_the_release(self):
        cases = {
            "missing environment": ({"message": "Not Found"}, 1),
            "failed request with a valid body": (environment(), 1),
            "no rules": ({"protection_rules": [], "deployment_branch_policy": BRANCHES}, 0),
            "no reviewers": (environment(reviewers=()), 0),
            "self-review allowed": (environment(no_self_review=False), 0),
            "any branch": (environment(branches=None), 0),
        }
        for name, (response, status) in cases.items():
            with self.subTest(name):
                result, _ = self.run_guard("approval", "live", response=response, status=status)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::", result.stdout)

    def test_only_the_current_main_commit_may_deploy(self):
        for sha, status, allowed in ((SHA, 0, True), ("b" * 40, 0, False), (SHA, 1, False)):
            with self.subTest(sha=sha[0], status=status):
                result, _ = self.run_guard("current", "main", response={"object": {"sha": sha}}, status=status)
                self.assertEqual(result.returncode == 0, allowed, result.stdout + result.stderr)

    def test_unknown_or_incomplete_commands_fail(self):
        for args in ((), ("approval",), ("current",), ("other", "x")):
            with self.subTest(args=args):
                result, calls = self.run_guard(*args, response=environment())
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(calls, "")


# A rollback checks out only the scripts and tests, not the workflow files.
@unittest.skipUnless(WORKFLOWS.is_dir(), "Workflow files are not in this checkout")
class LiveWorkflows(unittest.TestCase):
    def test_guards_run_before_anything_reaches_readers(self):
        cases = (
            ("socratiq-browser-publish-live.yml", "socratiq-browser-production", "deploy_push.sh gh-pages"),
            ("socratiq-publish-live.yml", "socratiq-production", "wrangler deploy --config"),
        )
        for name, target, push in cases:
            with self.subTest(name):
                before, deploy = (WORKFLOWS / name).read_text().split("\n  deploy:\n")
                self.assertRegex(before, rf"release_guard\.sh approval {target}\n")
                self.assertRegex(deploy, rf"environment:\s+(?:name: )?{target}\n")
                self.assertRegex(before, r"actions: read")
                current = deploy.index("release_guard.sh current main")
                self.assertLess(current, deploy.index(push))
                # The approval check must gate the job, not run beside it.
                job = re.findall(r"^  (\w+):$", before[:before.index("release_guard.sh approval")], re.M)[-1]
                self.assertRegex(deploy, rf"needs: .*\b{job}\b")


if __name__ == "__main__":
    unittest.main()
