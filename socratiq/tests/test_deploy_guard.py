"""Check the approval and revision guards shared by both live release workflows."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / "socratiq/scripts/release_guard.sh"
WORKFLOWS = ROOT / ".github/workflows"
SHA = "a" * 40

PROTECTED = {
    "protection_rules": [{"type": "required_reviewers", "prevent_self_review": True,
                          "reviewers": [{"type": "User", "reviewer": {"login": "reviewer"}}]}],
    "deployment_branch_policy": {"protected_branches": False, "custom_branch_policies": True},
}
MAIN_ONLY = {"branch_policies": [{"type": "branch", "name": "main"}]}
ENVIRONMENT = "api repos/owner/repo/environments/live"
POLICIES = ENVIRONMENT + "/deployment-branch-policies"
MAIN_TIP = "api repos/owner/repo/git/ref/heads/main"


def changed(rule=None, policy=None):
    """The protected environment with one rule field or the branch policy replaced."""
    rules = [{**PROTECTED["protection_rules"][0], **(rule or {})}]
    return {"protection_rules": rules,
            "deployment_branch_policy": PROTECTED["deployment_branch_policy"] if policy is None else policy}


class ReleaseGuard(unittest.TestCase):
    def run_guard(self, *args, responses=None):
        """Run the real script with a stand-in `gh` that knows only `responses`.

        Any other request fails, so a changed API path fails the test.
        """
        with tempfile.TemporaryDirectory() as folder:
            gh = Path(folder, "gh")
            gh.write_text(f"#!{sys.executable}\nimport sys\nresponses = {responses or {}!r}\n"
                          "body, status = responses.get(' '.join(sys.argv[1:]), ('{}', 1))\n"
                          "print(body)\nsys.exit(status)\n")
            gh.chmod(0o755)
            return subprocess.run(
                ["bash", GUARD, *args], capture_output=True, text=True,
                env={"PATH": f"{folder}:{os.environ['PATH']}",
                     "GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": SHA})

    def approval(self, environment=PROTECTED, policies=MAIN_ONLY, status=0, policy_status=0):
        return self.run_guard("approval", "live", responses={
            ENVIRONMENT: (json.dumps(environment), status),
            POLICIES: (json.dumps(policies), policy_status)})

    def test_protected_environment_passes(self):
        result = self.approval()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unprotected_environments_stop_the_release(self):
        branch = MAIN_ONLY["branch_policies"][0]
        cases = {
            "missing environment": {"environment": {"message": "Not Found"}, "status": 1},
            "failed request with a valid body": {"status": 1},
            "no rules": {"environment": {**PROTECTED, "protection_rules": []}},
            "another rule type": {"environment": changed({"type": "wait_timer"})},
            "no reviewers": {"environment": changed({"reviewers": []})},
            "self-review allowed": {"environment": changed({"prevent_self_review": False})},
            "any branch": {"environment": {**PROTECTED, "deployment_branch_policy": None}},
            "empty branch policy": {"environment": changed(policy={})},
            "any protected branch": {"environment": changed(
                policy={"protected_branches": True, "custom_branch_policies": False})},
            "no allowed branch listed": {"policies": {"branch_policies": []}},
            "another branch": {"policies": {"branch_policies": [branch, {"type": "branch", "name": "*"}]}},
            "only another branch": {"policies": {"branch_policies": [{"type": "branch", "name": "dev"}]}},
            "a tag named main": {"policies": {"branch_policies": [{"type": "tag", "name": "main"}]}},
            "unreadable branch rules": {"policy_status": 1},
        }
        for name, case in cases.items():
            with self.subTest(name):
                result = self.approval(**case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::", result.stdout)

    def test_only_the_current_main_commit_may_deploy(self):
        for sha, status, allowed in ((SHA, 0, True), ("b" * 40, 0, False), (SHA, 1, False)):
            with self.subTest(sha=sha[0], status=status):
                result = self.run_guard("current", "main", responses={
                    MAIN_TIP: (json.dumps({"object": {"sha": sha}}), status)})
                self.assertEqual(result.returncode == 0, allowed, result.stdout + result.stderr)

    def test_unknown_or_incomplete_commands_fail(self):
        for args in ((), ("approval",), ("current",), ("other", "x")):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_guard(*args).returncode, 0)


# Changing when a live job may run needs a matching, reviewed change here.
BROWSER_CONDITION = (
    "!cancelled() && needs.confirm.result == 'success' && "
    "((inputs.rollback == '' && needs.guard.result == 'success' && "
    "needs.guard.outputs.gate_status == 'ok' && needs.build.result == 'success') || "
    "(inputs.rollback != '' && needs.guard.result == 'skipped' && "
    "needs.build.result == 'skipped'))")
GATEWAY_CONDITION = (
    "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' "
    "&& inputs.confirm == 'PUBLISH'")


# A rollback checks out only the scripts and tests, not the workflow files.
@unittest.skipUnless(WORKFLOWS.is_dir(), "Workflow files are not in this checkout")
class LiveWorkflows(unittest.TestCase):
    def guard_step(self, job, command):
        """Return the position of an unconditional guard step that can fail the job."""
        run = "bash socratiq/scripts/release_guard.sh " + command
        found = [i for i, step in enumerate(job["steps"]) if step.get("run", "").strip() == run]
        self.assertTrue(found, f"Missing step: {run}")
        step = job["steps"][found[-1]]
        self.assertLessEqual(set(step), {"name", "env", "run"})
        self.assertEqual(step["env"], {"GH_TOKEN": "${{ github.token }}"})
        return found[-1]

    def confirmation(self, job, names, allowed, refused):
        """Run the job's first step as GitHub does, with accepted and refused inputs."""
        step = job["steps"][0]
        self.assertLessEqual(set(step), {"name", "env", "run"})
        # The inputs below reach the step only through this mapping.
        self.assertEqual(step["env"], {name: "${{ inputs." + name.lower() + " }}" for name in names})
        valid = {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF": "refs/heads/main",
                 **dict.fromkeys(names, "")}
        refused = [*refused, {**allowed[0], "GITHUB_REF": "refs/heads/dev"},
                   {**allowed[0], "GITHUB_EVENT_NAME": "push"}]
        for inputs, expected in [(i, True) for i in allowed] + [(i, False) for i in refused]:
            with self.subTest(inputs=inputs):
                result = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True,
                                        env={"PATH": os.environ["PATH"], **valid, **inputs})
                self.assertEqual(result.returncode == 0, expected)

    def check(self, name, first_job, environment, needs, condition, push):
        import yaml  # Fail rather than skip if CI stops installing it.
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read", "actions": "read"})
        first, deploy = workflow["jobs"][first_job], workflow["jobs"]["deploy"]
        for job in (first, deploy):
            self.assertNotIn("continue-on-error", job)
            checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
            self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
            self.assertNotIn("if", checkout)
        self.assertNotIn("if", first)
        self.assertNotIn("permissions", first)
        self.assertEqual(deploy.get("permissions", workflow["permissions"])["actions"], "read")
        self.guard_step(first, "approval " + environment)
        self.assertEqual(deploy["needs"], needs)
        self.assertEqual(" ".join(deploy["if"].split()), condition)
        target = deploy["environment"]
        self.assertEqual(target["name"] if isinstance(target, dict) else target, environment)
        pushes = [i for i, step in enumerate(deploy["steps"])
                  if step.get("run", "").strip().splitlines()[-1:] == [push]]
        self.assertEqual(len(pushes), 1)
        # A condition here could deploy after a failed check.
        self.assertLessEqual(set(deploy["steps"][pushes[0]]), {"name", "env", "run"})
        # Nothing may run between the last checks and the deployment.
        self.assertEqual([self.guard_step(deploy, "approval " + environment),
                          self.guard_step(deploy, "current main")], [pushes[0] - 2, pushes[0] - 1])
        return first

    def test_browser_release(self):
        confirm = self.check(
            "socratiq-browser-publish-live.yml", "confirm", "socratiq-browser-production",
            ["confirm", "guard", "build"], BROWSER_CONDITION, "bash socratiq/scripts/deploy_push.sh gh-pages")
        self.confirmation(
            confirm, ["CONFIRM", "ROLLBACK"],
            allowed=[{"CONFIRM": "PUBLISH"}, {"CONFIRM": "ROLLBACK", "ROLLBACK": "0.4.0"}],
            refused=[{"CONFIRM": ""}, {"CONFIRM": "ROLLBACK"}, {"CONFIRM": "PUBLISH", "ROLLBACK": "0.4.0"},
                     {"CONFIRM": "ROLLBACK", "ROLLBACK": "latest"}])

    def test_gateway_release(self):
        validate = self.check(
            "socratiq-publish-live.yml", "validate", "socratiq-production", "validate",
            GATEWAY_CONDITION, "wrangler deploy --config socratiq/cloudflare/wrangler.toml")
        self.confirmation(validate, ["CONFIRM"], allowed=[{"CONFIRM": "PUBLISH"}],
                          refused=[{"CONFIRM": ""}, {"CONFIRM": "publish"}])


if __name__ == "__main__":
    unittest.main()
