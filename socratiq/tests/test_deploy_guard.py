"""Check the guards shared by both live release workflows."""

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

MAIN_TIP = "api repos/owner/repo/git/ref/heads/main"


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

    def test_only_the_current_main_commit_may_deploy(self):
        for sha, status, allowed in ((SHA, 0, True), ("b" * 40, 0, False), (SHA, 1, False)):
            with self.subTest(sha=sha[0], status=status):
                result = self.run_guard("main", responses={
                    MAIN_TIP: (json.dumps({"object": {"sha": sha}}), status)})
                self.assertEqual(result.returncode == 0, allowed, result.stdout + result.stderr)

    def test_a_missing_branch_name_fails(self):
        self.assertNotEqual(self.run_guard().returncode, 0)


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

    def check(self, name, first_job, needs, condition, push):
        import yaml  # Fail rather than skip if CI stops installing it.
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read", "actions": "read"})
        first, deploy = workflow["jobs"][first_job], workflow["jobs"]["deploy"]
        for job in (first, deploy):
            self.assertNotIn("continue-on-error", job)
            for step in job["steps"]:
                self.assertNotIn("continue-on-error", step)
        checkout = next(s for s in deploy["steps"] if s.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
        self.assertNotIn("if", checkout)
        self.assertNotIn("if", first)
        self.assertNotIn("permissions", first)
        self.assertEqual(workflow["jobs"]["guard"]["uses"], "./.github/workflows/infra-publish-guard.yml")
        self.assertEqual(workflow["jobs"]["guard"]["with"], {"validate_workflow": "socratiq-validate-dev.yml"})
        self.assertTrue((WORKFLOWS / "socratiq-validate-dev.yml").is_file())
        self.assertEqual(deploy["needs"], needs)
        self.assertEqual(" ".join(deploy["if"].split()), condition)
        pushes = [i for i, step in enumerate(deploy["steps"])
                  if step.get("run", "").strip().splitlines()[-1:] == [push]]
        self.assertEqual(len(pushes), 1)
        # A condition here could deploy after a failed check.
        self.assertLessEqual(set(deploy["steps"][pushes[0]]), {"name", "env", "run"})
        # Nothing may run between the last check and the deployment.
        guard = deploy["steps"][pushes[0] - 1]
        self.assertLessEqual(set(guard), {"name", "env", "run"})
        self.assertEqual(guard["env"], {"GH_TOKEN": "${{ github.token }}"})
        self.assertEqual(guard["run"], "bash socratiq/scripts/release_guard.sh main")
        return first

    def test_browser_release(self):
        confirm = self.check(
            "socratiq-publish-live.yml", "confirm",
            ["confirm", "guard", "build"], BROWSER_CONDITION, "bash socratiq/scripts/deploy_push.sh gh-pages")
        self.confirmation(
            confirm, ["CONFIRM", "ROLLBACK"],
            allowed=[{"CONFIRM": "PUBLISH"}, {"CONFIRM": "ROLLBACK", "ROLLBACK": "0.4.0"}],
            refused=[{"CONFIRM": ""}, {"CONFIRM": "ROLLBACK"}, {"CONFIRM": "PUBLISH", "ROLLBACK": "0.4.0"},
                     {"CONFIRM": "ROLLBACK", "ROLLBACK": "latest"}])

    def test_gateway_release(self):
        validate = self.check(
            "socratiq-gateway-publish-live.yml", "validate", ["validate", "guard"],
            GATEWAY_CONDITION, "wrangler deploy --config socratiq/cloudflare/wrangler.toml")
        self.confirmation(validate, ["CONFIRM"], allowed=[{"CONFIRM": "PUBLISH"}],
                          refused=[{"CONFIRM": ""}, {"CONFIRM": "publish"}])

    def test_cache_purge_follows_both_releases(self):
        import yaml
        purge = (WORKFLOWS / "infra-cloudflare-purge.yml").read_text()
        # PyYAML reads the key `on` as True.
        watched = yaml.safe_load(purge)[True]["workflow_run"]["workflows"]
        reader, gateway = (yaml.safe_load((WORKFLOWS / name).read_text())["name"]
                           for name in ("socratiq-publish-live.yml", "socratiq-gateway-publish-live.yml"))
        self.assertLessEqual({reader, gateway}, set(watched))
        # The final URL check runs only after a reader release.
        self.assertIn(f"github.event.workflow_run.name == '{reader}' && github.event.workflow_run.head_branch == 'main'", purge)


if __name__ == "__main__":
    unittest.main()
