"""Check the guards shared by both live release workflows."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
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

    def test_a_preview_may_deploy_until_its_files_are_replaced(self):
        def files(sha):
            return (json.dumps([{"name": "reader.js", "sha": sha}]), 0) if sha else ("{}", 1)

        for ours, latest, allowed in (("1", "1", True), ("1", "2", False), ("", "1", False), ("1", "", False), ("", "", False)):
            with self.subTest(ours=ours, latest=latest):
                request = "api repos/owner/repo/contents/reader/files?ref="
                result = self.run_guard("dev", "reader/files", responses={
                    request + SHA: files(ours), request + "dev": files(latest)})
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
    "needs.guard.outputs.gate_status == 'ok' && github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' "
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

    def check(self, name, first_job, needs, condition, push, guard_condition=None):
        import yaml  # Fail rather than skip if CI stops installing it.
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read", "actions": "read"})
        first, deploy = workflow["jobs"][first_job], workflow["jobs"]["deploy"]
        for job in (first, deploy):
            self.assertNotIn("continue-on-error", job)
            for step in job["steps"]:
                self.assertNotIn("continue-on-error", step)
        self.assertNotIn("if", first)
        self.assertNotIn("permissions", first)
        self.assertEqual(workflow["jobs"]["guard"].get("if"), guard_condition)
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
            ["confirm", "guard", "build"], BROWSER_CONDITION, "bash socratiq/scripts/deploy_push.sh gh-pages",
            guard_condition="inputs.rollback == ''")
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

    def test_every_job_uses_the_dispatched_commit(self):
        import yaml
        for name in ("publish-live", "gateway-publish-live", "preview-dev", "build-component", "validate-dev"):
            for job in yaml.safe_load((WORKFLOWS / f"socratiq-{name}.yml").read_text())["jobs"].values():
                for step in job.get("steps", []):
                    options = step.get("with", {})
                    if step.get("uses", "").startswith("actions/checkout@") and options.get("path") != "destination":
                        with self.subTest(workflow=name):
                            # Without a ref, checkout uses the same commit.
                            self.assertEqual(options.get("ref", "${{ github.sha }}"), "${{ github.sha }}")
                            self.assertNotIn("repository", options)
                            self.assertNotIn("if", step)

    def test_releases_package_only_validated_code(self):
        import yaml
        jobs = {name: yaml.safe_load((WORKFLOWS / f"socratiq-{name}.yml").read_text())["jobs"]
                for name in ("publish-live", "preview-dev", "build-component")}
        for name in ("publish-live", "preview-dev"):
            self.assertEqual(jobs[name]["build"]["uses"], "./.github/workflows/socratiq-build-component.yml")
        self.assertEqual(jobs["preview-dev"]["build"]["if"], "github.ref == 'refs/heads/dev'")
        self.assertEqual((jobs["preview-dev"]["current"]["needs"], jobs["preview-dev"]["preview"]["needs"]), ("build", "current"))
        self.assertEqual(jobs["build-component"]["validate"]["uses"], "./.github/workflows/socratiq-validate-dev.yml")
        self.assertEqual(jobs["build-component"]["package"]["needs"], "validate")
        for job in jobs["build-component"].values():
            self.assertFalse({"if", "continue-on-error"} & set(job))

    def run_shared_guard(self, gh):
        """Run the shared guard's step as a release calls it, with a stand-in `gh`."""
        import yaml
        workflow = yaml.safe_load((WORKFLOWS / "infra-publish-guard.yml").read_text())
        inputs = {name: value.get("default", "") for name, value in workflow[True]["workflow_call"]["inputs"].items()}
        values = {"${{ inputs.%s }}" % name: str(value) for name, value in inputs.items()}
        values.update({"${{ inputs.validate_workflow }}": "socratiq-validate-dev.yml", "${{ secrets.GITHUB_TOKEN }}": "",
                       "${{ github.repository_owner }}": "owner", "${{ github.event.repository.name }}": "repo"})
        job = workflow["jobs"]["guard"]
        self.assertFalse({"if", "continue-on-error"} & set(job))
        step, = job["steps"]
        self.assertLessEqual(set(step), {"name", "id", "env", "run"})
        with tempfile.TemporaryDirectory() as folder:
            stand_in = Path(folder, "gh")
            stand_in.write_text("#!/usr/bin/env bash\n" + gh)
            stand_in.chmod(0o755)
            output = Path(folder, "output")
            result = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, text=True, env={
                "PATH": f"{folder}:{os.environ['PATH']}", "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": os.devnull, **{name: values[value] for name, value in step["env"].items()}})
            return result.returncode == 0, output.read_text() if output.exists() else ""

    def test_shared_guard_needs_a_recent_green_run(self):
        now = datetime.now(timezone.utc)

        def run(conclusion, age, event="push", repository="owner/repo"):
            return {"status": "completed", "conclusion": conclusion, "event": event, "head_sha": SHA, "html_url": "",
                    "updated_at": (now - timedelta(hours=age)).isoformat(), "head_repository": {"full_name": repository}}

        cases = {
            "recent green run": ([run("success", 1)], True),
            "newest run failed": ([run("failure", 1), run("success", 2)], False),
            "old green run": ([run("success", 25)], False),
            "only a pull request": ([run("success", 1, event="pull_request")], False),
            "only a fork": ([run("success", 1, repository="fork/repo")], False),
            "no runs": ([], False),
        }
        for name, (runs, allowed) in cases.items():
            with self.subTest(name):
                # Answer only the right request, through the workflow's own filter.
                gh = ('[[ $2 == "repos/owner/repo/actions/workflows/socratiq-validate-dev.yml/runs?branch=dev&"* && $2 != *event=* ]] || exit 1\n'
                      f"jq -c \"$4\" <<< '{json.dumps({'workflow_runs': runs})}'")
                passed, output = self.run_shared_guard(gh)
                self.assertEqual((passed, "gate_status=ok" in output), (allowed, allowed))

    def test_an_outdated_preview_stops_before_queueing_and_before_deploying(self):
        import yaml
        jobs = yaml.safe_load((WORKFLOWS / "socratiq-preview-dev.yml").read_text())["jobs"]
        run = "bash socratiq/scripts/release_guard.sh dev books/shared/assets/scripts/socratiq"
        self.assertNotIn("concurrency", jobs["current"])
        for job in (jobs["current"], jobs["preview"]):
            self.assertFalse({"if", "continue-on-error"} & set(job))
        steps = jobs["preview"]["steps"]
        push = next(i for i, step in enumerate(steps) if "deploy_push.sh main" in step.get("run", ""))
        self.assertLessEqual(set(steps[push]), {"name", "env", "run"})
        for step in (jobs["current"]["steps"][-1], steps[push - 1]):
            self.assertLessEqual(set(step), {"name", "env", "run"})
            self.assertEqual((step["run"], step["env"]), (run, {"GH_TOKEN": "${{ github.token }}"}))

    def test_cache_purge_follows_both_releases(self):
        import yaml
        purge = (WORKFLOWS / "infra-cloudflare-purge.yml").read_text()
        # PyYAML reads the key `on` as True.
        watched = yaml.safe_load(purge)[True]["workflow_run"]["workflows"]
        reader, gateway = (yaml.safe_load((WORKFLOWS / name).read_text())["name"]
                           for name in ("socratiq-publish-live.yml", "socratiq-gateway-publish-live.yml"))
        self.assertLessEqual({reader, gateway}, set(watched))
        # The final URL check runs after a reader release (including publish-all dispatches whose
        # run-name overrides workflow_run.name), and no other purge can drop it.
        match = "(github.event.workflow_run.path == '.github/workflows/socratiq-publish-live.yml' || github.event.workflow_run.name == '" + reader + "')"
        self.assertIn(f"{match} && format('socratiq-purge-{{0}}', github.run_id)", purge)
        self.assertIn(f"{match} && github.event.workflow_run.head_branch == 'main'", purge)


if __name__ == "__main__":
    unittest.main()
