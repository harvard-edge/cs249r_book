"""Exercise production scripts against isolated local Git and HTTP fixtures."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PURGE = SCRIPTS.parents[1] / ".github/workflows/infra-cloudflare-purge.yml"
sys.path.insert(0, str(SCRIPTS))
import deploy_component as deploy  # noqa: E402


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "destination"
        self.source = self.base / "component"
        self.source.mkdir()
        self.package("1.2.3")
        self.root.mkdir()
        self.git("init", "-q", "-b", "gh-pages")
        self.git("config", "user.email", "fixture@example.org")
        self.git("config", "user.name", "Fixture")
        for folder in deploy.EMBEDS:
            path = self.root / folder
            path.mkdir(parents=True)
            volume = folder.parts[0]
            script = (f'<script src="./shared/assets/scripts/socratiq/reader.js" data-volume="{volume}" '
                      'data-endpoint="https://mlsysbook.ai/api/socratiq/ai/stream" defer></script>')
            pages = {"index.html": script + '<a href="./02_second_chapter/02_second_chapter.html">2</a>'
                                            '<a href="./10_last/10_last.html#sec-last">10</a>',
                     "02_second_chapter/02_second_chapter.html": script.replace("./shared", "../shared"),
                     "10_last/10_last.html": script.replace("./shared", "../shared"),
                     # Published pages that never load the reader.
                     "01_old/01_old.html": '<meta http-equiv="refresh" content="0; url=../02_second_chapter/">',
                     "02_second_chapter/concepts-generated/index.html": "<title>Concept map</title>",
                     "404.html": "<title>Not found</title>"}
            for name, html in pages.items():
                page = self.root / volume / name
                page.parent.mkdir(parents=True, exist_ok=True)
                page.write_text(html)
            for name in (*deploy.BUNDLES, "unrelated.txt"):
                (path / name).write_text("before")
        (self.root / "CNAME").write_text("example.org")
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")

    def test_preview_requires_identical_bundles_and_manifest_in_each_volume(self):
        files = {deploy.SITES["main"] + (folder / name).as_posix(): (self.source / name).read_bytes()
                 for folder in deploy.EMBEDS for name in deploy.FILES}
        with patch.object(deploy, "urlopen", side_effect=lambda req, timeout: BytesIO(files[req.full_url])):
            deploy.verify_preview(self.source)
            for path, data in files.items():
                files[path] = data + b"drift"
                with self.assertRaisesRegex(ValueError, "Preview mismatch"):
                    deploy.verify_preview(self.source)
                files[path] = data

    def git(self, *args):
        return deploy.git(self.root, *args)

    def package(self, version, content="fixture"):
        manifest = {"component": "socratiq", "version": version, "schemaVersion": 1, "files": {}}
        for name in deploy.BUNDLES:
            data = f"/*! SocratiQ {version} */\n// {name} {content}".encode()
            (self.source / name).write_bytes(data)
            manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        (self.source / "release.json").write_text(json.dumps(manifest))

    def test_live_scope_noop_immutable_archive_and_rollback(self):
        self.assertEqual(deploy.stage(self.root, "gh-pages", self.source), "1.2.3")
        paths = self.git("diff", "--cached", "--name-only").splitlines()
        self.assertEqual(set(paths), {
            str(folder / name)
            for folder in (*deploy.EMBEDS, deploy.archive("1.2.3"), deploy.archive(deploy.BOOTSTRAP))
            for name in deploy.FILES
        })
        with self.assertRaisesRegex(ValueError, "contents"):
            deploy.read_release(self.root / deploy.EMBEDS[0])
        for folder in deploy.EMBEDS:
            self.assertEqual(deploy.read_release(self.root / folder, allow_extra=True),
                             deploy.read_release(self.source))
        self.git("commit", "-qm", "first")
        deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))
        self.package("1.2.3", "different")
        with self.assertRaisesRegex(ValueError, "immutable"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.package("1.2.4")
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "second")
        deploy.stage(self.root, "gh-pages", self.source, "1.2.3")
        self.assertFalse(self.git("diff", "HEAD^", "--", "vol1", "vol2", "vol3", "vol4"))
        self.assertFalse(self.git("diff", "--cached", "--", "socratiq"))

    def test_new_promotion_stops_on_damaged_pin_but_recovery_still_works(self):
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "first")
        path = self.root / deploy.EMBEDS[-1] / "study.js"
        path.write_bytes(path.read_bytes() + b"drift")
        self.git("commit", "-qam", "drift")
        self.package("1.2.4")
        with self.assertRaisesRegex(ValueError, "manifest"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))
        deploy.stage(self.root, "gh-pages", self.source, "1.2.3")
        self.assertFalse(self.git("diff", "HEAD^", "--", "vol4"))

    def test_bootstrap_recovers_the_exact_original_pair(self):
        self.package(deploy.BOOTSTRAP)
        with self.assertRaisesRegex(ValueError, "Reserved"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.package("1.2.3")
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "bootstrap")
        deploy.stage(self.root, "gh-pages", self.source, deploy.BOOTSTRAP)
        self.assertFalse(self.git("diff", "--cached", "--", "socratiq"))
        for folder in deploy.EMBEDS:
            version, bundle = deploy.read_release(self.root / folder, allow_extra=True)
            self.assertEqual(version, deploy.BOOTSTRAP)
            for name in deploy.BUNDLES:
                self.assertEqual(bundle[name], b"before")

    def test_mismatched_unversioned_bundles_block_first_release(self):
        (self.root / deploy.EMBEDS[-1] / "reader.js").write_text("different")
        self.git("commit", "-qam", "drift")
        with self.assertRaisesRegex(ValueError, "Unpinned bundles differ"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))

    def test_push_script_local_mirror_and_public_byte_checks(self):
        self.git("branch", "-m", "main")
        remote = self.base / "mirror.git"
        self.git("init", "--bare", "-q", str(remote))
        self.git("remote", "add", "origin", str(remote))
        deploy.stage(self.root, "main", self.source)
        self.assertFalse((self.root / "socratiq").exists())
        env = dict(os.environ, GITHUB_SHA="fixture", VERSION="1.2.3",
                   GITHUB_STEP_SUMMARY=str(self.base / "summary"))
        subprocess.run(["bash", SCRIPTS / "deploy_push.sh", "main"], cwd=self.base, env=env, check=True)
        revision = self.git("rev-parse", "HEAD")
        self.assertEqual(deploy.git(remote, "rev-parse", "main"), revision)

        def serve(request, timeout):
            relative = request.full_url.removeprefix(deploy.SITES["main"]).split("?")[0]
            return BytesIO((self.root / relative).read_bytes())

        with patch.object(deploy, "urlopen", side_effect=serve):
            self.assertTrue(deploy.matches_public(self.root, "main", revision))
        with patch.object(deploy, "urlopen", return_value=BytesIO(b"old")):
            self.assertFalse(deploy.matches_public(self.root, "main", revision))

    def test_pages_build_requested_for_old_revision_and_verified_after_completion(self):
        revision = self.git("rev-parse", "HEAD")
        latest = {"commit": revision, "status": "built"}
        with patch.object(deploy, "pages_api", side_effect=[
            {"commit": "previous", "status": "built"}, {}, latest
        ]) as api, patch.object(deploy, "matches_public", return_value=True) as public:
            deploy.verify(self.root, "gh-pages")
            api.assert_any_call("builds", "POST")
            public.assert_called_once_with(self.root, "gh-pages", revision)

        with patch.object(deploy, "pages_api", return_value=latest) as api, \
                patch.object(deploy, "matches_public", return_value=True):
            deploy.verify(self.root, "gh-pages")
            self.assertTrue(all(args.args == ("builds/latest",) for args in api.call_args_list))

    def test_reject_invalid_inputs_before_writing(self):
        for version in ("../bad", "v1.2.3", "9.0.0"):
            with self.assertRaises(ValueError):
                deploy.stage(self.root, "gh-pages", self.source, version)
        with self.assertRaises(ValueError):
            deploy.stage(self.root, "main", self.source)
        (self.source / "reader.js").write_text("/*! SocratiQ 1.2.3 */\n// modified")
        with self.assertRaisesRegex(ValueError, "manifest"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.package("1.2.3")
        (self.source / "extra").touch()
        with self.assertRaisesRegex(ValueError, "contents"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))

    def test_reject_pages_that_cannot_run_the_reader_before_writes(self):
        for branch in deploy.SITES:
            self.git("branch", "-m", branch)
            for volume, name in (("vol4", "index.html"), ("vol4", "02_second_chapter/02_second_chapter.html"),
                                 ("vol4", "10_last/10_last.html"), ("vol2", "10_last/10_last.html")):
                page = self.root / volume / name
                embed = page.read_text()
                broken = {
                    "missing": "",
                    "commented out": "<!--" + embed + "-->",
                    "duplicate": embed + embed,
                    "wrong volume": embed.replace(volume, "vol3"),
                    "missing volume": embed.replace(f'data-volume="{volume}"', ""),
                    "other volume's bundle": re.sub(r'src="\.+/', f'src="{deploy.SITES[branch]}vol1/', embed),
                    "wrong base": '<base href="/vol1/">' + embed,
                    "base in a template": f'<template><base href="/{volume}/x/y/"></template>'
                                          + re.sub(r'src="\.+/', 'src="../../', embed),
                    "first base wins": f'<base href="/vol1/"><base href="{deploy.SITES[branch]}{volume}/{name}">' + embed,
                    "self-closed before another script": embed.replace("></script>", "/>") + "<p>Text</p><script>1</script>",
                    "self-closed": embed.replace("></script>", "/>"),
                    "after a self-closed script": '<script src="other.js" />' + embed,
                    "integrity": embed.replace("defer", 'integrity="sha256-x"'),
                    "id that stops the reader": embed.replace("defer", 'id="socratiq-reader"'),
                    "linked page redirects": '<meta http-equiv="refresh" content="0; url=../01_old/01_old.html">',
                    "unclosed": embed.replace("</script>", ""),
                    "reloads itself": '<meta http-equiv="refresh" content="300">',
                    "redirects to itself": f'<meta http-equiv="refresh" content="0; url=./{Path(name).name}">',
                    "missing endpoint": re.sub(r'data-endpoint="[^"]*"', "", embed),
                    "malformed endpoint": embed.replace("https://mlsysbook.ai", ""),
                    "another endpoint": embed.replace("mlsysbook.ai", "example.org"),
                    "first volume wins": embed.replace("data-volume", 'data-volume="vol3" data-volume'),
                    "data type": embed.replace("defer", 'type="text/plain"'),
                    "first type wins": embed.replace("defer", 'type="text/plain" type="text/javascript"'),
                    "blank type": embed.replace("defer", 'type=" "'),
                    "module": embed.replace("defer", 'type="module"'),
                    "nomodule": embed.replace("defer", "nomodule"),
                    "noscript": "<noscript>" + embed + "</noscript>",
                    "template": "<template>" + embed + "</template>",
                }
                for problem, html in broken.items():
                    with self.subTest(branch=branch, page=name, problem=problem):
                        page.write_text(html)
                        self.git("commit", "-qam", problem)
                        with self.assertRaisesRegex(ValueError, "Unexpected reader include"):
                            deploy.stage(self.root, branch, self.source)
                        self.assertFalse(self.git("status", "--porcelain"))
                page.write_text(embed)
                self.git("commit", "-qam", "repair")

    def test_accept_each_way_to_declare_a_classic_script(self):
        page = self.root / "vol4/10_last/10_last.html"
        embed = page.read_text()
        for attribute in ("", "type", 'type=""', 'type="text/javascript"', 'type="Application/JavaScript"',
                          'type=" text/javascript "'):
            with self.subTest(attribute=attribute):
                page.write_text("<noscript>Enable JavaScript</noscript>" + embed.replace("defer", attribute))
                deploy.check_embed(self.root, "gh-pages", deploy.EMBEDS[-1])

    def test_reject_a_missing_chapter_that_the_home_page_links(self):
        self.git("rm", "-qr", "vol4/10_last")
        self.git("commit", "-qm", "lost chapter")
        for branch in deploy.SITES:
            self.git("branch", "-m", branch)
            with self.assertRaisesRegex(ValueError, "Missing page .*vol4/10_last"):
                deploy.stage(self.root, branch, self.source)
            self.assertFalse(self.git("status", "--porcelain"))

    def test_check_chapters_that_the_home_page_does_not_link(self):
        page = self.root / "vol4/11_unlinked/11_unlinked.html"
        page.parent.mkdir()
        for html in ("<title>No reader</title>", '<meta http-equiv="refresh" content="300">',
                     '<meta http-equiv="refresh" content="0; url=./11_unlinked.html">'):
            page.write_text(html)
            self.git("add", ".")
            self.git("commit", "-qm", "unlinked chapter")
            with self.assertRaisesRegex(ValueError, "Unexpected reader include on vol4/11_unlinked"):
                deploy.stage(self.root, "gh-pages", self.source)
            self.assertFalse(self.git("status", "--porcelain"))

    def test_reject_volume_without_chapters(self):
        # The redirect left at a renumbered chapter's old URL is not a chapter.
        home = self.root / "vol4/index.html"
        home.write_text(home.read_text().split("<a ")[0])
        self.git("rm", "-qr", "vol4/02_second_chapter", "vol4/10_last")
        self.git("commit", "-qam", "no chapters")
        with self.assertRaisesRegex(ValueError, "No chapter pages in vol4"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))

    def test_rollback_warns_about_broken_pages_and_still_restores_the_bundles(self):
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "first")
        self.package("1.2.4")
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("rm", "-q", "vol1/index.html")
        (self.root / "vol4/10_last/10_last.html").write_text("")
        self.git("commit", "-qam", "second release and broken pages")
        output = StringIO()
        read_page = deploy.read_page

        def read(root, branch, name):
            # Python versions differ in whether an unusable path raises here.
            if name.parts[0] == "vol2":
                raise PermissionError(name)
            return read_page(root, branch, name)

        with redirect_stdout(output), patch.object(deploy, "read_page", side_effect=read):
            deploy.stage(self.root, "gh-pages", self.source, "1.2.3")
        self.assertIn("vol1/index.html", output.getvalue())
        self.assertIn("vol4/10_last/10_last.html", output.getvalue())
        self.assertEqual(output.getvalue().count("::warning::"), 3)
        for folder in deploy.EMBEDS:
            self.assertEqual(deploy.read_release(self.root / folder, allow_extra=True)[0], "1.2.3")
        self.git("commit", "-qm", "rollback")
        # The restored bundles are confirmed before the pages are reported.
        with patch.object(deploy, "matches_public", return_value=True) as public, \
                self.assertRaisesRegex(ValueError, "Missing page"):
            deploy.verify_stable(self.root)
        public.assert_called_once()
        self.git("checkout", "-q", "HEAD~2", "--", "vol1/index.html")
        with patch.object(deploy, "matches_public", return_value=True), \
                self.assertRaisesRegex(ValueError, "Unexpected reader include on vol4"):
            deploy.verify_stable(self.root)

    @unittest.skipUnless(PURGE.is_file(), "Workflow files are not in this checkout")
    def test_purge_workflow_checks_out_every_page_the_verifier_reads(self):
        import yaml  # Fail rather than skip if CI stops installing it.
        steps = yaml.safe_load(PURGE.read_text())["jobs"]["verify-socratiq"]["steps"]
        patterns = next(step["with"] for step in steps if step.get("with", {}).get("path") == "destination")
        self.assertIs(patterns["sparse-checkout-cone-mode"], False)
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "live")

        def pages():
            return {page for folder in deploy.EMBEDS
                    for page in (self.root / folder.parts[0]).glob("[0-9][0-9]_*/[0-9][0-9]_*.html")}

        published = pages()
        self.git("sparse-checkout", "set", "--no-cone", *patterns["sparse-checkout"].split())
        self.assertFalse((self.root / "vol1/404.html").exists())
        self.assertEqual(pages(), published)
        with patch.object(deploy, "matches_public", return_value=True):
            deploy.verify_stable(self.root)

    def test_reject_missing_bundle_in_last_volume_before_writes(self):
        last = deploy.EMBEDS[-1]
        (self.root / last / "study.js").unlink()
        self.git("commit", "-qam", "missing study")
        with self.assertRaisesRegex(ValueError, "Invalid destination"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))

    def test_post_purge_checks_only_stable_urls_and_immutable_archive(self):
        deploy.stage(self.root, "gh-pages", self.source)
        self.git("commit", "-qm", "live")
        urls = []

        def serve(request, timeout):
            relative = request.full_url.removeprefix(deploy.SITES["gh-pages"])
            urls.append(relative)
            if len(urls) == 1:
                return BytesIO(b"stale")
            return BytesIO((self.root / relative).read_bytes())

        with patch.object(deploy, "urlopen", side_effect=serve), patch.object(deploy.time, "sleep") as sleep:
            deploy.verify_stable(self.root)
            sleep.assert_called_once()
        expected = {str(folder / name) for folder in (*deploy.EMBEDS, deploy.archive("1.2.3"))
                    for name in deploy.FILES}
        self.assertEqual(set(urls), expected)
        self.package("1.2.3", "replaced archive")
        for name in deploy.FILES:
            (self.root / deploy.archive("1.2.3") / name).write_bytes((self.source / name).read_bytes())
        with patch.object(deploy, "urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "differs from its archive"):
                deploy.verify_stable(self.root)
            fetch.assert_not_called()

    def test_dev_waits_for_stable_urls_after_query_succeeds(self):
        self.git("branch", "-m", "main")
        deploy.stage(self.root, "main", self.source)
        self.git("commit", "-qm", "preview")
        first_stale = True
        urls = []

        def serve(request, timeout):
            nonlocal first_stale
            relative = request.full_url.removeprefix(deploy.SITES["main"])
            urls.append(relative)
            if "?" not in relative and first_stale:
                first_stale = False
                return BytesIO(b"stale edge response")
            return BytesIO((self.root / relative.split("?")[0]).read_bytes())

        with patch.object(deploy, "urlopen", side_effect=serve), patch.object(deploy.time, "sleep") as sleep:
            deploy.verify(self.root, "main")
            sleep.assert_called_once()
        for folder in deploy.EMBEDS:
            for name in deploy.FILES:
                self.assertIn(str(folder / name), urls)
                self.assertIn(str(folder / name) + "?revision=" + self.git("rev-parse", "HEAD"), urls)

    def test_reject_link_in_last_volume_without_partial_writes(self):
        file = self.root / deploy.EMBEDS[-1] / "study.js"
        file.unlink()
        file.symlink_to(self.root / "CNAME")
        self.git("add", str(file))
        self.git("commit", "-qm", "link")
        with self.assertRaisesRegex(ValueError, "link"):
            deploy.stage(self.root, "gh-pages", self.source)
        self.assertFalse(self.git("status", "--porcelain"))
