"""Keeps the release/CI workflows in step with the installers (stdlib only):
    python3 tests/test_release_workflow.py
Reads .github/workflows/ if the files are there, else .repoeng/ci-proposed/workflows/.
"""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def workflow(name):
    for base in (ROOT / ".github" / "workflows",
                 ROOT / ".repoeng" / "ci-proposed" / "workflows"):
        if (base / name).is_file():
            return (base / name).read_text(encoding="utf-8")
    raise FileNotFoundError(name)


def installer_assets():
    sh = (ROOT / "install.sh").read_text(encoding="utf-8")
    ps = (ROOT / "install.ps1").read_text(encoding="utf-8")
    oses = set(re.findall(r"^\s*(Darwin|Linux)\)\s*OS=(\w+)", sh, re.M))
    os_names = {o for _, o in oses}
    archs = set(re.findall(r"ARCH=(\w+)", sh))
    unix = {f"visus-{o}-{a}.tar.gz" for o in os_names for a in archs}
    win_archs = set(re.findall(r'\$Arch = "(\w+)"', ps))
    win = {f"visus-windows-{a}.zip" for a in win_archs}
    return unix, win


def workflow_assets(text):
    return set(re.findall(r"visus-(?:macos|linux|windows)-[a-z0-9_]+\.(?:tar\.gz|zip)", text))


class ReleaseWorkflow(unittest.TestCase):
    def setUp(self):
        self.text = workflow("release.yml")

    def test_installers_yield_expected_names(self):
        unix, win = installer_assets()
        self.assertEqual(len(unix), 4)
        self.assertEqual(len(win), 2)

    def test_asset_names_match_installers(self):
        unix, win = installer_assets()
        names = workflow_assets(self.text)
        self.assertTrue(names)
        self.assertTrue(names <= unix | win, names - (unix | win))
        # every platform the workflow builds is one an installer can ask for
        for want in ("visus-macos-arm64.tar.gz", "visus-linux-x86_64.tar.gz",
                     "visus-windows-x86_64.zip"):
            self.assertIn(want, names)

    def test_trigger_is_version_tag(self):
        self.assertRegex(self.text, r"(?m)^on:\s*\n\s+push:\s*\n\s+tags:\s*\n\s+- ['\"]?v\*['\"]?\s*$")

    def test_release_assets_uploaded(self):
        for item in ("SHA256SUMS", "install.sh", "install.ps1", "bin/*.txt"):
            self.assertIn(item, self.text)
        self.assertIn("gh release create", self.text)

    def test_checksums_use_bare_names(self):
        self.assertIn("sha256sum", self.text)
        self.assertNotRegex(self.text, r"sha256sum\s+(dist|release|artifacts)/")

    def test_only_release_job_can_write(self):
        self.assertEqual(self.text.count("contents: write"), 1)
        self.assertLess(self.text.index("release:"), self.text.index("contents: write"))

    def test_runs_unit_tests_without_make(self):
        self.assertIn("tests/test_sd_proxy.py", self.text)
        self.assertIn("tests/test_install.py", self.text)
        self.assertIn("packaging/build.py", self.text)


class CiWorkflow(unittest.TestCase):
    def test_pull_request_on_three_systems(self):
        text = workflow("ci.yml")
        self.assertIn("pull_request", text)
        for runner in ("macos-latest", "ubuntu-latest", "windows-latest"):
            self.assertIn(runner, text)
        self.assertIn("tests/test_sd_proxy.py", text)
        self.assertNotIn("contents: write", text)


class Readme(unittest.TestCase):
    def test_install_first_and_commands(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        heads = re.findall(r"^## (.+)$", text, re.M)
        self.assertLess(heads.index("Install"), heads.index("How it fits together"))
        self.assertEqual(heads.count("Install"), 1)
        for needle in ("install.sh", "install.ps1", "visus build-engine", "visus start", "VISUS_HOME"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=1) and 0)
