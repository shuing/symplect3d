"""Exercise native CPU evidence with real files and simulated host metadata."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import compare_artifacts as tool


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "private-account"
        self.root.mkdir()
        self.definition = self.root / "inputs.json"
        self.inputs = {
            "settings": {"width": 320, "seed": 7},
            "artifacts": [
                {"case": "snow", "tick": 60, "threads": 2, "repeat": 1,
                 "kind": kind, "path": f"private-account-{kind}.bin"}
                for kind in ("state", "depth")
            ],
        }
        self.definition.write_text(json.dumps(self.inputs))
        (self.root / "Cargo.lock").write_bytes(b"locked")
        for row in self.inputs["artifacts"]:
            (self.root / row["path"]).write_bytes(b"\x00\x01\xff")
        user = patch.object(tool.getpass, "getuser", return_value="private-account")
        user.start()
        self.addCleanup(user.stop)
        environment = patch.dict(tool.os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        tool.os.environ.pop("CARGO_BUILD_TARGET", None)
        self.linux = self.manifest("Linux", "x86_64", "x86_64-unknown-linux-gnu")
        self.mac = self.manifest("Darwin", "arm64", "aarch64-apple-darwin")

    def manifest(self, system, cpu, target):
        version = (f"rustc 1.85.0 (local build {self.root})\nbinary: rustc\n"
                   f"host: {target}\ncommit-hash: {'f' * 40}\ncommit-date: 2025-02-17\n"
                   "release: 1.85.0\nLLVM version: 19.1.7\n")
        commands = {("git", "status", "--porcelain"): "", ("rustc", "-Vv"): version,
                    ("git", "rev-parse", "HEAD"): "a" * 40}
        with (patch.object(tool, "ROOT", self.root),
              patch.object(tool.platform, "machine", return_value=cpu),
              patch.object(tool.platform, "system", return_value=system),
              patch.object(tool, "run", side_effect=lambda *cmd: commands[cmd])):
            return tool.make_manifest(self.root, self.definition, ["wgpu", "motion"])

    def cli(self, code, *args):
        output = io.StringIO()
        with redirect_stderr(output), redirect_stdout(output):
            try:
                result = tool.main([str(arg) for arg in args])
            except SystemExit as error:
                result = error.code
        self.assertEqual(result, code, output.getvalue())
        self.assertNotIn(str(self.root), output.getvalue())
        self.assertNotIn("private-account", output.getvalue())
        return output.getvalue()

    def compare(self, code, *runs, reviewed=False):
        paths = []
        for i, run in enumerate(runs):
            path = self.root / f"run-{i}.json"
            path.write_text(json.dumps(run))
            paths.append(path)
        options = ["--input-set", self.definition] if reviewed else []
        return self.cli(code, "--compare", *paths, *options)

    def test_emit_hashes_real_files_and_omits_private_data(self):
        metadata = {k: self.mac[k] for k in ("commit", "cargo_lock_sha256", "os",
                                             "arch", "rustc", "target")}
        with patch.object(tool, "host_metadata", return_value=metadata):
            self.cli(0, "--emit", self.root, "--input-set", self.definition,
                     "--feature", "motion", "--feature", "wgpu")
        text = (self.root / "artifacts.json").read_text()
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("private-account", text)
        self.assertNotIn("path", text)
        record = json.loads(text)
        self.assertEqual(record, self.mac)
        self.assertEqual(record["arch"], "aarch64")
        self.assertEqual(record["cargo_lock_sha256"], hashlib.sha256(b"locked").hexdigest())
        self.assertEqual(record["input_set_sha256"],
                         hashlib.sha256(self.definition.read_bytes()).hexdigest())
        for artifact in record["artifacts"]:
            self.assertEqual(artifact["size"], 3)
            self.assertEqual(artifact["sha256"], hashlib.sha256(b"\x00\x01\xff").hexdigest())

    def test_missing_file_does_not_write_manifest(self):
        (self.root / self.inputs["artifacts"][0]["path"]).unlink()
        self.assertIn("kind=state", self.cli(1, "--emit", self.root, "--input-set", self.definition))
        self.assertFalse((self.root / "artifacts.json").exists())

    def test_missing_manifest(self):
        self.cli(1, "--compare", self.root / "absent", self.definition)

    def test_reused_file_and_symlink_outside_run(self):
        path = self.root / self.inputs["artifacts"][0]["path"]
        path.unlink()
        path.symlink_to(self.root / self.inputs["artifacts"][1]["path"])
        self.assertIn("reused", self.cli(1, "--emit", self.root, "--input-set", self.definition))
        path.unlink()
        outside = self.root.parent / "outside"
        outside.write_bytes(b"outside")
        path.symlink_to(outside)
        self.assertIn("invalid", self.cli(1, "--emit", self.root, "--input-set", self.definition))

    def test_private_or_escaping_inputs(self):
        for field, value in (("case", "private-account"), ("kind", str(self.root)),
                             ("path", str(self.definition)), ("path", "../outside")):
            with self.subTest(field=field, value=value):
                definition = deepcopy(self.inputs)
                definition["artifacts"][0][field] = value
                self.definition.write_text(json.dumps(definition))
                self.cli(2, "--emit", self.root, "--input-set", self.definition)

    def test_non_native_emission_and_dirty_checkout(self):
        with self.assertRaisesRegex(tool.GateFailure, "native"):
            self.manifest("Linux", "aarch64", "x86_64-unknown-linux-gnu")
        with patch.dict(tool.os.environ, CARGO_BUILD_TARGET="aarch64-unknown-linux-gnu"):
            with self.assertRaisesRegex(tool.GateFailure, "native"):
                self.manifest("Linux", "x86_64", "x86_64-unknown-linux-gnu")
        with patch.object(tool, "run", return_value="changed"):
            self.assertIn("clean checkout", self.cli(1, "--emit", self.root,
                                                    "--input-set", self.definition))

    def test_two_native_hosts_ignore_order(self):
        self.mac["artifacts"].reverse()
        self.mac["features"].reverse()
        self.compare(0, self.linux, self.mac, reviewed=True)
        self.compare(0, self.mac, self.linux)

    def test_optional_third_host_is_compared(self):
        arm = self.manifest("Linux", "aarch64", "aarch64-unknown-linux-gnu")
        self.compare(0, self.mac, self.linux, arm)
        self.compare(1, self.mac, arm)
        arm["artifacts"][1]["size"] += 1
        self.assertIn("run 3", self.compare(1, self.mac, self.linux, arm))

    def test_duplicate_architecture_and_duplicate_submission(self):
        self.compare(1, self.mac, deepcopy(self.mac))
        self.compare(1, self.linux, self.linux)
        self.compare(1, self.linux, self.mac, self.mac)

    def test_os_cannot_substitute_for_cpu(self):
        del self.mac["arch"]
        self.compare(2, self.linux, self.mac)
        for cpu in ("", "x86_64", "unknown"):
            self.mac["arch"] = cpu
            self.compare(1, self.linux, self.mac)
        self.mac["arch"] = "aarch64"
        self.mac["target"] = "x86_64-apple-darwin"
        self.compare(1, self.linux, self.mac)

    def test_wrong_platform_pair(self):
        arm = self.manifest("Linux", "aarch64", "aarch64-unknown-linux-gnu")
        self.compare(1, self.linux, arm)

    def test_mismatched_run_metadata(self):
        for field, value in (("commit", "c" * 40), ("cargo_lock_sha256", "d" * 64),
                             ("input_set_sha256", "e" * 64), ("features", ["wgpu"])):
            with self.subTest(field=field):
                other = {**self.mac, field: value}
                self.assertIn(field, self.compare(1, self.linux, other))
        self.mac["rustc"]["release"] = "1.86.0"
        self.assertIn("rustc", self.compare(1, self.linux, self.mac))

    def test_one_bit_digest_change_reports_first_case_and_both_hashes(self):
        original = self.mac["artifacts"][0]["sha256"]
        altered = f"{int(original, 16) ^ 1:064x}"
        for row in self.mac["artifacts"]:
            row["sha256"] = altered
        self.mac["artifacts"].reverse()
        message = self.compare(1, self.linux, self.mac)
        self.assertIn("case=snow tick=60 threads=2 repeat=1 kind=depth", message)
        self.assertIn(original, message)
        self.assertIn(altered, message)

    def test_one_bit_in_raw_depth_is_rehashed(self):
        (self.root / "private-account-depth.bin").write_bytes(b"\x00\x00\xff")
        changed = self.manifest("Darwin", "arm64", "aarch64-apple-darwin")
        self.assertIn("kind=depth", self.compare(1, self.linux, changed))

    def test_missing_extra_duplicate_and_empty_artifacts(self):
        rows = self.mac["artifacts"]
        for problem, changed in (("missing", rows[1:]),
                                 ("extra", [*rows, {**rows[0], "repeat": 2}]),
                                 ("duplicate", [*rows, rows[0]]), ("no artifacts", [])):
            with self.subTest(problem=problem):
                other = {**self.mac, "artifacts": changed}
                self.assertIn(problem, self.compare(1, self.linux, other))

    def test_reviewed_inventory_detects_common_omissions_and_changed_settings(self):
        for host in (self.linux, self.mac):
            host["artifacts"].pop()
        self.assertIn("missing", self.compare(1, self.linux, self.mac, reviewed=True))
        self.inputs["settings"]["seed"] = 0
        self.definition.write_text(json.dumps(self.inputs))
        self.assertIn("input_set_sha256", self.compare(1, self.linux, self.mac, reviewed=True))

    def test_bad_schema_and_duplicate_json_members(self):
        for field, value in (("schema_version", True), ("schema_version", 2),
                             ("commit", "short"), ("features", "wgpu"),
                             ("features", ["wgpu", "wgpu"]), ("rustc", None)):
            with self.subTest(field=field):
                self.compare(2, self.linux, {**self.mac, field: value})
        for field, value in (("tick", False), ("repeat", -1), ("size", 1.5),
                             ("sha256", "x" * 64), ("case", "private-account")):
            with self.subTest(field=field):
                other = deepcopy(self.mac)
                other["artifacts"][0][field] = value
                self.compare(2, self.linux, other)
        self.definition.write_text('{"artifacts": [], "artifacts": []}')
        self.assertIn("duplicate JSON", self.cli(2, "--compare", self.definition, self.definition))

    def test_a_wrong_type_is_a_schema_error_before_any_mismatch(self):
        def rustc(**changes):
            return lambda run: run["rustc"].update(changes)

        for label, change in [
            ("rustc host", rustc(host=5)),
            ("no rustc host", rustc(host=None)),
            ("target", lambda run: run.update(target=5)),
            ("os", lambda run: run.update(os=[])),
            ("arch", lambda run: run.update(arch={})),
            ("features behind arch", lambda run: run.update(arch="unknown", features=5)),
            ("a row behind target", lambda run: (run.update(target="other"),
                                                 run["artifacts"][0].update(size="3"))),
            ("a row behind a repeated one", lambda run: run["artifacts"].extend(
                [run["artifacts"][0], {**run["artifacts"][0], "tick": "60"}])),
        ]:
            with self.subTest(label):
                other = deepcopy(self.mac)
                change(other)
                self.compare(2, self.linux, other)

    def test_an_unsupported_system_is_missing_evidence(self):
        with self.assertRaisesRegex(tool.GateFailure, "unsupported"):
            self.manifest("Windows", "x86_64", "x86_64-pc-windows-msvc")

    def test_cli_usage(self):
        self.cli(2, "--emit", self.root)
        self.cli(2, "--compare", self.definition)
        self.cli(2, "--compare", self.definition, self.definition, "--feature", "wgpu")


if __name__ == "__main__":
    unittest.main()
