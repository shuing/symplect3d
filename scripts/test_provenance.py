"""Exercise the public CLI against isolated, synthetic source trees."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/check_provenance.py"
REGISTER = "compliance/sources.json"
NOTICES = "THIRD_PARTY_NOTICES.md"


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.notices = self.root / NOTICES
        self.register = self.root / REGISTER
        self.record = json.loads((ROOT / REGISTER).read_text(encoding="utf-8"))
        self.sources = self.record["sources"]
        for name in (SCRIPT, "LICENSE", "LICENSES/Arm-MIT.txt", NOTICES):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
        self.write("src/math/portable.rs", "// " + self.sources["ARM"]["copyright"])
        self.asset = "docs/images/test.svg"
        self.write(self.asset, "<svg/>")
        self.record["inventory"]["files"] = {self.asset: hashlib.sha256(b"<svg/>").hexdigest()}
        self.save()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def save(self):
        self.write(REGISTER, json.dumps(self.record))

    def cli(self, error=None, mode="--check"):
        result = subprocess.run([sys.executable, SCRIPT, mode], cwd=self.root,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, int(error is not None), result.stderr)
        if error:
            self.assertIn(error, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
        return result

    def test_generate_is_stable_and_matches_checked_in_credits(self):
        expected = self.notices.read_bytes()
        self.notices.unlink()
        self.cli(mode="--generate")
        self.assertEqual(expected, self.notices.read_bytes())
        self.assertIn(b"MIT OR Apache-2.0", expected)
        for key in ("PHY", "INT", "NAT"):
            self.assertIn(self.sources[key]["commit"].encode(), expected)
            self.assertIn(self.sources[key]["copyright"].encode(), expected)
        self.record["sources"] = dict(reversed(list(self.sources.items())))
        self.save()
        self.cli(mode="--generate")
        self.assertEqual(expected, self.notices.read_bytes())
        self.cli()

    def test_stale_or_missing_notices(self):
        self.notices.unlink()
        self.cli("missing or stale")
        self.notices.write_bytes(b"stale")
        self.cli("missing or stale")
        self.assertEqual(self.notices.read_bytes(), b"stale")
        self.cli(mode="--generate")
        self.cli()

    def test_register_changes_require_regeneration(self):
        self.sources["NAT"]["description"] = "New credit."
        self.save()
        self.cli("missing or stale")
        self.cli(mode="--generate")
        self.assertIn(b"New credit.", self.notices.read_bytes())
        self.cli()

    def test_gpl_header_and_documentation(self):
        license_id = "GPL" + "-3.0-only"
        self.write("notes.md", "A discussion of " + license_id)
        self.cli()
        self.write("sample.rs", "// SPDX-License-Identifier: " + license_id)
        self.cli("prohibited GPL license")
        self.write("sample.rs", "// GNU General " + "Public License")
        self.cli("prohibited GPL license")

    def test_prohibited_origin_even_after_renaming(self):
        addon = "blender" + "/physika/addon.py"
        self.write(addon, "# synthetic fixture")
        self.cli("prohibited source")
        (self.root / addon).unlink()
        self.write("moved.py", "# Origin: " + addon)
        self.cli("prohibited source")
        self.write("moved.py", "import " + "bpy")
        self.cli("prohibited source")

    def test_prohibited_license_in_register_cannot_regenerate(self):
        original = self.notices.read_bytes()
        self.sources["SYM"]["selected"] = "GPL" + "-3.0-only"
        self.save()
        self.cli("prohibited GPL license", "--generate")
        self.assertEqual(self.notices.read_bytes(), original)

    def test_missing_copyright_in_license(self):
        path = self.root / "LICENSE"
        path.write_bytes(path.read_bytes().replace(self.sources["SYM"]["copyright"].encode(), b""))
        self.cli("missing copyright line")

    def test_missing_source_attribution(self):
        self.write("src/math/portable.rs", "// attribution removed")
        self.cli("missing source copyright")

    def test_missing_or_unknown_owner_in_register(self):
        del self.sources["INT"]["copyright"]
        self.save()
        self.cli("missing copyright or owner")
        self.sources["INT"]["copyright"] = "Copyright (c) 2026 Unknown"
        self.save()
        self.cli("missing copyright or owner")

    def test_modified_or_missing_license_text(self):
        path = self.root / self.sources["ARM"]["license"]
        path.write_bytes(path.read_bytes().replace(b"WITHOUT WARRANTY", b"WITH WARRANTY"))
        self.cli("license hash mismatch")
        path.unlink()
        self.cli("missing license text")

    def test_new_assets_need_a_record_of_origin(self):
        self.record["inventory"]["history"].clear()
        self.save()
        self.cli("missing inventory history")

    def test_reference_cannot_silently_become_a_port(self):
        self.sources["NAT"]["kind"] = "port"
        self.save()
        self.cli("reference only", "--generate")

    def test_asset_hash_and_missing_asset(self):
        self.write(self.asset, "<svg>changed</svg>")
        self.cli("asset hash mismatch")
        (self.root / self.asset).unlink()
        self.cli("missing inventory files")

    def test_unregistered_assets_and_prohibited_archives(self):
        for name in ("photo.PNG", "sample.wav", "coefficients.csv", "new.wgsl", "mesh.obj"):
            with self.subTest(name=name):
                self.write(name, "synthetic")
                self.cli("unregistered file")
                (self.root / name).unlink()
        self.write("addon.whl", "synthetic")
        self.cli("prohibited archive")

    def test_disguised_media(self):
        self.write("image.rs", "<svg/>")
        self.cli("unexpected SVG")
        (self.root / "image.rs").write_bytes(b"data\0")
        self.cli("unexpected binary")

    def test_unapproved_dedication(self):
        claim = "CC" + "0-1.0"
        self.write("credits.md", "Dedicated under " + claim)
        self.cli("no approved")
        (self.root / "credits.md").unlink()
        self.sources["SYM"]["selected"] = claim
        self.save()
        self.cli("no approved")

    def test_local_paths_in_source_and_register(self):
        private = "/Users" + "/example/private"
        self.write("sample.rs", "// " + private)
        result = self.cli("local home path")
        self.assertNotIn(private, result.stderr)
        (self.root / "sample.rs").unlink()
        self.sources["PHY"]["description"] = private
        self.save()
        self.write(REGISTER, self.register.read_text().replace("/", r"\/"))
        self.cli("local home path")

    def test_symlink_not_followed_on_generate(self):
        self.notices.unlink()
        try:
            self.notices.symlink_to("LICENSE")
        except OSError as error:
            self.skipTest(str(error))
        self.cli("regular file", "--generate")
        self.assertEqual((self.root / "LICENSE").read_bytes(), (ROOT / "LICENSE").read_bytes())

    def test_duplicate_keys(self):
        self.write(REGISTER, '{"version":1,"version":2}')
        self.cli("duplicate register key")


if __name__ == "__main__":
    unittest.main()
