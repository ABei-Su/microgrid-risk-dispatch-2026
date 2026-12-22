"""Check the published files directly, before loading the solver stack."""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PackageIntegrityTests(unittest.TestCase):
    def test_frozen_package(self):
        path = ROOT / "source_code/config/package_integrity.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 35)
        for name, expected in manifest.items():
            with self.subTest(name=name):
                data = (ROOT / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
