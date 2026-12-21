"""Top-level test discovery bridge for all self-contained skills in `skill-distill/skills/`."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for test_file in sorted((ROOT / "skills").glob("*/tests/test_*.py")):
        skill_slug = test_file.parent.parent.name.replace("-", "_")
        mod_name = f"_skill_distill_test_{skill_slug}_{test_file.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, test_file)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        suite.addTests(loader.loadTestsFromModule(mod))
    return suite


if __name__ == "__main__":
    unittest.main()
