"""Unit tests for skill-distill modular subskill unit-testing, mockers, and suite gates."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DISTILL_ROOT = Path(__file__).resolve().parent.parent
DISTILL_PY = SKILL_DISTILL_ROOT / "skills" / "skill-distill" / "scripts" / "distill.py"


class DistillUnitModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_distill_unit_"))
        self.prompt = self.tmp / "prompt.md"
        self.prompt.write_text("Test prompt for subskill\n", encoding="utf-8")
        self.seed_skill = self.tmp / "seed_skill"
        self.seed_skill.mkdir()
        (self.seed_skill / "SKILL.md").write_text("# Seed Skill\n", encoding="utf-8")
        (self.seed_skill / "conversations").mkdir()
        (self.seed_skill / "conversations" / "secret.jsonl").write_text("{}\n", encoding="utf-8")
        self.extra_skill = self.tmp / "helper_skill"
        self.extra_skill.mkdir()
        (self.extra_skill / "SKILL.md").write_text("# Helper Skill\n", encoding="utf-8")

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(DISTILL_PY), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_init_mode_variant_seed_skill_and_check_unit(self) -> None:
        run_dir = self.tmp / "runs" / "sub1_mock"
        r = self._run(
            "init",
            str(run_dir),
            "--prompt",
            str(self.prompt),
            "--student",
            "codex:gpt-6.2-sol",
            "--base",
            "empty",
            "--mode",
            "mock",
            "--variant",
            "missing_keys",
            "--seed-skill",
            str(self.seed_skill),
            "--extra-skill",
            str(self.extra_skill),
            "--unit-tests",
            f"{sys.executable} -c 'print(\"unit_ok\")'",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        cfg = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["mode"], "mock")
        self.assertEqual(cfg["variant"], "missing_keys")
        self.assertEqual(len(cfg["extra_skills"]), 1)
        self.assertTrue((run_dir / "skill" / "SKILL.md").is_file())
        # conversations/ must never be copied into seeded trial skill
        self.assertFalse((run_dir / "skill" / "conversations").exists())

        chk = self._run("check-unit", str(run_dir))
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
        self.assertIn("check-unit PASS", chk.stdout)

    def test_depends_on_gate_blocks_until_prerequisite_passes(self) -> None:
        dep = self.tmp / "runs" / "dep_subskill"
        e2e = self.tmp / "runs" / "e2e_run"
        self.assertEqual(
            self._run("init", str(dep), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol", "--base", "empty", "--mode", "mock").returncode,
            0,
        )
        self.assertEqual(
            self._run(
                "init",
                str(e2e),
                "--prompt",
                str(self.prompt),
                "--student",
                "codex:gpt-6.2-sol",
                "--base",
                "empty",
                "--mode",
                "e2e",
                "--variant",
                "partial_80",
                "--depends-on",
                str(dep),
            ).returncode,
            0,
        )
        blocked = self._run("check-unit", str(e2e))
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("BLOCKED", blocked.stdout)

        # Record a passing verdict on dep -> e2e gate unlocks
        (dep / "iters" / "01" / "t1").mkdir(parents=True)
        self.assertEqual(
            self._run("verdict", str(dep), "--iter", "1", "--trial", "1", "--verdict", "match", "--score", "9.5").returncode,
            0,
        )
        unblocked = self._run("check-unit", str(e2e))
        self.assertEqual(unblocked.returncode, 0, unblocked.stdout + unblocked.stderr)
        self.assertIn("[PASS] dep_subskill", unblocked.stdout)

    def test_suite_init_check_unit_and_status(self) -> None:
        suite_path = self.tmp / "suite.json"
        suite_path.write_text(
            json.dumps(
                {
                    "runs_dir": "suite_runs",
                    "defaults": {
                        "student": "codex:gpt-6.2-sol",
                        "base": "empty",
                        "prompt": "prompt.md",
                        "unit_tests": f"{sys.executable} -c 'print(\"ok\")'",
                    },
                    "cases": [
                        {"id": "s2_mock", "mode": "mock", "variant": "subset_isa", "seed_skill": "seed_skill"},
                        {"id": "s1_missing", "mode": "live", "variant": "missing_keys", "depends_on": ["s2_mock"]},
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.assertEqual(self._run("suite", str(suite_path), "--action", "init").returncode, 0)
        st = self._run("suite", str(suite_path), "--action", "status")
        self.assertEqual(st.returncode, 0)
        self.assertIn("s2_mock", st.stdout)
        self.assertIn("s1_missing", st.stdout)

        chk = self._run("suite", str(suite_path), "--action", "check-unit", "--only", "s2_mock")
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

    def test_single_session_token_audit_flags_bloat_and_cli_works(self) -> None:
        run_dir = self.tmp / "runs" / "tok_pilot"
        self.assertEqual(
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol", "--base", "empty", "--mode", "mock").returncode,
            0,
        )
        t1 = run_dir / "iters" / "01" / "t1"
        (t1 / "trace").mkdir(parents=True)
        (t1 / "evidence").mkdir(parents=True)
        (t1 / "workspace").mkdir(parents=True)
        # Simulate a single bloated -k 1 session with early raw JSON dump, source reads, and 3 failed commands
        events = [
            {"item": {"type": "command_execution", "status": "completed", "command": "cat .skill/s/SKILL.md", "aggregated_output": "x" * 2000, "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "cat data/isa/rdna35.json", "aggregated_output": "{" + ("a" * 20000) + "}", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "cat scripts/calibrate_isa.py", "aggregated_output": "y" * 18000, "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "failed", "command": "python3 scripts/concept_bench.py --bad", "aggregated_output": "err", "exit_code": 1}},
            {"item": {"type": "command_execution", "status": "failed", "command": "python3 scripts/concept_bench.py --bad2", "aggregated_output": "err", "exit_code": 1}},
            {"item": {"type": "command_execution", "status": "failed", "command": "python3 scripts/concept_bench.py --bad3", "aggregated_output": "err", "exit_code": 1}},
            {"item": {"type": "command_execution", "status": "completed", "command": "echo done", "aggregated_output": "done", "exit_code": 0}},
        ]
        (t1 / "trace" / "session.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        (t1 / "evidence" / "usage.json").write_text(
            json.dumps({"input_tokens": 350000, "uncached_input_tokens": 40000, "cached_input_tokens": 310000, "output_tokens": 4000, "cost_usd": 0.27}),
            encoding="utf-8",
        )
        r = self._run("audit-tokens", str(run_dir), "--iter", "1", "--trial", "1", "--refresh")
        self.assertEqual(r.returncode, 0, r.stderr)
        for flag in ("EARLY_CONTEXT_BLOAT", "RAW_JSON_DUMP", "EXCESSIVE_SOURCE_READ", "HIGH_ERROR_RATE", "LARGE_SINGLE_OUTPUT", "HIGH_CONTEXT_PER_CMD"):
            self.assertIn(flag, r.stdout)
        ta = json.loads((t1 / "evidence" / "token_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(ta["commands"], 7)
        self.assertEqual(ta["errors"], 3)


if __name__ == "__main__":
    unittest.main()
