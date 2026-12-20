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
        # Domain-agnostic session (a generic web/infra deploy.py CLI, zero GPU-specific names!)
        events = [
            {"item": {"type": "command_execution", "status": "completed", "command": "ls src", "aggregated_output": "a\nb\n", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "ls config", "aggregated_output": "c\n", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "git status --short", "aggregated_output": "M x\n", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "git status --short", "aggregated_output": "M x\n", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "cat tools/deploy.py", "aggregated_output": "x" * 20000, "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "python3 tools/deploy.py --help", "aggregated_output": "usage: deploy.py", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "failed", "command": "python3 tools/deploy.py --bad", "aggregated_output": "error: unrecognized arguments: --bad", "exit_code": 2}},
            {"item": {"type": "command_execution", "status": "completed", "command": "python3 tools/deploy.py --env staging", "aggregated_output": "{" + ("k" * 16000) + "}", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "jq '.status' /tmp/out.json", "aggregated_output": "ok", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "python3 tools/deploy.py --status > /tmp/s.json", "aggregated_output": "", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "python3 -c \"import json; print(json.load(open('/tmp/s.json')))\"", "aggregated_output": "ok", "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "failed", "command": "pytest tests/test_deploy.py", "aggregated_output": "AssertionError", "exit_code": 1}},
            {"item": {"type": "command_execution", "status": "failed", "command": "pytest tests/test_deploy.py", "aggregated_output": "AssertionError", "exit_code": 1}},
            {"item": {"type": "command_execution", "status": "completed", "command": "echo done", "aggregated_output": "done", "exit_code": 0}},
        ]
        (t1 / "trace" / "session.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        (t1 / "evidence" / "usage.json").write_text(
            json.dumps({"input_tokens": 560000, "uncached_input_tokens": 50000, "cached_input_tokens": 510000, "output_tokens": 4000, "cost_usd": 0.38}),
            encoding="utf-8",
        )
        r = self._run("audit-tokens", str(run_dir), "--iter", "1", "--trial", "1", "--refresh", "--for-agent")
        self.assertEqual(r.returncode, 0, r.stderr)
        for code in (
            "TOOL_SOURCE_READ_BEFORE_USE",
            "TOOL_USAGE_UNCLEAR",
            "TOOL_OUTPUT_TOO_VERBOSE",
            "OUTPUT_REPARSED_BY_AGENT",
            "EARLY_CONTEXT_BLOAT",
            "UNBATCHED_READ_STREAK",
            "REDUNDANT_CALL",
            "HIGH_ERROR_RATE",
            "HIGH_CONTEXT_PER_CMD",
        ):
            self.assertIn(code, r.stdout, f"Missing expected universal finding {code}")
        self.assertIn("Teacher Agent Next Action", r.stdout)

        rj = self._run("audit-tokens", str(run_dir), "--iter", "1", "--trial", "1", "--json")
        self.assertEqual(rj.returncode, 0, rj.stderr)
        ta = json.loads(rj.stdout)
        self.assertEqual(ta["schema"], "token_audit_v2")
        self.assertEqual(ta["commands"], 14)
        self.assertEqual(ta["errors"], 3)
        self.assertIn("deploy.py", ta["by_tool"])

    def test_token_audit_supports_claude_tool_use_logs(self) -> None:
        sys.path.insert(0, str(DISTILL_PY.parent))
        import token_audit

        claude_log = self.tmp / "claude.jsonl"
        rows = [
            {"message": {"content": [{"type": "tool_use", "id": "u1", "name": "Read", "input": {"file_path": "scripts/migrator.py"}}]}},
            {"message": {"content": [{"type": "tool_result", "tool_use_id": "u1", "content": "def main(): pass\n" * 600, "is_error": False}]}},
            {"message": {"content": [{"type": "tool_use", "id": "u2", "name": "Bash", "input": {"command": "python3 scripts/migrator.py --dry-run"}}]}},
            {"message": {"content": [{"type": "tool_result", "tool_use_id": "u2", "content": "error: unrecognized arguments: --dry-run", "is_error": True}]}},
            {"message": {"content": [{"type": "tool_use", "id": "u3", "name": "Bash", "input": {"command": "python3 scripts/migrator.py --check"}}]}},
            {"message": {"content": [{"type": "tool_result", "tool_use_id": "u3", "content": "ok", "is_error": False}]}},
        ]
        claude_log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        rep = token_audit.audit_session(claude_log, usage={"input_tokens": 90000, "cached_input_tokens": 75000, "output_tokens": 1200, "cost_usd": 0.08})
        codes = {f["code"] for f in rep["findings"]}
        self.assertIn("TOOL_SOURCE_READ_BEFORE_USE", codes)
        self.assertIn("TOOL_USAGE_UNCLEAR", codes)
        self.assertIn("migrator.py", rep["by_tool"])

    def test_token_audit_avoids_false_positives_on_read_batches_and_missing_dirs(self) -> None:
        sys.path.insert(0, str(DISTILL_PY.parent))
        import token_audit

        log = self.tmp / "clean_reads.jsonl"
        events = [
            {"item": {"type": "command_execution", "status": "failed", "command": "cat SKILL.md; ls scratch", "aggregated_output": "ls: cannot access 'scratch': No such file or directory", "exit_code": 2}},
            {"item": {"type": "command_execution", "status": "completed", "command": "sed -n '1,40p' app.py", "aggregated_output": "x" * 5000, "exit_code": 0}},
            {"item": {"type": "command_execution", "status": "completed", "command": "sed -n '41,80p' app.py", "aggregated_output": "y" * 5000, "exit_code": 0}},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        rep = token_audit.audit_session(log, usage={"input_tokens": 30000, "cached_input_tokens": 20000, "output_tokens": 500, "cost_usd": 0.03})
        codes = {f["code"] for f in rep["findings"]}
        self.assertNotIn("TOOL_USAGE_UNCLEAR", codes)
        self.assertNotIn("OUTPUT_REPARSED_BY_AGENT", codes)


if __name__ == "__main__":
    unittest.main()
