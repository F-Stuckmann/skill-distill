"""Self-contained unit tests for the `session-skill-eval` mini-skill and its scripts."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent
SKILL_MD = SKILL_DIR / "SKILL.md"
AUDIT_SCRIPT = SKILL_DIR / "scripts" / "audit_session.py"
VALIDATE_SCRIPT = SKILL_DIR / "scripts" / "validate_skill.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load_module("session_skill_eval_audit_self", AUDIT_SCRIPT)
validate_mod = _load_module("session_skill_eval_validate_self", VALIDATE_SCRIPT)


def _write_jsonl(path: Path, rows: list[Any]) -> Path:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class SessionSkillEvalContractTest(unittest.TestCase):
    def test_session_skill_eval_passes_validator_and_encodes_required_steps(self) -> None:
        res = validate_mod.validate_skill(
            SKILL_DIR,
            repo_root=SKILL_DIR,
            max_lines=220,
            python_exe=sys.executable,
            check_cli_help=True,
        )
        self.assertTrue(res["ok"], f"Validation errors: {res['errors']}")
        self.assertLessEqual(res["checks"]["line_budget"]["lines"], 220)
        self.assertGreaterEqual(res["checks"]["links"]["checked"], 2)
        self.assertGreaterEqual(len(res["checks"]["cli_contracts"]["verified"]), 2)

        body = SKILL_MD.read_text(encoding="utf-8")
        for token in (
            "audit_session.py",
            "validate_skill.py",
            "Step 0",
            "Step 1",
            "Step 2",
            "Step 3",
            "Mandatory Pre-Edit Approval Gate",
            "Ask for Confirmation",
            "Step 4",
            "Step 5",
            "Unit-Testing",
            "references/audit-rubric.md",
            "references/unit-test-checklist.md",
        ):
            self.assertIn(token, body, f"SKILL.md missing required section/token: {token}")


class ValidateSkillUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="val_skill_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _make_valid_skill(self, slug: str = "demo-skill") -> Path:
        sdir = self.tmp / ".agents" / "skills" / slug
        (sdir / "references").mkdir(parents=True)
        (sdir / "scripts").mkdir(parents=True)
        (sdir / "references" / "guide.md").write_text("# Guide\n\nDetailed notes.\n", encoding="utf-8")
        (sdir / "scripts" / "tool.py").write_text(
            "import argparse\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--alpha', action='store_true')\n"
            "ap.add_argument('--beta', default='x')\n"
            "ap.parse_args()\n",
            encoding="utf-8",
        )
        (sdir / "SKILL.md").write_text(
            f"---\n"
            f"name: {slug}\n"
            f"description: >-\n"
            f"  Validate and run demo workflows deterministically.\n"
            f"  Use when testing the demo skill contract validator.\n"
            f"---\n\n"
            f"# Demo Skill\n\n"
            f"See [guide](./references/guide.md).\n\n"
            f"```bash\n"
            f"python3 ./scripts/tool.py --alpha --beta 1\n"
            f"```\n",
            encoding="utf-8",
        )
        return sdir

    def test_valid_skill_cli_json_and_markdown(self) -> None:
        sdir = self._make_valid_skill()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = validate_mod.main([str(sdir), "--repo-root", str(self.tmp), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])

        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            rc_md = validate_mod.main([str(sdir), "--repo-root", str(self.tmp)])
        self.assertEqual(rc_md, 0)
        self.assertIn("**PASS**", buf_md.getvalue())

    def test_rejects_broken_link_bad_flag_over_budget_and_leaks(self) -> None:
        sdir = self._make_valid_skill("bad-skill")
        fake_home = "/Users" + "/alice/secret"
        (sdir / "SKILL.md").write_text(
            "---\n"
            "name: wrong-name\n"
            "description: Too short\n"
            "---\n\n"
            "Broken [ref](./references/missing.md).\n"
            f"Private path {fake_home} and token SECRET_LEAK.\n\n"
            "```bash\n"
            "python3 ./scripts/tool.py --alpha --bogus-flag\n"
            "python3 ./scripts/nonexistent.py --foo\n"
            "```\n"
            + ("filler line\n" * 30),
            encoding="utf-8",
        )
        res = validate_mod.validate_skill(
            sdir,
            repo_root=self.tmp,
            max_lines=20,
            forbid_patterns=["SECRET_LEAK"],
            python_exe=sys.executable,
            check_cli_help=True,
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["checks"]["frontmatter"]["ok"])
        self.assertFalse(res["checks"]["line_budget"]["ok"])
        self.assertFalse(res["checks"]["links"]["ok"])
        self.assertFalse(res["checks"]["cli_contracts"]["ok"])
        self.assertFalse(res["checks"]["leak_hygiene"]["ok"])
        err_blob = "\n".join(res["errors"])
        self.assertIn("--bogus-flag", err_blob)
        self.assertIn("nonexistent.py", err_blob)
        self.assertIn("macos_home_path", err_blob)
        self.assertIn("SECRET_LEAK", err_blob)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = validate_mod.main([str(sdir), "--repo-root", str(self.tmp), "--max-lines", "20"])
        self.assertEqual(rc, 1)

    def test_ignores_archived_conversations_during_leak_scan(self) -> None:
        sdir = self._make_valid_skill("archive-ok")
        conv = sdir / "conversations" / "run1"
        conv.mkdir(parents=True)
        fake_path = "/Users" + "/alice/repo"
        (conv / "reproducer.json").write_text(json.dumps({"path": fake_path}) + "\n", encoding="utf-8")
        res = validate_mod.validate_skill(sdir, repo_root=self.tmp, python_exe=sys.executable)
        self.assertTrue(res["ok"], res["errors"])

    def test_expected_name_forbid_file_and_compound_bash_lines(self) -> None:
        sdir = self.tmp / "skill"
        sdir.mkdir()
        scripts = sdir / "scripts"
        scripts.mkdir()
        (scripts / "demo.py").write_text(
            "import argparse\np = argparse.ArgumentParser()\np.add_argument('--ok', action='store_true')\np.parse_args()\n",
            encoding="utf-8",
        )
        (sdir / "SKILL.md").write_text(
            "---\r\nname: \"my-distilled-skill\"\r\ndescription: Skill for validating expected_name and compound lines. Use when testing.\r\n---\r\n\r\n"
            "```bash\npython3 ./scripts/demo.py --ok && grep --color=auto foo bar\n```\n",
            encoding="utf-8",
        )
        res = validate_mod.validate_skill(sdir, repo_root=self.tmp, expected_name="my-distilled-skill", python_exe=sys.executable)
        self.assertTrue(res["ok"], res["errors"])
        forbid_f = self.tmp / "domain_terms.txt"
        forbid_f.write_text("# comment\ngrep\n", encoding="utf-8")
        res_leak = validate_mod.validate_skill(
            sdir, repo_root=self.tmp, expected_name="my-distilled-skill", forbid_file=forbid_f, python_exe=sys.executable
        )
        self.assertFalse(res_leak["ok"])
        self.assertTrue(any("forbidden_token" in e for e in res_leak["errors"]))


class AuditSessionUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="audit_sess_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _make_target_skill(self) -> Path:
        sdir = self.tmp / "target-skill"
        sdir.mkdir()
        (sdir / "SKILL.md").write_text(
            "---\n"
            "name: target-skill\n"
            "description: Target skill for testing session coverage audit. Use when testing.\n"
            "---\n\n"
            "```bash\n"
            "python3 scripts/used_tool.py --flag 1\n"
            "python3 scripts/unused_tool.py --check\n"
            "python3 scripts/flaky_tool.py --run\n"
            "```\n",
            encoding="utf-8",
        )
        return sdir

    def test_antigravity_audit_coverage_adhoc_errors_streaks_and_costs(self) -> None:
        skill = self._make_target_skill()
        log = _write_jsonl(
            self.tmp / "ag.jsonl",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nAudit our pipeline\n</USER_REQUEST>"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-4-neon-high",
                    "input_tokens": 10000,
                    "cache_read_tokens": 40000,
                    "output_tokens": 1000,
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": '"python3 scripts/used_tool.py --flag 1"'}},
                        {"name": "run_command", "args": {"CommandLine": '"python3 -c \\"print(1)\\" | python3 -m json.tool"'}},
                        {"name": "write_file", "args": {"Path": '"scratch/custom_probe.py"', "Content": '"print(1)"'}},
                    ],
                },
                {"step_index": 2, "type": "GENERIC", "exit_code": 0, "content": "OK"},
                {"step_index": 3, "type": "GENERIC", "exit_code": 1, "content": "bash: command substitution: syntax error"},
                {"step_index": 4, "type": "GENERIC", "exit_code": 0, "content": "Created file."},
                {
                    "step_index": 5,
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-4-neon-high",
                    "input_tokens": 5000,
                    "cache_read_tokens": 45000,
                    "output_tokens": 500,
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": '"python3 scripts/flaky_tool.py --run"'}},
                        {"name": "run_command", "args": {"CommandLine": '"python3 scripts/flaky_tool.py --run"'}},
                        {"name": "invoke_subagent", "args": {"Role": '"Analyst"', "TypeName": '"research"'}},
                    ],
                },
                {"step_index": 6, "type": "GENERIC", "exit_code": 1, "content": "OSError: Read-only file system"},
                {"step_index": 7, "type": "GENERIC", "exit_code": 1, "content": "Runner timed out after 30s"},
                {"step_index": 8, "type": "GENERIC", "exit_code": 0, "content": "Subagent launched"},
                "{corrupt json line that must be counted, not silently dropped",
            ],
        )

        rep = audit_mod.audit_session(log, skill_path=skill)
        self.assertEqual(rep["format"], "antigravity")
        self.assertEqual(rep["line_range"]["malformed_lines"], 1)
        self.assertEqual(rep["overview"]["tool_calls"], 6)
        self.assertEqual(rep["overview"]["tool_errors"], 3)
        by_script = {r["script"]: r for r in rep["skill_coverage"]["scripts"]}
        self.assertEqual(by_script["scripts/used_tool.py"]["status"], "USED")
        self.assertEqual(by_script["scripts/unused_tool.py"]["status"], "UNUSED")
        self.assertEqual(by_script["scripts/flaky_tool.py"]["status"], "HIGH_ERROR")

        one_liner = audit_mod.format_audit_one_liner(rep)
        self.assertIn("scripts_unused=1", one_liner)
        self.assertIn("high_err=1", one_liner)
        self.assertIn("retry_streaks=1", one_liner)

    def test_multi_harness_detection_and_fail_clear_errors(self) -> None:
        ce_log = _write_jsonl(
            self.tmp / "ce.jsonl",
            [
                {"type": "thread.started"},
                {"type": "item.completed", "item": {"type": "command_execution", "command": "echo hi", "aggregated_output": "hi", "exit_code": 0}},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "Done"}},
            ],
        )
        rc_ce = audit_mod.audit_session(ce_log)
        self.assertEqual(rc_ce["format"], "codex-exec")
        self.assertFalse(rc_ce["tokens_and_cost"]["measured"])
        self.assertIsNone(rc_ce["tokens_and_cost"]["input_tokens"])

        bad = _write_jsonl(self.tmp / "bad.jsonl", [{"hello": "world"}])
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc = audit_mod.main([str(bad)])
        self.assertEqual(rc, 2)
        self.assertIn("Unrecognized session log format", err_buf.getvalue())

    def test_checkpoint_recording_and_since_last(self) -> None:
        cp_file = self.tmp / "checkpoints.json"
        brain_log = self.tmp / "brain" / "5eaf7cad-3dda-4a6d-9828-6e59a558842b" / ".system_generated" / "logs" / "transcript.jsonl"
        brain_log.parent.mkdir(parents=True)
        _write_jsonl(
            brain_log,
            [
                {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-12-19T01:00:00Z", "content": "<USER_REQUEST>Turn 1</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "created_at": "2026-12-19T01:01:00Z", "content": "Ack 1"},
            ],
        )
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = audit_mod.main([str(brain_log), "--checkpoint-file", str(cp_file), "--record-checkpoint", "--note", "pass1", "--json"])
        self.assertEqual(rc1, 0)
        self.assertEqual(json.loads(buf1.getvalue())["checkpoint"]["last_audited_line"], 2)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = audit_mod.main([str(brain_log), "--checkpoint-file", str(cp_file), "--since-last", "--json"])
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["up_to_date"])


if __name__ == "__main__":
    unittest.main()
