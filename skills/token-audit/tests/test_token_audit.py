"""Self-contained unit tests for the token-audit mini-skill and CLI."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = SKILL_DIR / "scripts" / "token_audit.py"
VALIDATOR_PATH = SKILL_DIR.parent / "session-skill-eval" / "scripts" / "validate_skill.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


token_audit = _load_module("token_audit_self", SCRIPT_PATH)


class TokenAuditMiniSkillTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="token_audit_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_skill_contract_passes_validator(self) -> None:
        if not VALIDATOR_PATH.is_file():
            self.skipTest("Sibling validate_skill.py not found")
        validate_mod = _load_module("validate_skill_for_token_audit", VALIDATOR_PATH)
        res = validate_mod.validate_skill(
            SKILL_DIR,
            repo_root=SKILL_DIR,
            max_lines=220,
            python_exe=sys.executable,
            check_cli_help=True,
        )
        self.assertTrue(res["ok"], f"token-audit contract errors: {res['errors']}")

    def test_detects_all_nine_universal_waste_findings_and_cli_modes(self) -> None:
        trace = self.tmp / "codex_exec.jsonl"
        usage_file = self.tmp / "usage.json"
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
        trace.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        usage_file.write_text(
            json.dumps({"input_tokens": 560000, "uncached_input_tokens": 50000, "cached_input_tokens": 510000, "output_tokens": 4000, "cost_usd": 0.38}),
            encoding="utf-8",
        )

        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            rc = token_audit.main([str(trace), str(usage_file), "--for-agent"])
        self.assertEqual(rc, 0)
        md = buf_md.getvalue()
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
            self.assertIn(code, md, f"Missing expected finding {code}")
        self.assertIn("Teacher Agent Next Action", md)

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_j = token_audit.main([str(trace), str(usage_file), "--json"])
        self.assertEqual(rc_j, 0)
        payload = json.loads(buf_json.getvalue())
        self.assertEqual(payload["schema"], "token_audit_v2")
        self.assertEqual(payload["commands"], 14)
        self.assertEqual(payload["errors"], 3)
        self.assertIn("deploy.py", payload["by_tool"])

    def test_claude_and_antigravity_transcripts_supported(self) -> None:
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

        ag_log = self.tmp / "ag.jsonl"
        ag_rows = [
            {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": "scripts/helper.py"}}]},
            {"type": "GENERIC", "exit_code": 0, "content": "x" * 10000},
            {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python3 scripts/helper.py --run"}}]},
            {"type": "GENERIC", "exit_code": 0, "content": "ok"},
        ]
        ag_log.write_text("\n".join(json.dumps(r) for r in ag_rows) + "\n", encoding="utf-8")
        ag_rep = token_audit.audit_session(ag_log)
        self.assertIn("TOOL_SOURCE_READ_BEFORE_USE", {f["code"] for f in ag_rep["findings"]})

    def test_avoids_false_positives_on_read_batches_and_missing_dirs(self) -> None:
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
