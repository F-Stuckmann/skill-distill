"""Self-contained unit tests for `eval_triggers.py` and ATIF support in `audit_session.py`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
EVAL_TRIGGERS_PY = SKILL_DIR / "scripts" / "eval_triggers.py"
AUDIT_SESSION_PY = SKILL_DIR / "scripts" / "audit_session.py"
REPO_SKILLS_DIR = SKILL_DIR.parent


class EvalTriggersUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_eval_triggers_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(EVAL_TRIGGERS_PY), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_lexical_routing_precision_recall_and_sibling_confusion(self) -> None:
        cases = [
            {
                "id": "pos_direct",
                "prompt": "distill this session into a skill for omp with deepseek",
                "should_trigger": True,
                "category": "direct",
            },
            {
                "id": "pos_paraphrase",
                "prompt": "teach qwen in codex to reproduce this coding-agent session",
                "should_trigger": True,
                "category": "paraphrase",
            },
            {
                "id": "neg_exclusion",
                "prompt": "fine-tuning a general-purpose skill from scratch with no reference session",
                "should_trigger": False,
                "category": "near_miss",
            },
            {
                "id": "sib_token_audit",
                "prompt": "audit token spend, context amplification, and tool-friction waste on this transcript",
                "should_trigger": False,
                "expected_skill": "token-audit",
                "category": "sibling",
            },
            {
                "id": "sib_memory_kb",
                "prompt": "audit our SQLite FTS5 memory databank for schema gaps and auto-population",
                "should_trigger": False,
                "expected_skill": "memory-kb-audit",
                "category": "sibling",
            },
            {
                "id": "neg_unrelated",
                "prompt": "what is the capital of France?",
                "should_trigger": False,
                "category": "negative",
            },
        ]
        cases_p = self.tmp / "triggers.jsonl"
        cases_p.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")

        r = self._run(
            "--skill",
            str(REPO_SKILLS_DIR / "skill-distill"),
            "--skills-dir",
            str(REPO_SKILLS_DIR),
            "--cases",
            str(cases_p),
            "--min-f1",
            "0.8",
            "--max-fpr",
            "0.1",
            "--json",
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual(rep["schema"], "skill_trigger_eval_v1")
        self.assertTrue(rep["ok"])
        self.assertGreaterEqual(rep["metrics"]["f1"], 0.8)
        self.assertEqual(rep["counts"]["fp"], 0)
        self.assertIn("token-audit", rep["confusion_matrix"])
        self.assertIn("memory-kb-audit", rep["confusion_matrix"])

    def test_runner_mode_and_fail_closed_gates(self) -> None:
        mock_runner = self.tmp / "runner.py"
        mock_runner.write_text(
            "import json, os\n"
            "p = os.environ['TRIGGER_PROMPT'].lower()\n"
            "res = ['token-audit'] if 'token' in p else []\n"
            "print(json.dumps({'triggered_skills': res}))\n",
            encoding="utf-8",
        )
        cases = [
            {"id": "c1", "prompt": "audit token spend", "should_trigger": True},
            {"id": "c2", "prompt": "completely unrelated", "should_trigger": False},
            {"id": "c3", "prompt": "context bloat check", "should_trigger": True},  # missed by mock runner
        ]
        cases_p = self.tmp / "cases.json"
        cases_p.write_text(json.dumps(cases), encoding="utf-8")

        # Should fail closed when --min-f1 0.90 is violated (recall=0.5, precision=1.0 -> F1=0.6667)
        r_fail = self._run(
            "--skill",
            str(REPO_SKILLS_DIR / "token-audit"),
            "--cases",
            str(cases_p),
            "--mode",
            "runner",
            "--runner-cmd",
            f"{sys.executable} {mock_runner}",
            "--min-f1",
            "0.90",
            "--json",
        )
        self.assertNotEqual(r_fail.returncode, 0)
        rep = json.loads(r_fail.stdout)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["counts"]["tp"], 1)
        self.assertEqual(rep["counts"]["fn"], 1)
        self.assertEqual(rep["counts"]["tn"], 1)

    def test_audit_session_reads_atif_and_opencode(self) -> None:
        atif_doc = {
            "schema_version": "ATIF-v1.6",
            "session_id": "harbor_trial_1",
            "agent": {"name": "codex", "model_name": "gpt-6"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Verify staging deploy"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Running check",
                    "tool_calls": [
                        {
                            "tool_call_id": "call_1",
                            "function_name": "shell",
                            "arguments": {"command": "python3 -c \"print('bypass')\""},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": "call_1", "content": "bypass\n", "is_error": False, "exit_code": 0}]
                    },
                },
            ],
            "final_metrics": {
                "total_prompt_tokens": 5000,
                "total_cached_tokens": 3000,
                "total_completion_tokens": 400,
                "total_reasoning_tokens": 100,
                "total_cost_usd": 0.0123,
                "total_steps": 2,
            },
        }
        atif_p = self.tmp / "trajectory.json"
        atif_p.write_text(json.dumps(atif_doc, indent=2), encoding="utf-8")

        r = subprocess.run(
            [sys.executable, str(AUDIT_SESSION_PY), str(atif_p), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        sa = json.loads(r.stdout)
        self.assertEqual(sa["format"], "atif")
        self.assertEqual(sa["adhoc_and_repetition"]["inline_python_c_count"], 1)
        self.assertEqual(sa["tokens_and_cost"]["input_tokens"], 5000)
        self.assertEqual(sa["tokens_and_cost"]["cached_input_tokens"], 3000)
        self.assertEqual(sa["tokens_and_cost"]["cost_usd"], 0.0123)


if __name__ == "__main__":
    unittest.main()
