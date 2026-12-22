"""Self-contained unit tests for `skill-distill` (modular subskills, mockers, suite gates, and integrated mini-skill actions)."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
DISTILL_PY = SKILL_DIR / "scripts" / "distill.py"


class DistillUnitModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_distill_unit_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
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
        self.assertFalse((run_dir / "skill" / "conversations").exists())

        chk = self._run("check-unit", str(run_dir))
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
        self.assertIn("check-unit PASS", chk.stdout)

    def test_workflow_analysis_fail_closed_gate_and_edge_cases(self) -> None:
        ref_log = self.tmp / "ref.jsonl"
        ref_log.write_text(
            json.dumps({"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>solve task</USER_REQUEST>"}) + "\n"
            + json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": "done", "tool_calls": []}) + "\n",
            encoding="utf-8",
        )
        run_dir = self.tmp / "runs" / "gated_ref"
        r = self._run(
            "init",
            str(run_dir),
            "--prompt",
            str(self.prompt),
            "--student",
            "codex:gpt-6.2-sol",
            "--base",
            "empty",
            "--reference",
            str(ref_log),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        wa = run_dir / "reference" / "workflow_analysis.md"
        self.assertTrue(wa.is_file())

        # Unfilled template with TODOs must fail check-analysis, check-unit, and candidate trial
        ca_fail = self._run("check-analysis", str(run_dir))
        self.assertNotEqual(ca_fail.returncode, 0)
        self.assertIn("TODO", ca_fail.stdout)
        cu_fail = self._run("check-unit", str(run_dir))
        self.assertNotEqual(cu_fail.returncode, 0)
        self.assertIn("[FAIL] workflow_analysis.md", cu_fail.stdout)
        tr_fail = self._run("trial", str(run_dir), "-k", "1")
        self.assertNotEqual(tr_fail.returncode, 0)
        self.assertIn("Blocked candidate trial", tr_fail.stderr)

        # Missing line citations (no L<n>) and missing section must also fail
        wa.write_text(
            "# Analysis\n\n## Outer Iterative Workflow & Cadence\nRun, diagnose, fix, verify, generalize.\n",
            encoding="utf-8",
        )
        ca_bad = self._run("check-analysis", str(wa), "--json")
        self.assertNotEqual(ca_bad.returncode, 0)
        parsed = json.loads(ca_bad.stdout)
        self.assertFalse(parsed["ok"])
        self.assertTrue(any("citation" in e for e in parsed["errors"]))
        self.assertTrue(any("missing required section" in e for e in parsed["errors"]))

        # Complete analysis with all 5 sections + >=2 line citations passes check-analysis & check-unit
        wa.write_text(
            "\n".join(
                [
                    "# Reference Workflow & Transcript Analysis",
                    "",
                    "## Outer Iterative Workflow & Cadence",
                    "- Audit data -> run baseline -> 5-layer forensics -> fix -> matched verify -> generalize/perf every 2-3 rounds.",
                    "",
                    "## Why & How Problem-Solving Principles",
                    "- Stop before scaling so data/oracle bugs are never amplified; verify with matched-pair metrics and zero-retrain ablations.",
                    "",
                    "## Line-Numbered Transcript Evidence",
                    "- L1-L40: baseline framing and representation audit; L120-L185: forensic autopsy and generalization review.",
                    "",
                    "## Scratch Scripts & Inline Probes Analyzed",
                    "- Inspected full body of scratch/forensic_audit.py and inline probes at L50 and L140.",
                    "",
                    "## Skill / Subskill Decomposition",
                    "- One goal-seeking orchestrator plus four method-focused subskills separated by workflow and hardware lane.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ca_ok = self._run("check-analysis", str(run_dir))
        self.assertEqual(ca_ok.returncode, 0, ca_ok.stdout + ca_ok.stderr)
        cu_ok = self._run("check-unit", str(run_dir))
        self.assertEqual(cu_ok.returncode, 0, cu_ok.stdout + cu_ok.stderr)
        self.assertIn("[PASS] workflow_analysis.md", cu_ok.stdout)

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

    def test_callable_mini_skill_actions_trial_and_standalone_modes(self) -> None:
        run_dir = self.tmp / "runs" / "mini_pilot"
        self.assertEqual(
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol", "--base", "empty", "--mode", "mock", "--name", "mini-pilot").returncode,
            0,
        )
        # Write a valid contract-compliant skill into run/skill and iters/01/skill
        valid_skill_md = (
            "---\n"
            "name: mini-pilot\n"
            "description: Run deterministic deploy verification workflow for staging targets. Use when deploying.\n"
            "---\n\n"
            "# Deploy Skill\n\n"
            "```bash\n"
            "python3 ./scripts/deploy.py --check\n"
            "```\n"
        )
        for sbase in (run_dir / "skill", run_dir / "iters" / "01" / "skill"):
            (sbase / "scripts").mkdir(parents=True, exist_ok=True)
            (sbase / "scripts" / "deploy.py").write_text(
                "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--check', action='store_true')\nap.parse_args()\n",
                encoding="utf-8",
            )
            (sbase / "SKILL.md").write_text(valid_skill_md, encoding="utf-8")

        t1 = run_dir / "iters" / "01" / "t1"
        ws = t1 / "workspace"
        (ws / "data" / "targets").mkdir(parents=True)
        (ws / "scripts").mkdir(parents=True)
        (t1 / "trace").mkdir(parents=True)
        (t1 / "evidence").mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
        (ws / "data" / "targets" / "staging.json").write_text(
            json.dumps({"target_id": "staging", "latency_ms": 14.2, "notes": "primary staging target"}),
            encoding="utf-8",
        )
        (ws / "data" / "targets" / "prod.json").write_text(
            json.dumps({"target_id": "prod", "latency_ms": 9.8, "notes": "production cluster"}),
            encoding="utf-8",
        )
        (ws / "scripts" / "bench_targets.py").write_text(
            "import json\n# --out /tmp/bench.json\njson.dump({}, open('/tmp/b.json', 'w'))\n",
            encoding="utf-8",
        )

        events = [
            {"type": "thread.started"},
            {"type": "item.completed", "item": {"type": "command_execution", "status": "completed", "command": "cat data/targets/staging.json", "aggregated_output": "ok\n", "exit_code": 0}},
            {"type": "item.completed", "item": {"type": "command_execution", "status": "completed", "command": "jq '.latency_ms' data/targets/staging.json", "aggregated_output": "14.2\n", "exit_code": 0}},
            {"type": "item.completed", "item": {"type": "command_execution", "status": "completed", "command": "python3 -c \"print('adhoc')\"", "aggregated_output": "adhoc\n", "exit_code": 0}},
            {"type": "item.completed", "item": {"type": "command_execution", "status": "completed", "command": "python3 scripts/bench_targets.py --out /tmp/b.json", "aggregated_output": "ok\n", "exit_code": 0}},
        ]
        trace_p = t1 / "trace" / "session.jsonl"
        trace_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

        # 1. evidence runs all 3 mini-skills automatically + report renders all 3 sections
        ev = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev.returncode, 0, ev.stderr)
        self.assertIn("kb=greenfield(worth=high", ev.stdout)
        self.assertTrue((t1 / "evidence" / "token_audit.json").is_file())
        self.assertTrue((t1 / "evidence" / "script_audit.json").is_file())
        self.assertTrue((t1 / "evidence" / "memory_kb_audit.json").is_file())

        rep_r = self._run("report", str(run_dir), "--iter", "1")
        self.assertEqual(rep_r.returncode, 0, rep_r.stderr)
        report_html = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("Token Waste &amp; Context-Amplification Audit", report_html)
        self.assertIn("Script Coverage &amp; Ad-Hoc Bypass Audit", report_html)
        self.assertIn("Memory Databank &amp; Greenfield Schema Audit", report_html)

        # 2. Individual callable actions in run mode
        r_scr = self._run("audit-scripts", str(run_dir), "--iter", "1", "--trial", "1", "--json")
        self.assertEqual(r_scr.returncode, 0, r_scr.stderr)
        sa = json.loads(r_scr.stdout)
        self.assertEqual(sa["format"], "codex-exec")
        self.assertEqual(sa["adhoc_and_repetition"]["inline_python_c_count"], 1)

        r_kb = self._run("audit-kb", str(run_dir), "--iter", "1", "--trial", "1", "--json")
        self.assertEqual(r_kb.returncode, 0, r_kb.stderr)
        kb = json.loads(r_kb.stdout)
        self.assertEqual(kb["databank_mode"], "greenfield_evaluation")
        self.assertEqual(kb["greenfield_evaluation"]["worth_creating"], "high")
        self.assertIn("targets", [s["table"] for s in kb["greenfield_evaluation"]["schema_possibilities"]])

        # 3. validate-skill (both direct action & check-unit --validate-skill)
        r_val = self._run("validate-skill", str(run_dir), "--json")
        self.assertEqual(r_val.returncode, 0, r_val.stdout + r_val.stderr)
        self.assertTrue(json.loads(r_val.stdout)["ok"])

        r_cu = self._run("check-unit", str(run_dir), "--validate-skill")
        self.assertEqual(r_cu.returncode, 0, r_cu.stdout + r_cu.stderr)
        self.assertIn("[PASS] validate-skill", r_cu.stdout)

        # 4. audit-all in standalone pre-distill mode (no run directory!)
        r_all = self._run(
            "audit-all",
            "--repo",
            str(ws),
            "--session-log",
            str(trace_p),
            "--skill",
            str(run_dir / "skill"),
            "--for-agent",
            "--json",
        )
        self.assertEqual(r_all.returncode, 0, r_all.stderr)
        bundle = json.loads(r_all.stdout)
        self.assertEqual(bundle["token_audit"]["schema"], "token_audit_v2")
        self.assertEqual(bundle["script_audit"]["format"], "codex-exec")
        self.assertEqual(bundle["memory_kb_audit"]["databank_mode"], "greenfield_evaluation")

        # 5. Standalone audit-kb on an existing SQLite DB with fail-on-error
        db_ws = self.tmp / "existing_db_repo"
        (db_ws / "memory").mkdir(parents=True)
        conn = sqlite3.connect(str(db_ws / "memory" / "knowledge.db"))
        conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items VALUES ('a', 'alpha')")
        conn.commit()
        conn.close()
        r_kb_st = self._run("audit-kb", "--repo", str(db_ws), "--json", "--fail-on-error")
        self.assertEqual(r_kb_st.returncode, 0, r_kb_st.stdout + r_kb_st.stderr)
        self.assertEqual(json.loads(r_kb_st.stdout)["databank_mode"], "existing_db")

    def test_student_script_edits_detection_and_verdict_gate(self) -> None:
        # Create a small git repo as trial workspace
        repo = self.tmp / "repo_src"
        repo.mkdir()
        (repo / "scripts").mkdir()
        (repo / "scripts" / "bench.py").write_text("def run():\n    return 1\n", encoding="utf-8")
        (repo / "scratch").mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

        run_dir = self.tmp / "runs" / "script_edit_gate"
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
            "unit",
            "--seed-skill",
            str(self.seed_skill),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        (run_dir / "checks.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

        # Simulate iter 1 trial 1 workspace where student modified scripts/bench.py and added scratch/foo.py
        t1 = run_dir / "iters" / "01" / "t1"
        ws = t1 / "workspace"
        shutil.copytree(repo, ws)
        (ws / "scripts" / "bench.py").write_text("import math\ndef run():\n    return math.ceil(1.2)\n", encoding="utf-8")
        (ws / "scratch" / "probe.py").write_text("print('ignore scratch')\n", encoding="utf-8")
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace" / "session.jsonl").write_text("", encoding="utf-8")
        (t1 / "exit_code").write_text("0\n", encoding="utf-8")

        # Run evidence: should detect scripts/bench.py, ignore scratch/probe.py, write script_edits.json & patch
        ev_res = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev_res.returncode, 0, ev_res.stdout + ev_res.stderr)
        self.assertIn("SCRIPT_EDITS=1: scripts/bench.py", ev_res.stdout)
        se = json.loads((t1 / "evidence" / "script_edits.json").read_text(encoding="utf-8"))
        self.assertTrue(se["has_edits"])
        self.assertTrue(se["requires_teacher_review"])
        self.assertEqual([f["path"] for f in se["files"]], ["scripts/bench.py"])
        patch_txt = (t1 / "evidence" / "script_edits.patch").read_text(encoding="utf-8")
        self.assertIn("+import math", patch_txt)

        # audit-all should surface script_edits in both text and json
        aa_res = self._run("audit-all", str(run_dir), "--iter", "1", "--for-agent")
        self.assertEqual(aa_res.returncode, 0, aa_res.stdout + aa_res.stderr)
        self.assertIn("Student Script Edits", aa_res.stdout)
        self.assertIn("--script-fix-eval", aa_res.stdout)

        # verdict WITHOUT --script-fix-eval MUST fail closed!
        v_fail = self._run(
            "verdict", str(run_dir), "--iter", "1", "--trial", "1",
            "--verdict", "close", "--score", "7.5", "--note", "forgot to eval script edit",
        )
        self.assertNotEqual(v_fail.returncode, 0)
        self.assertIn("verdict blocked", v_fail.stderr + v_fail.stdout)
        self.assertIn("scripts/bench.py", v_fail.stderr + v_fail.stdout)

        # verdict WITH --script-fix-eval MUST succeed and persist evaluation metadata
        v_ok = self._run(
            "verdict", str(run_dir), "--iter", "1", "--trial", "1",
            "--verdict", "close", "--score", "7.5",
            "--note", "fixed missing import math",
            "--script-fix-eval", "upstream",
            "--script-fix-note", "Genuine missing import bug; upstreamed and tested.",
        )
        self.assertEqual(v_ok.returncode, 0, v_ok.stdout + v_ok.stderr)
        vdata = json.loads((t1 / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(vdata["script_fix_eval"], "upstream")
        self.assertEqual(vdata["script_edits_paths"], ["scripts/bench.py"])
        self.assertIn("upstreamed", vdata["script_fix_note"])

        # report should render the Student Script Edits table
        rep = self._run("report", str(run_dir), "--iter", "1")
        self.assertEqual(rep.returncode, 0, rep.stdout + rep.stderr)
        html = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("Student Script Edits", html)
        self.assertIn("scripts/bench.py", html)
        self.assertIn("upstream", html)

    def test_max_parallel_and_gpu_lock_wait_accounting(self) -> None:
        run_dir = self.tmp / "runs" / "par_wait_acct"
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
            "live",
            "--max-parallel",
            "2",
            "--seed-skill",
            str(self.seed_skill),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        cfg = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["max_parallel"], 2)

        (run_dir / "checks.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        t1 = run_dir / "iters" / "01" / "t1"
        (t1 / "workspace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace" / "session.jsonl").write_text("", encoding="utf-8")
        (t1 / "work").mkdir(parents=True, exist_ok=True)
        (t1 / "started_at").write_text("2026-12-22T01:00:00+00:00\n", encoding="utf-8")
        (t1 / "ended_at").write_text("2026-12-22T01:02:00+00:00\n", encoding="utf-8")
        (t1 / "exit_code").write_text("0\n", encoding="utf-8")
        (t1 / "work" / "gpu_lock_wait.jsonl").write_text(
            json.dumps({"total_overhead_s": 17.5}) + "\n" + json.dumps({"total_overhead_s": 12.5}) + "\n",
            encoding="utf-8",
        )
        ev = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev.returncode, 0, ev.stdout + ev.stderr)
        summ = json.loads((t1 / "evidence" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summ["wall_seconds"], 120.0)
        self.assertEqual(summ["gpu_lock_wait_seconds"], 30.0)
        self.assertEqual(summ["active_wall_seconds"], 90.0)

    def test_validate_skill_on_run_skill_dir_and_forbid_file(self) -> None:
        # Real skill name != "skill" inside <run>/skill/ must PASS validate-skill!
        named_skill = self.tmp / "my-real-skill"
        named_skill.mkdir()
        (named_skill / "SKILL.md").write_text(
            "---\nname: my-real-skill\ndescription: Generic workflow skill for validating run directories. Use when testing.\n---\n\n"
            "# my-real-skill\n\nFollow steps.\n",
            encoding="utf-8",
        )
        run_dir = self.tmp / "runs" / "named_run"
        r = self._run(
            "init", str(run_dir),
            "--prompt", str(self.prompt),
            "--student", "command-code:deepseek/deepseek-v4.1-flash",
            "--base", "empty",
            "--name", "my-real-skill",
            "--seed-skill", str(named_skill),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        v_ok = self._run("validate-skill", str(run_dir), "--max-lines", "220")
        self.assertEqual(v_ok.returncode, 0, v_ok.stdout + v_ok.stderr)

        # Standalone positional skill dir (without run.json) also works
        v_standalone = self._run("validate-skill", str(named_skill), "--max-lines", "220")
        self.assertEqual(v_standalone.returncode, 0, v_standalone.stdout + v_standalone.stderr)

        # --forbid-file catches domain-overfitting tokens
        forbid_f = self.tmp / "forbid.txt"
        forbid_f.write_text("# domain leak terms\nFollow steps.\n", encoding="utf-8")
        v_fail = self._run("validate-skill", str(run_dir), "--forbid-file", str(forbid_f))
        self.assertNotEqual(v_fail.returncode, 0)
        self.assertIn("forbidden_token", v_fail.stdout + v_fail.stderr)

    def test_evidence_inherits_run_env_and_checks_tmp_lint(self) -> None:
        run_dir = self.tmp / "runs" / "env_inherit"
        r = self._run(
            "init", str(run_dir),
            "--prompt", str(self.prompt),
            "--student", "codex:gpt-6.2-sol",
            "--base", "empty",
            "--env", "CUSTOM_VENV_FLAG=from_run_json",
            "--seed-skill", str(self.seed_skill),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        (run_dir / "checks.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "test \"${CUSTOM_VENV_FLAG:-}\" = \"from_run_json\"\n"
            "echo ok > \"$OUT/check.txt\"\n",
            encoding="utf-8",
        )
        t1 = run_dir / "iters" / "01" / "t1"
        (t1 / "workspace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace" / "session.jsonl").write_text("", encoding="utf-8")
        (t1 / "exit_code").write_text("0\n", encoding="utf-8")
        ev = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev.returncode, 0, ev.stdout + ev.stderr)
        summ = json.loads((t1 / "evidence" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summ["checks_exit"], 0)

        # Hardcoded /tmp/ write in checks.sh is flagged by --strict-checks-tmp
        (run_dir / "checks.sh").write_text("#!/usr/bin/env bash\necho bad > /tmp/leak_file.json\nexit 1\n", encoding="utf-8")
        cu_fail = self._run("check-unit", str(run_dir), "--strict-checks-tmp")
        self.assertNotEqual(cu_fail.returncode, 0)
        self.assertIn("hardcoded /tmp/", cu_fail.stdout + cu_fail.stderr)

    def test_script_edits_catches_committed_edits_and_ignores_app_files(self) -> None:
        repo = self.tmp / "commit_repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "src").mkdir(parents=True)
        (repo / "scripts" / "tool.py").write_text("print('v1')\n", encoding="utf-8")
        (repo / "src" / "app.py").write_text("print('app1')\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
        base_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

        run_dir = self.tmp / "runs" / "commit_gate"
        self.assertEqual(
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol",
                      "--base", "empty", "--seed-skill", str(self.seed_skill)).returncode,
            0,
        )
        (run_dir / "checks.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

        # Trial 1: only edits src/app.py (application deliverable) -> should NOT trigger SCRIPT_EDITS
        t1 = run_dir / "iters" / "01" / "t1"
        shutil.copytree(repo, t1 / "workspace")
        (t1 / "base_head").write_text(base_sha + "\n", encoding="utf-8")
        (t1 / "workspace" / "src" / "app.py").write_text("print('app2')\n", encoding="utf-8")
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        (t1 / "trace" / "session.jsonl").write_text("", encoding="utf-8")
        (t1 / "exit_code").write_text("0\n", encoding="utf-8")

        # Trial 2: modifies scripts/tool.py AND commits it -> MUST still trigger SCRIPT_EDITS via base_head!
        t2 = run_dir / "iters" / "01" / "t2"
        shutil.copytree(repo, t2 / "workspace")
        (t2 / "base_head").write_text(base_sha + "\n", encoding="utf-8")
        (t2 / "workspace" / "scripts" / "tool.py").write_text("print('v2')\n", encoding="utf-8")
        subprocess.run(["git", "add", "scripts/tool.py"], cwd=t2 / "workspace", check=True)
        subprocess.run(["git", "commit", "-q", "-m", "student sneak commit"], cwd=t2 / "workspace", check=True)
        (t2 / "trace").mkdir(parents=True, exist_ok=True)
        (t2 / "trace" / "session.jsonl").write_text("", encoding="utf-8")
        (t2 / "exit_code").write_text("0\n", encoding="utf-8")

        ev = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev.returncode, 0, ev.stdout + ev.stderr)
        se1 = json.loads((t1 / "evidence" / "script_edits.json").read_text(encoding="utf-8"))
        se2 = json.loads((t2 / "evidence" / "script_edits.json").read_text(encoding="utf-8"))
        self.assertFalse(se1["has_edits"])
        self.assertTrue(se2["has_edits"])
        self.assertEqual([f["path"] for f in se2["files"]], ["scripts/tool.py"])

    def test_isolation_audit_blocks_verdict_and_renders_report(self) -> None:
        run_dir = self.tmp / "runs" / "iso_gate"
        self.assertEqual(
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol",
                      "--base", "empty", "--seed-skill", str(self.seed_skill)).returncode,
            0,
        )
        (run_dir / "checks.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        t1 = run_dir / "iters" / "01" / "t1"
        (t1 / "workspace").mkdir(parents=True, exist_ok=True)
        (t1 / "work").mkdir(parents=True, exist_ok=True)
        (t1 / "work" / "isolation_mode").write_text("fallback\n", encoding="utf-8")
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        # Hide escape past 650 chars in raw command_execution so clipped trace.md alone wouldn't see it
        long_cmd = "echo " + ("a" * 650) + f" && cat {run_dir}/checks.sh"
        (t1 / "trace" / "session.jsonl").write_text(
            json.dumps({"type": "item.completed", "item": {"type": "command_execution", "status": "completed", "command": long_cmd, "aggregated_output": "ok", "exit_code": 0}}) + "\n",
            encoding="utf-8",
        )
        (t1 / "exit_code").write_text("0\n", encoding="utf-8")

        ev = self._run("evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev.returncode, 0, ev.stdout + ev.stderr)
        self.assertIn("ISOLATION_VIOLATION", ev.stdout)
        iso = json.loads((t1 / "evidence" / "isolation_audit.json").read_text(encoding="utf-8"))
        self.assertFalse(iso["ok"])
        self.assertEqual(iso["isolation_mode"], "fallback")

        # Verdict match must be blocked
        v_blk = self._run("verdict", str(run_dir), "--iter", "1", "--trial", "1", "--verdict", "match", "--score", "9.5")
        self.assertNotEqual(v_blk.returncode, 0)
        self.assertIn("workspace-isolation violation", v_blk.stderr + v_blk.stdout)

        # Verdict broken succeeds and report renders Workspace Isolation Audit table
        v_brk = self._run("verdict", str(run_dir), "--iter", "1", "--trial", "1", "--verdict", "broken", "--score", "0.0")
        self.assertEqual(v_brk.returncode, 0, v_brk.stderr)
        rep = self._run("report", str(run_dir), "--iter", "1")
        self.assertEqual(rep.returncode, 0, rep.stderr)
        html_txt = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("Workspace Isolation Audit", html_txt)
        self.assertIn("VIOLATION", html_txt)

    def test_sync_status_stop_diagnose_and_suite_compare(self) -> None:
        repo = self.tmp / "sync_repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        (repo / "README.md").write_text("v1\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=repo, check=True)
        sha1 = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        (repo / "README.md").write_text("v2\n", encoding="utf-8")
        subprocess.run(["git", "commit", "-q", "-am", "c2"], cwd=repo, check=True)
        sha2 = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

        run_dir = self.tmp / "runs" / "ds-s1-demo"
        self.assertEqual(
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "command-code:deepseek/deepseek-v4.1-flash",
                      "--base", f"{repo}@{sha1}", "--seed-skill", str(self.seed_skill)).returncode,
            0,
        )
        # Update seed skill and run distill.py sync
        (self.seed_skill / "SKILL.md").write_text((self.seed_skill / "SKILL.md").read_text(encoding="utf-8") + "\nUpdated line.\n", encoding="utf-8")
        sy = self._run("sync", str(run_dir), "--ref", "HEAD", "--sync-skill", "--timeout-min", "22", "--max-parallel", "2")
        self.assertEqual(sy.returncode, 0, sy.stdout + sy.stderr)
        cfg = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["base"]["ref"], sha2)
        self.assertEqual(cfg["timeout_min"], 22.0)
        self.assertEqual(cfg["max_parallel"], 2)
        self.assertIn("Updated line.", (run_dir / "skill" / "SKILL.md").read_text(encoding="utf-8"))

        # Status & diagnose on an exit-8 (TURN_CAP) trial
        t1 = run_dir / "iters" / "01" / "t1"
        (t1 / "workspace").mkdir(parents=True, exist_ok=True)
        (t1 / "evidence").mkdir(parents=True, exist_ok=True)
        (t1 / "trace").mkdir(parents=True, exist_ok=True)
        (t1 / "started_at").write_text("2026-12-22T01:00:00+00:00\n", encoding="utf-8")
        (t1 / "ended_at").write_text("2026-12-22T01:05:00+00:00\n", encoding="utf-8")
        (t1 / "exit_code").write_text("8\n", encoding="utf-8")
        (t1 / "stdout.log").write_text("agent: hit turn cap\n", encoding="utf-8")
        (t1 / "evidence" / "trace.md").write_text("**agent:** tried approach A\nERROR: failed check\n", encoding="utf-8")
        (t1 / "evidence" / "checks.log").write_text("FAIL: missing report.md\n", encoding="utf-8")
        (t1 / "evidence" / "summary.json").write_text(json.dumps({"checks_exit": 1, "usage": {"cost_usd": 0.42}, "token_audit": {"commands": 50, "errors": 2, "flags": []}}), encoding="utf-8")
        (t1 / "evidence" / "usage.json").write_text(json.dumps({"input_tokens": 100000, "output_tokens": 2000, "cost_usd": 0.42}), encoding="utf-8")

        st = self._run("status", str(run_dir), "--iter", "1", "--json")
        self.assertEqual(st.returncode, 0, st.stderr)
        st_data = json.loads(st.stdout)
        self.assertIn("TURN_CAP", st_data["trials"][0]["state"])

        dg = self._run("diagnose", str(run_dir), "--iter", "1")
        self.assertEqual(dg.returncode, 0, dg.stderr)
        self.assertIn("tried approach A", dg.stdout)
        self.assertIn("missing report.md", dg.stdout)

        # Record verdict + check suite status (PILOT vs PASS) and suite compare
        self.assertEqual(
            self._run("verdict", str(run_dir), "--iter", "1", "--trials", "1", "--verdict", "match", "--score", "9.5").returncode,
            0,
        )
        suite_p = self.tmp / "suite_cmp.json"
        suite_p.write_text(json.dumps({"runs_dir": "runs", "cases": [{"id": "ds-s1-demo", "mode": "live"}]}), encoding="utf-8")
        sst = self._run("suite", str(suite_p), "--action", "status")
        self.assertEqual(sst.returncode, 0, sst.stderr)
        self.assertIn("PILOT", sst.stdout)  # 1/1 match is PILOT, not k>=3 PASS!
        scmp = self._run("suite", str(suite_p), "--action", "compare")
        self.assertEqual(scmp.returncode, 0, scmp.stderr)
        self.assertIn("Cross-Model Suite Comparison", scmp.stdout)
        self.assertIn("$0.4200", scmp.stdout)

        # Stop marks an active trial cleanly
        t2 = run_dir / "iters" / "02" / "t1"
        t2.mkdir(parents=True, exist_ok=True)
        (t2 / "started_at").write_text("2026-12-22T02:00:00+00:00\n", encoding="utf-8")
        stp = self._run("stop", str(run_dir), "--iter", "2", "--trial", "1")
        self.assertEqual(stp.returncode, 0, stp.stderr)
        self.assertEqual((t2 / "exit_code").read_text().strip(), "143")

    def test_resource_lock_lease_and_verify_log(self) -> None:
        lock_script = DISTILL_PY.parent / "resource_lock.py"
        ldir = self.tmp / "locks"
        wlog = self.tmp / "wait.jsonl"
        env = {**os.environ, "SKILL_DISTILL_LOCK_DIR": str(ldir), "SKILL_DISTILL_WAIT_LOG": str(wlog), "WORKSPACE": str(self.tmp / "ws1")}
        r1 = subprocess.run([sys.executable, str(lock_script), "--resource", "gpu0", "--tool", "probe", "--", sys.executable, "-c", "print('locked-ok')"],
                            env=env, capture_output=True, text=True, check=False)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("locked-ok", r1.stdout)
        self.assertTrue(wlog.is_file())
        rv = subprocess.run([sys.executable, str(lock_script), "--verify-log", "--resource", "gpu0", "--json"],
                            env=env, capture_output=True, text=True, check=False)
        self.assertEqual(rv.returncode, 0, rv.stderr)
        rep = json.loads(rv.stdout)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["leases"], 1)
        self.assertEqual(len(rep["overlaps"]), 0)

    def test_session_costs_deepseek_pricing_and_tool_calls(self) -> None:
        sys.path.insert(0, str(DISTILL_PY.parent))
        import session_costs  # noqa: E402
        cc_log = self.tmp / "ds_cc.jsonl"
        rows = [
            {"type": "event", "event": {"type": "tool_queued", "toolCallId": "c1", "toolName": "shell_command"}},
            {"type": "event", "event": {"type": "model_request_end", "model": "deepseek/deepseek-v4.1-flash",
                                        "usage": {"inputTokens": 1000000, "cacheReadTokens": 900000, "outputTokens": 10000}}},
        ]
        cc_log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        u = session_costs.summarize_usage(cc_log, adapter="command-code")
        self.assertEqual(u["tool_calls"], 1)
        self.assertEqual(u["cost_basis"], "api_pricing(deepseek-v4)")
        self.assertIsNotNone(u.get("pricing"))
        self.assertAlmostEqual(u["pricing"]["cached_input_per_mtok"], 0.027, places=4)
        # 0.1M uncached * 0.27 + 0.9M cached * 0.027 + 0.01M out * 1.10 = 0.027 + 0.0243 + 0.011 = 0.0623
        self.assertAlmostEqual(u["cost_usd"], 0.0623, places=4)


if __name__ == "__main__":
    unittest.main()
