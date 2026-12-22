"""Self-contained unit tests for `skill-distill` (modular subskills, mockers, suite gates, and integrated mini-skill actions)."""

from __future__ import annotations

import json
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
            self._run("init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6.2-sol", "--base", "empty", "--mode", "mock").returncode,
            0,
        )
        # Write a valid contract-compliant skill into run/skill and iters/01/skill
        valid_skill_md = (
            "---\n"
            "name: skill\n"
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


if __name__ == "__main__":
    unittest.main()
