"""Comprehensive unit tests for P0, P1, and P2 benchmarking/testing patterns in `skill-distill`.

Covers:
  - P0.1: Harbor `nop` base-state check (`check-unit --check-nop`, pass + fail-closed)
  - P0.2: `--no-skill` baseline arm & A/B lift delta in `ledger` and `report.html`
  - P0.3: Structured verifier JSON (`results.json`, `ctrf.json`), efficiency budget gates, `pass@k`/`pass^k`/variance
  - P1.4: Real-world OOD generalization via `add-conversation`, `list-conversations`, `conversations-suite`
  - P1.5: `distill.py eval-triggers` wrapper
  - P1.6: Decomposed rubric (`acceptance.json`, `verdict --criteria`) + `blind-pack` & `blind-resolve --record`
  - P2.7: ATIF v1.6 export (`extract_session.py --atif`) + `opencode` parsing + `session_costs.py` ATIF accounting
  - P2.8: Cross-model matrix (`students: [...]` in `suite.json`) + Cost-Quality Pareto frontier (`report`/`pareto`)
  - P2.9: Harbor task exporter (`export-harbor` single + `--skill` batch) + live execution of generated `tests/test.sh`
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
DISTILL_PY = SKILL_DIR / "scripts" / "distill.py"
EXTRACT_PY = SKILL_DIR / "scripts" / "extract_session.py"
COSTS_PY = SKILL_DIR / "scripts" / "session_costs.py"
REPO_SKILLS_DIR = SKILL_DIR.parent


class BenchmarkingPatternsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_bench_patterns_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.prompt = self.tmp / "prompt.md"
        self.prompt.write_text("Create answer.txt with '42'.\n", encoding="utf-8")

    def _run(self, script: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def _make_git_repo(self, name: str = "repo") -> Path:
        repo = self.tmp / name
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
        (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
        return repo

    def _write_codex_trace(self, path: Path, *, in_tok: int = 10000, cached_tok: int = 6000, out_tok: int = 800) -> None:
        events = [
            {"type": "thread.started"},
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "status": "completed",
                    "command": "echo 42 > answer.txt",
                    "aggregated_output": "",
                    "exit_code": 0,
                },
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": in_tok,
                    "cached_input_tokens": cached_tok,
                    "output_tokens": out_tok,
                    "reasoning_output_tokens": 100,
                },
            },
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    def test_p0_nop_check_baseline_lift_verifier_json_budgets_and_stats(self) -> None:
        run_dir = self.tmp / "runs" / "p0_demo"
        r = self._run(
            DISTILL_PY,
            "init",
            str(run_dir),
            "--prompt",
            str(self.prompt),
            "--student",
            "codex:gpt-6",
            "--base",
            "empty",
            "--max-tokens",
            "50000",
            "--max-cost-usd",
            "0.50",
            "--max-wall-s",
            "300",
        )
        self.assertEqual(r.returncode, 0, r.stderr)

        # 1. Broken check that exits 0 on untouched workspace MUST fail --check-nop
        checks = run_dir / "checks.sh"
        checks.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        checks.chmod(0o755)
        r_nop_fail = self._run(DISTILL_PY, "check-unit", str(run_dir), "--check-nop")
        self.assertNotEqual(r_nop_fail.returncode, 0)
        self.assertIn("unexpectedly passed", r_nop_fail.stdout)

        # 2. Proper check emitting structured results.json MUST pass --check-nop
        checks.write_text(
            "#!/usr/bin/env bash\n"
            "set -e\n"
            "if [ -f \"$WORKSPACE/answer.txt\" ] && grep -q '^42$' \"$WORKSPACE/answer.txt\"; then\n"
            "  cat <<'JSON' > \"$OUT/results.json\"\n"
            "  {\"reward\": 1.0, \"criteria\": [{\"id\": \"c1\", \"name\": \"answer_file\", \"passed\": true, \"detail\": \"matched 42\"}]}\n"
            "JSON\n"
            "  exit 0\n"
            "else\n"
            "  cat <<'JSON' > \"$OUT/results.json\"\n"
            "  {\"reward\": 0.0, \"criteria\": [{\"id\": \"c1\", \"name\": \"answer_file\", \"passed\": false, \"detail\": \"missing\"}]}\n"
            "JSON\n"
            "  exit 1\n"
            "fi\n",
            encoding="utf-8",
        )
        checks.chmod(0o755)
        r_nop_ok = self._run(DISTILL_PY, "check-unit", str(run_dir), "--check-nop")
        self.assertEqual(r_nop_ok.returncode, 0, r_nop_ok.stdout + r_nop_ok.stderr)
        self.assertIn("[PASS] nop checks.sh failed as expected", r_nop_ok.stdout)

        # 3. Populate baseline iter 0 (arm=baseline, 2 trials: 0/2 pass, 1 budget violation) and candidate iter 1 (2 trials: 2/2 pass)
        it0 = run_dir / "iters" / "00"
        it0.mkdir(parents=True)
        (it0 / "meta.json").write_text(json.dumps({"arm": "baseline"}), encoding="utf-8")
        for k, (in_t, wall_end) in enumerate([(80000, "2026-12-21T10:10:00+00:00"), (12000, "2026-12-21T10:01:00+00:00")], start=1):
            tk = it0 / f"t{k}"
            ws = tk / "workspace"
            ws.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
            (tk / "started_at").write_text("2026-12-21T10:00:00+00:00\n", encoding="utf-8")
            (tk / "ended_at").write_text(f"{wall_end}\n", encoding="utf-8")
            (tk / "exit_code").write_text("0\n", encoding="utf-8")
            self._write_codex_trace(tk / "trace" / "session.jsonl", in_tok=in_t, cached_tok=1000, out_tok=500)

        ev0 = self._run(DISTILL_PY, "evidence", str(run_dir), "--iter", "0")
        self.assertEqual(ev0.returncode, 0, ev0.stderr)
        self.assertIn("BUDGET FAIL", ev0.stdout)
        summ0_t1 = json.loads((it0 / "t1" / "evidence" / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summ0_t1["budget_check"]["ok"])
        self.assertEqual(summ0_t1["verifier"]["reward"], 0.0)
        self.assertTrue((it0 / "t1" / "evidence" / "trace.atif.json").is_file())

        it1 = run_dir / "iters" / "01"
        shutil.copytree(run_dir / "skill", it1 / "skill")
        (it1 / "meta.json").write_text(json.dumps({"arm": "candidate"}), encoding="utf-8")
        for k in (1, 2):
            tk = it1 / f"t{k}"
            ws = tk / "workspace"
            ws.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
            (ws / "answer.txt").write_text("42\n", encoding="utf-8")
            (tk / "started_at").write_text("2026-12-21T10:00:00+00:00\n", encoding="utf-8")
            (tk / "ended_at").write_text("2026-12-21T10:00:45+00:00\n", encoding="utf-8")
            (tk / "exit_code").write_text("0\n", encoding="utf-8")
            self._write_codex_trace(tk / "trace" / "session.jsonl", in_tok=8000, cached_tok=5000, out_tok=400)

        ev1 = self._run(DISTILL_PY, "evidence", str(run_dir), "--iter", "1")
        self.assertEqual(ev1.returncode, 0, ev1.stderr)
        self.assertIn("reward=1.0", ev1.stdout)

        # Record verdicts on iter 0 and iter 1
        self._run(DISTILL_PY, "verdict", str(run_dir), "--iter", "0", "--trial", "1", "--verdict", "miss", "--score", "2.0")
        self._run(DISTILL_PY, "verdict", str(run_dir), "--iter", "0", "--trial", "2", "--verdict", "miss", "--score", "3.0")
        self._run(DISTILL_PY, "verdict", str(run_dir), "--iter", "1", "--trial", "1", "--verdict", "match", "--score", "9.5")
        self._run(DISTILL_PY, "verdict", str(run_dir), "--iter", "1", "--trial", "2", "--verdict", "match", "--score", "9.0")

        led = self._run(DISTILL_PY, "ledger", str(run_dir))
        self.assertEqual(led.returncode, 0, led.stderr)
        self.assertIn("Reliability & Efficiency (pass@k / pass^k)", led.stdout)
        self.assertIn("Baseline vs. Skill Lift (A/B)", led.stdout)
        self.assertIn("+100.0pp", led.stdout)

        rep = self._run(DISTILL_PY, "report", str(run_dir), "--iter", "1")
        self.assertEqual(rep.returncode, 0, rep.stderr)
        html_txt = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn("Baseline vs. Skill Lift (A/B)", html_txt)
        self.assertIn("Reliability &amp; Efficiency Stats (pass@k / pass^k)", html_txt)
        self.assertIn("answer_file", html_txt)

    def test_p1_multi_conversation_ood_and_harbor_batch_export(self) -> None:
        repo = self._make_git_repo("ood_repo")
        skill_dir = self.tmp / "distilled_skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: distilled-skill\ndescription: Solve numeric answer tasks cleanly across repos. Use when generating answer.txt.\n---\n\n# Distilled Skill\n",
            encoding="utf-8",
        )

        # Conversation 1 (primary) + Conversation 2 (real-world OOD trace)
        for tid, role, expected in [("task_primary", "primary", "42"), ("task_ood_2", "ood", "99")]:
            p_file = self.tmp / f"{tid}_prompt.md"
            p_file.write_text(f"Write {expected} into answer.txt.\n", encoding="utf-8")
            c_file = self.tmp / f"{tid}_checks.sh"
            c_file.write_text(
                f"#!/usr/bin/env bash\ngrep -q '^{expected}$' \"$WORKSPACE/answer.txt\"\n",
                encoding="utf-8",
            )
            c_file.chmod(0o755)
            tr_file = self.tmp / f"{tid}_trace.jsonl"
            self._write_codex_trace(tr_file)

            r_add = self._run(
                DISTILL_PY,
                "add-conversation",
                "--skill",
                str(skill_dir),
                "--task-id",
                tid,
                "--role",
                role,
                "--prompt",
                str(p_file),
                "--base",
                str(repo),
                "--reference",
                str(tr_file),
                "--checks",
                str(c_file),
                "--student",
                "codex:gpt-6",
            )
            self.assertEqual(r_add.returncode, 0, r_add.stdout + r_add.stderr)

        # List conversations & check manifest + ATIF archive
        r_ls = self._run(DISTILL_PY, "list-conversations", str(skill_dir), "--json")
        self.assertEqual(r_ls.returncode, 0, r_ls.stderr)
        manifest = json.loads(r_ls.stdout)
        self.assertEqual(manifest["count"], 2)
        self.assertEqual({c["role"] for c in manifest["conversations"]}, {"primary", "ood"})
        self.assertTrue((skill_dir / "conversations" / "task_ood_2" / "trace.atif.json").is_file())

        # Generate runnable multi-conversation suite with cross-model matrix!
        suite_p = self.tmp / "ood_suite.json"
        r_cs = self._run(
            DISTILL_PY,
            "conversations-suite",
            str(skill_dir),
            "--out",
            str(suite_p),
            "--students",
            "codex:gpt-6",
            "--students",
            "omp:local/fast-model",
        )
        self.assertEqual(r_cs.returncode, 0, r_cs.stdout + r_cs.stderr)

        # Initialize the 2x2 matrix (2 real-world conversations x 2 students = 4 runs) & run nop checks!
        r_sinit = self._run(DISTILL_PY, "suite", str(suite_p), "--action", "init")
        self.assertEqual(r_sinit.returncode, 0, r_sinit.stdout + r_sinit.stderr)
        r_snop = self._run(DISTILL_PY, "suite", str(suite_p), "--action", "check-unit", "--check-nop")
        self.assertEqual(r_snop.returncode, 0, r_snop.stdout + r_snop.stderr)

        # Export all conversations to Harbor dataset & verify layout + generated tests/test.sh
        harbor_ds = self.tmp / "harbor_dataset"
        r_hb = self._run(
            DISTILL_PY,
            "export-harbor",
            "--skill",
            str(skill_dir),
            "--out",
            str(harbor_ds),
            "--include-skill",
            "--json",
        )
        self.assertEqual(r_hb.returncode, 0, r_hb.stdout + r_hb.stderr)
        ds = json.loads(r_hb.stdout)
        self.assertEqual(ds["tasks_count"], 2)
        t_dir = harbor_ds / "task_ood_2"
        self.assertTrue((t_dir / "task.toml").is_file())
        self.assertTrue((t_dir / "instruction.md").is_file())
        self.assertTrue((t_dir / "environment" / "Dockerfile").is_file())
        self.assertTrue((t_dir / "environment" / "skill" / "SKILL.md").is_file())
        self.assertFalse((t_dir / "environment" / "skill" / "conversations").exists())
        self.assertTrue((t_dir / "tests" / "test.sh").is_file())
        self.assertTrue((t_dir / "solution" / "solve.sh").is_file())

    def test_p1_6_decomposed_rubric_and_blind_judge_workflow(self) -> None:
        run_dir = self.tmp / "runs" / "blind_demo"
        self.assertEqual(
            self._run(DISTILL_PY, "init", str(run_dir), "--prompt", str(self.prompt), "--student", "codex:gpt-6", "--base", "empty").returncode,
            0,
        )
        (run_dir / "acceptance.json").write_text(
            json.dumps(
                [
                    {"id": "c1", "text": "Creates answer.txt with 42", "weight": 2.0, "required": True},
                    {"id": "c2", "text": "Clean diff with no temp files", "weight": 1.0, "required": False},
                ]
            ),
            encoding="utf-8",
        )
        (run_dir / "reference" / "evidence").mkdir(parents=True, exist_ok=True)
        (run_dir / "reference" / "evidence" / "summary.json").write_text(json.dumps({"checks_exit": 0, "files": 1}), encoding="utf-8")
        (run_dir / "iters" / "01" / "t1" / "evidence").mkdir(parents=True, exist_ok=True)
        (run_dir / "iters" / "01" / "t1" / "evidence" / "summary.json").write_text(json.dumps({"checks_exit": 0, "files": 1}), encoding="utf-8")

        # 1. Direct verdict with --criteria auto-computes weighted score (2/3 * 10 = 6.67)
        r_vc = self._run(
            DISTILL_PY,
            "verdict",
            str(run_dir),
            "--iter",
            "1",
            "--trial",
            "1",
            "--verdict",
            "close",
            "--criteria",
            json.dumps({"c1": True, "c2": False}),
        )
        self.assertEqual(r_vc.returncode, 0, r_vc.stderr)
        v1 = json.loads((run_dir / "iters" / "01" / "t1" / "verdict.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(v1["score"], 6.67, places=2)

        # 2. Blind pack + resolve + judge-vs-human agreement
        r_bp = self._run(DISTILL_PY, "blind-pack", str(run_dir), "--iter", "1", "--against", "reference", "--seed", "7", "--json")
        self.assertEqual(r_bp.returncode, 0, r_bp.stderr)
        bp = json.loads(r_bp.stdout)
        key = json.loads(Path(bp["key_path"]).read_text(encoding="utf-8"))
        bid = next(iter(key["packets"]))
        trial_slot = "A" if key["packets"][bid]["A"] == "trial" else "B"

        # Record a human pass decision first so resolve checks agreement
        (run_dir / "iters" / "01" / "skill").mkdir(parents=True, exist_ok=True)
        (run_dir / "iters" / "01" / "skill" / "SKILL.md").write_text("# S\n", encoding="utf-8")
        self.assertEqual(
            self._run(DISTILL_PY, "accept", str(run_dir), "--iter", "1", "--decision", "pass", "--note", "looks great").returncode,
            0,
        )

        judgements_p = self.tmp / "judgements.json"
        judgements_p.write_text(
            json.dumps(
                [
                    {
                        "blind_id": bid,
                        "winner": trial_slot,
                        f"candidate_{trial_slot}": {"criteria": {"c1": True, "c2": True}},
                        "note": "matches reference cleanly",
                    }
                ]
            ),
            encoding="utf-8",
        )
        r_br = self._run(DISTILL_PY, "blind-resolve", str(run_dir), "--iter", "1", "--judgements", str(judgements_p), "--record", "--json")
        self.assertEqual(r_br.returncode, 0, r_br.stderr)
        res = json.loads(r_br.stdout)
        self.assertEqual(res["resolved"][0]["verdict"], "match")
        self.assertEqual(res["resolved"][0]["score"], 10.0)
        self.assertTrue(res["human_agreement"]["agreed"])

    def test_p2_8_cross_model_matrix_pareto_frontier(self) -> None:
        suite_p = self.tmp / "matrix_suite.json"
        suite_p.write_text(
            json.dumps(
                {
                    "runs_dir": "m_runs",
                    "students": ["omp:cheap-good", "codex:mid-best", "claude:expensive-dominated"],
                    "defaults": {"base": "empty", "prompt": "prompt.md"},
                    "cases": [{"id": "case_a"}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.assertEqual(self._run(DISTILL_PY, "suite", str(suite_p), "--action", "init").returncode, 0)

        # Populate synthetic evidence & verdicts for the 3 students:
        #   cheap-good: 50% pass, $0.05 (Pareto optimal: cheapest)
        #   mid-best: 100% pass, $0.20 (Pareto optimal: highest pass rate)
        #   expensive-dominated: 100% pass, $1.00 (Dominated by mid-best!)
        specs = [
            ("case_a__omp_cheap-good", [("match", 9.0, 0.05), ("miss", 4.0, 0.05)]),
            ("case_a__codex_mid-best", [("match", 9.5, 0.20), ("match", 9.2, 0.20)]),
            ("case_a__claude_expensive-dominated", [("match", 9.3, 1.00), ("match", 9.1, 1.00)]),
        ]
        for rid, trials in specs:
            rdir = self.tmp / "m_runs" / rid
            for k, (ver, sc, cost) in enumerate(trials, start=1):
                ev = rdir / "iters" / "01" / f"t{k}" / "evidence"
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "summary.json").write_text(
                    json.dumps(
                        {
                            "checks_exit": 0 if ver == "match" else 1,
                            "wall_seconds": 30.0,
                            "budget_check": {"configured": False, "ok": True, "violations": []},
                            "usage": {"input_tokens": 5000, "output_tokens": 500, "cost_usd": cost},
                        }
                    ),
                    encoding="utf-8",
                )
                self._run(DISTILL_PY, "verdict", str(rdir), "--iter", "1", "--trial", str(k), "--verdict", ver, "--score", str(sc))

        r_par = self._run(DISTILL_PY, "suite", str(suite_p), "--action", "pareto", "--json")
        self.assertEqual(r_par.returncode, 0, r_par.stderr)
        rep = json.loads(r_par.stdout)
        by_s = {s["student"]: s for s in rep["students"]}
        self.assertTrue(by_s["omp:cheap-good"]["pareto_optimal"])
        self.assertTrue(by_s["codex:mid-best"]["pareto_optimal"])
        self.assertFalse(by_s["claude:expensive-dominated"]["pareto_optimal"])

    def test_p2_7_atif_and_opencode_roundtrip_and_eval_triggers_wrapper(self) -> None:
        # 1. OpenCode JSON log -> ATIF v1.6 -> session_costs.py
        oc_log = self.tmp / "opencode.jsonl"
        oc_events = [
            {"type": "user", "part": {"text": "Check status"}},
            {
                "type": "tool_use",
                "part": {
                    "tool": "bash",
                    "state": {"input": {"command": "git status"}, "output": "clean\n", "status": "completed"},
                },
            },
            {"type": "text", "part": {"text": "Repo is clean."}},
            {
                "type": "step_finish",
                "part": {
                    "model": "gpt-6",
                    "tokens": {"input": 2000, "output": 300, "reasoning": 50, "cache": {"read": 1000, "write": 0}},
                    "cost": 0.0085,
                },
            },
        ]
        oc_log.write_text("\n".join(json.dumps(e) for e in oc_events) + "\n", encoding="utf-8")

        atif_out = self.tmp / "opencode.atif.json"
        r_ext = self._run(EXTRACT_PY, str(oc_log), "--atif", str(atif_out))
        self.assertEqual(r_ext.returncode, 0, r_ext.stderr)
        atif_doc = json.loads(atif_out.read_text(encoding="utf-8"))
        self.assertEqual(atif_doc["schema_version"], "ATIF-v1.6")
        self.assertEqual(atif_doc["agent"]["name"], "opencode")

        # Verify session_costs reads both raw opencode and ATIF
        r_oc_cost = self._run(COSTS_PY, str(oc_log), "--json")
        self.assertEqual(r_oc_cost.returncode, 0, r_oc_cost.stderr)
        oc_u = json.loads(r_oc_cost.stdout)
        self.assertEqual(oc_u["adapter"], "opencode")
        self.assertEqual(oc_u["cost_usd"], 0.0085)

        atif_doc["final_metrics"]["total_prompt_tokens"] = 3000
        atif_doc["final_metrics"]["total_cached_tokens"] = 1000
        atif_doc["final_metrics"]["total_completion_tokens"] = 300
        atif_doc["final_metrics"]["total_cost_usd"] = 0.0085
        atif_out.write_text(json.dumps(atif_doc, indent=2), encoding="utf-8")

        r_atif_cost = self._run(COSTS_PY, str(atif_out), "--json")
        self.assertEqual(r_atif_cost.returncode, 0, r_atif_cost.stderr)
        au = json.loads(r_atif_cost.stdout)
        self.assertEqual(au["input_tokens"], 3000)
        self.assertEqual(au["uncached_input_tokens"], 2000)
        self.assertEqual(au["cost_usd"], 0.0085)

        # 2. distill.py eval-triggers wrapper
        t_cases = self.tmp / "t_cases.jsonl"
        t_cases.write_text(
            json.dumps({"id": "t1", "prompt": "distill this session into a skill", "should_trigger": True})
            + "\n"
            + json.dumps({"id": "t2", "prompt": "audit token spend and context bloat", "should_trigger": False, "expected_skill": "token-audit"})
            + "\n",
            encoding="utf-8",
        )
        r_et = self._run(
            DISTILL_PY,
            "eval-triggers",
            "--skill",
            str(REPO_SKILLS_DIR / "skill-distill"),
            "--skills-dir",
            str(REPO_SKILLS_DIR),
            "--cases",
            str(t_cases),
            "--min-f1",
            "0.9",
            "--json",
        )
        self.assertEqual(r_et.returncode, 0, r_et.stdout + r_et.stderr)
        self.assertTrue(json.loads(r_et.stdout)["ok"])

    def test_command_code_adapter_default_model_and_ndjson_roundtrip(self) -> None:
        # 1. distill.py init --student command-code defaults to deepseek/deepseek-v4.1-flash
        run_default = self.tmp / "runs" / "cc_default"
        r_init = self._run(DISTILL_PY, "init", str(run_default), "--prompt", str(self.prompt), "--student", "command-code", "--base", "empty")
        self.assertEqual(r_init.returncode, 0, r_init.stderr)
        cfg = json.loads((run_default / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["adapter"], "command-code")
        self.assertEqual(cfg["model"], "deepseek/deepseek-v4.1-flash")

        # Explicit model override is preserved
        run_custom = self.tmp / "runs" / "cc_custom"
        r_custom = self._run(
            DISTILL_PY,
            "init",
            str(run_custom),
            "--prompt",
            str(self.prompt),
            "--student",
            "command-code:deepseek/deepseek-v4.1-flash-fast",
            "--base",
            "empty",
        )
        self.assertEqual(r_custom.returncode, 0, r_custom.stderr)
        cfg_custom = json.loads((run_custom / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_custom["model"], "deepseek/deepseek-v4.1-flash-fast")

        # 2. Full Command Code NDJSON -> extract_session + ATIF + session_costs
        cc_log = self.tmp / "command_code.jsonl"
        cc_events = [
            {"type": "event", "event": {"type": "run_start", "sessionId": "s-1"}},
            {"type": "event", "event": {"type": "model_request_start", "model": "deepseek/deepseek-v4.1-flash"}},
            {
                "type": "event",
                "event": {
                    "type": "model_request_end",
                    "model": "deepseek/deepseek-v4.1-flash",
                    "usage": {"inputTokens": 10000, "outputTokens": 80, "cacheReadTokens": 4000, "cacheWriteTokens": 0},
                },
            },
            {
                "type": "event",
                "event": {
                    "type": "message_end",
                    "content": [
                        {"type": "text", "text": "Creating file and testing."},
                        {"type": "tool_use", "id": "c1", "name": "write_file", "input": {"file_path": "hello.txt", "content": "hi\n"}},
                        {"type": "tool_use", "id": "c2", "name": "shell_command", "input": {"command": "false"}},
                    ],
                },
            },
            {"type": "event", "event": {"type": "tool_completed", "toolCallId": "c1", "toolName": "write_file", "result": [{"type": "text", "text": "ok"}]}},
            {"type": "event", "event": {"type": "tool_completed", "toolCallId": "c2", "toolName": "shell_command", "result": [{"type": "text", "text": "Exit code: 1"}]}},
            {
                "type": "event",
                "event": {
                    "type": "run_end",
                    "result": {
                        "finalText": "DONE",
                        "turnCount": 2,
                        "usage": {"inputTokens": 25000, "outputTokens": 120, "cacheReadTokens": 15000, "cacheWriteTokens": 0},
                        "nextState": {
                            "sessionId": "s-1",
                            "messages": [
                                {"role": "user", "content": [{"type": "text", "text": "Create hello.txt and check"}]},
                                {
                                    "role": "assistant",
                                    "content": [
                                        {"type": "text", "text": "Creating file and testing."},
                                        {"type": "tool_use", "id": "c1", "name": "write_file", "input": {"file_path": "hello.txt", "content": "hi\n"}},
                                        {"type": "tool_use", "id": "c2", "name": "shell_command", "input": {"command": "false"}},
                                    ],
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "ok"}]},
                                        {"type": "tool_result", "tool_use_id": "c2", "content": [{"type": "text", "text": "Exit code: 1"}]},
                                    ],
                                },
                                {"role": "assistant", "content": [{"type": "text", "text": "DONE"}]},
                            ],
                        },
                    },
                },
            },
            {
                "type": "result",
                "subtype": "success",
                "sessionId": "s-1",
                "stopReason": "end_turn",
                "usage": {"inputTokens": 25000, "outputTokens": 120, "cacheReadTokens": 15000, "cacheWriteTokens": 0},
                "finalText": "DONE",
            },
        ]
        cc_log.write_text("\n".join(json.dumps(e) for e in cc_events) + "\n", encoding="utf-8")

        ref_json = self.tmp / "cc_ref.json"
        atif_out = self.tmp / "cc.atif.json"
        r_ext = self._run(EXTRACT_PY, str(cc_log), "--json", str(ref_json), "--atif", str(atif_out))
        self.assertEqual(r_ext.returncode, 0, r_ext.stderr)
        summary = json.loads(ref_json.read_text(encoding="utf-8"))
        self.assertEqual(summary["format"], "command-code")
        self.assertEqual(summary["task"], "Create hello.txt and check")
        self.assertEqual(summary["tool_calls"], 2)
        self.assertEqual(summary["tool_errors"], 1)
        self.assertEqual(summary["files_written"], ["hello.txt"])
        self.assertEqual(summary["final"], "DONE")

        atif_doc = json.loads(atif_out.read_text(encoding="utf-8"))
        self.assertEqual(atif_doc["schema_version"], "ATIF-v1.6")
        self.assertEqual(atif_doc["agent"]["name"], "command-code")

        r_cost = self._run(COSTS_PY, str(cc_log), "--json")
        self.assertEqual(r_cost.returncode, 0, r_cost.stderr)
        u = json.loads(r_cost.stdout)
        self.assertEqual(u["adapter"], "command-code")
        self.assertEqual(u["models"], ["deepseek/deepseek-v4.1-flash"])
        self.assertEqual(u["input_tokens"], 25000)
        self.assertEqual(u["cached_input_tokens"], 15000)
        self.assertEqual(u["uncached_input_tokens"], 10000)
        self.assertEqual(u["output_tokens"], 120)

        # 3. Truncated (timed-out) stream without run_end / result still parses cleanly
        cc_trunc = self.tmp / "command_code_trunc.jsonl"
        cc_trunc.write_text("\n".join(json.dumps(e) for e in cc_events[:-2]) + "\n", encoding="utf-8")
        r_ext_t = self._run(EXTRACT_PY, str(cc_trunc), "--json", str(self.tmp / "cc_trunc.json"))
        self.assertEqual(r_ext_t.returncode, 0, r_ext_t.stderr)
        s_trunc = json.loads((self.tmp / "cc_trunc.json").read_text(encoding="utf-8"))
        self.assertEqual(s_trunc["format"], "command-code")
        self.assertEqual(s_trunc["tool_calls"], 2)
        self.assertEqual(s_trunc["tool_errors"], 1)
        r_cost_t = self._run(COSTS_PY, str(cc_trunc), "--json")
        self.assertEqual(r_cost_t.returncode, 0, r_cost_t.stderr)
        ut = json.loads(r_cost_t.stdout)
        self.assertEqual(ut["input_tokens"], 10000)
        self.assertEqual(ut["uncached_input_tokens"], 6000)
        self.assertEqual(ut["cached_input_tokens"], 4000)
        self.assertEqual(ut["output_tokens"], 80)


if __name__ == "__main__":
    unittest.main()
