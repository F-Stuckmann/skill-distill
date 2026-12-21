"""Self-contained unit tests for the `memory-kb-audit` mini-skill and auditor script."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT = SKILL_DIR / "scripts" / "audit_memory_kb.py"
VALIDATE_SCRIPT = SKILL_DIR.parent / "session-skill-eval" / "scripts" / "validate_skill.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load_module("audit_memory_kb_self", AUDIT_SCRIPT)


class MemoryKbAuditSelfContainedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="mem_audit_self_"))
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)

    def test_memory_kb_audit_skill_contract_passes(self) -> None:
        if not VALIDATE_SCRIPT.is_file():
            self.skipTest("Sibling validate_skill.py not found")
        validate_mod = _load_module("validate_skill_for_mem_audit", VALIDATE_SCRIPT)
        res = validate_mod.validate_skill(
            SKILL_DIR,
            repo_root=SKILL_DIR,
            max_lines=220,
            python_exe=sys.executable,
        )
        self.assertTrue(res["ok"], f"Skill validation failed: {res['errors']}")

    def test_generic_existing_db_six_pillars_and_tiers(self) -> None:
        fake_root = self.tmp_dir / "web_agent_repo"
        (fake_root / "data" / "services").mkdir(parents=True)
        (fake_root / "kb").mkdir(parents=True)
        (fake_root / "scripts").mkdir(parents=True)
        (fake_root / "src").mkdir(parents=True)
        (fake_root / ".agents" / "skills" / "api-tuning").mkdir(parents=True)
        (fake_root / "memory").mkdir(parents=True)

        db_path = fake_root / "memory" / "memory.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE episodes (
                episode_id TEXT PRIMARY KEY,
                task_id TEXT,
                parent_id TEXT,
                outcome TEXT,
                score REAL,
                reason TEXT,
                created_at TEXT
            );
            CREATE VIRTUAL TABLE episodes_fts USING fts5(reason, content='episodes', content_rowid='rowid');
            """
        )
        conn.commit()
        conn.close()

        (fake_root / "data" / "services" / "checkout_api.json").write_text(
            json.dumps({"id": "checkout_api", "p99_ms": 42.0, "notes": ["verbose prose " * 80]}),
            encoding="utf-8",
        )
        (fake_root / "kb" / "tools.py").write_text(
            "def get_service(sid):\n    sql = 'SELECT json_blob FROM services WHERE id = ?'\n    return sql\n\n"
            "def query_docs(tag):\n    sql = 'SELECT json_blob FROM docs WHERE tags LIKE ?'\n    return sql\n\n"
            "def get_best_episodes(task_id):\n    sql = 'SELECT * FROM episodes WHERE task_id = ? ORDER BY score DESC'\n    return sql\n",
            encoding="utf-8",
        )
        (fake_root / "kb" / "cli.py").write_text("def main():\n    sub.add_parser('service')\n    get_service('x')\n", encoding="utf-8")
        (fake_root / "kb" / "db.py").write_text("def build_database():\n    export_json_schemas()\n", encoding="utf-8")
        (fake_root / "scripts" / "calibrate_env.py").write_text("parser.add_argument('--no-save', action='store_true')\nupsert_env_profile(x)\n", encoding="utf-8")
        (fake_root / "scripts" / "bench_api.py").write_text("parser.add_argument('--persist', action='store_true')\nparser.add_argument('--out')\nupsert_episode(x)\n", encoding="utf-8")
        (fake_root / "scripts" / "eval_prompts.py").write_text("parser.add_argument('--out-json')\nprint('done')\n", encoding="utf-8")
        (fake_root / "src" / "tracker.py").write_text(
            "import re\ndef persist_run(x):\n    build_database()\n"
            "def parse_why(reason):\n    return re.search(r'why=\"([^\"]+)\"', reason)\n",
            encoding="utf-8",
        )
        (fake_root / ".agents" / "skills" / "api-tuning" / "SKILL.md").write_text(
            "---\nname: api-tuning\ndescription: Tune checkout API latency and memory.\n---\n"
            "Read `env_state.yaml` first. Read `data/services/checkout_api.json`.\n"
            "Update `data/services/checkout_api.json` with measured p99 latency.\n",
            encoding="utf-8",
        )

        sess = self.tmp_dir / "generic_session.jsonl"
        lines = [json.dumps({"tool": "read_file", "path": "data/services/checkout_api.json"})] + [
            json.dumps({"step": i}) for i in range(25)
        ]
        sess.write_text("\n".join(lines) + "\n", encoding="utf-8")

        rep = audit_mod.run_audit(fake_root, session_log=sess)
        self.assertEqual(rep["databank_mode"], "existing_db")
        self.assertIsNone(rep["greenfield_evaluation"])
        codes = {f["code"] for f in rep["findings"]}
        self.assertFalse(rep["ok"])
        for expected in (
            "EMPTY_EPISODIC_TABLE",
            "TABLE_MISSING_INDEXES",
            "FTS_EXTERNAL_CONTENT_NO_SYNC_TRIGGERS",
            "DATA_RECORD_PROSE_BLOAT",
            "SCRIPT_OPT_IN_PERSISTENCE",
            "PRODUCER_SCRIPT_NO_AUTO_POPULATE",
            "SKILL_PHANTOM_CONTRACT_FILE",
            "SESSION_READ_RAW_DATA_NO_KB_CLI",
        ):
            self.assertIn(expected, codes)

    def test_greenfield_repo_high_opportunity_proposes_schemas_and_producers(self) -> None:
        gf_root = self.tmp_dir / "greenfield_eval_repo"
        (gf_root / "data" / "models").mkdir(parents=True)
        (gf_root / "scripts").mkdir(parents=True)

        (gf_root / "data" / "models" / "m1.json").write_text(
            json.dumps({"model_id": "m1", "latency_ms": 12.4, "notes": "fast quantized model"}),
            encoding="utf-8",
        )
        (gf_root / "data" / "models" / "m2.json").write_text(
            json.dumps({"model_id": "m2", "latency_ms": 28.1, "notes": "higher accuracy baseline"}),
            encoding="utf-8",
        )
        (gf_root / "scripts" / "bench_models.py").write_text(
            "import json\n# --out /tmp/bench.json\njson.dump({}, open('/tmp/x', 'w'))\n",
            encoding="utf-8",
        )
        sess = self.tmp_dir / "gf_sess.jsonl"
        sess.write_text(
            "\n".join([
                json.dumps({"cmd": "cat data/models/m1.json"}),
                json.dumps({"cmd": "cat data/models/m2.json"}),
                json.dumps({"cmd": "jq '.latency_ms' data/models/m1.json"}),
                json.dumps({"cmd": "python3 scripts/bench_models.py --out /tmp/a.json"}),
                json.dumps({"cmd": "python3 scripts/bench_models.py --out /tmp/b.json"}),
                json.dumps({"cmd": "python3 scripts/bench_models.py --out /tmp/c.json"}),
            ]) + "\n",
            encoding="utf-8",
        )

        rep = audit_mod.run_audit(gf_root, session_log=sess)
        self.assertEqual(rep["databank_mode"], "greenfield_evaluation")
        self.assertTrue(rep["ok"])  # No false DB_MISSING error on greenfield repos
        gf = rep["greenfield_evaluation"]
        self.assertIsNotNone(gf)
        self.assertEqual(gf["worth_creating"], "high")
        tables = {s["table"]: s for s in gf["schema_possibilities"]}
        self.assertIn("models", tables)
        self.assertIn("episodes", tables)
        self.assertIn("model_id", tables["models"]["candidate_pk"])
        self.assertIn("notes", tables["models"]["fts_columns"])
        self.assertIn("CREATE TABLE IF NOT EXISTS models", tables["models"]["ddl_sketch"])
        self.assertEqual(len(gf["producer_candidates"]), 1)
        self.assertIn("kb=greenfield(worth=high", audit_mod.format_audit_one_liner(rep))

        md = audit_mod.render_markdown(rep, for_agent=True)
        self.assertIn("Greenfield Databank Opportunity Evaluation", md)
        self.assertIn("Candidate Schema Possibilities", md)
        self.assertIn("Teacher Agent Next Action", md)

    def test_greenfield_minimal_stateless_repo_returns_low_and_expected_missing_db_fails(self) -> None:
        tiny = self.tmp_dir / "tiny_app"
        tiny.mkdir()
        (tiny / "app.py").write_text("print('hello')\n", encoding="utf-8")
        rep = audit_mod.run_audit(tiny)
        self.assertEqual(rep["databank_mode"], "greenfield_evaluation")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["greenfield_evaluation"]["worth_creating"], "low")
        self.assertIn("GREENFIELD_DATABANK_NOT_NEEDED", {f["code"] for f in rep["findings"]})

        # Configured repo with kb/ package but missing DB MUST fail closed with DB_MISSING ERROR
        broken = self.tmp_dir / "configured_missing_db"
        (broken / "kb").mkdir(parents=True)
        (broken / "kb" / "db.py").write_text("def init(): pass\n", encoding="utf-8")
        rep_broken = audit_mod.run_audit(broken)
        self.assertEqual(rep_broken["databank_mode"], "missing_expected_db")
        self.assertFalse(rep_broken["ok"])
        self.assertIn("DB_MISSING", {f["code"] for f in rep_broken["findings"]})

    def test_checkpoint_record_and_show(self) -> None:
        tiny = self.tmp_dir / "ckpt_repo"
        tiny.mkdir()
        ckpt = self.tmp_dir / "checkpoints.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = audit_mod.main([
                "--repo-root", str(tiny),
                "--checkpoint-file", str(ckpt),
                "--record-checkpoint",
                "--note", "self-contained unit test",
                "--json",
            ])
        self.assertEqual(rc, 0)
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema"], "memory_audit_checkpoints_v1")
        self.assertEqual(len(saved["audits"]), 1)
        self.assertEqual(saved["audits"][0]["note"], "self-contained unit test")


if __name__ == "__main__":
    unittest.main()
