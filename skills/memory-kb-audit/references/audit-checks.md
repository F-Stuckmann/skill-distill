# Generic Memory Databank & Auto-Population Audit Checks

This reference documents every deterministic check executed by
`scripts/audit_memory_kb.py` across any repository, plus the optional
`memory/audit_config.json` extension format for domain-specific invariants.

---

## 1. Databank Health & Schema Integrity

| Check Code | Severity | What It Detects | Fix |
| :--- | :---: | :--- | :--- |
| `DB_MISSING` | ERROR | No SQLite databank found when one is expected (`--db`, `kb/`, or `audit_config.json` present). | Build or initialize the databank. |
| `GREENFIELD_DATABANK_RECOMMENDED` | INFO | No databank exists yet, and greenfield signals score `>= 4/7` (structured data + producer scripts + episodic churn). | Review proposed SQLite/FTS5 schema sketches and scaffold via `references/new-flow-setup.md`. |
| `GREENFIELD_DATABANK_OPTIONAL` | INFO | No databank exists yet; moderate persistence signals (`2–3/7`). | Adopt a lightweight DB if specs/runs will span multiple sessions. |
| `GREENFIELD_DATABANK_NOT_NEEDED` | INFO | No databank exists yet and low persistence signal (`<= 1/7`). | Keep task stateless; avoid premature DB scaffolding. |
| `CORRUPT_DATA_JSON` | ERROR | Unparseable JSON file under `data/`. | Fix JSON syntax and re-validate against schema. |
| `TABLE_PK_UNDERSPECIFIED` | ERROR | Configured table PK omits required regime/scope keys. | Migrate PK so distinct regimes never overwrite each other. |
| `TABLE_MISSING_INDEXES` | WARN | Episodic or large table lacks indexes on `created_at` / `parent_id` / metric columns. | Add compound B-tree indexes matching query predicates. |
| `FTS_EXTERNAL_CONTENT_NO_SYNC_TRIGGERS` | WARN | External-content FTS5 table on mutable table lacks INSERT/UPDATE/DELETE triggers. | Add SQLite sync triggers so incremental upserts keep FTS5 fresh. |
| `BUILD_DB_SIDE_EFFECT_SCHEMA_WRITE` | WARN | `build_database()` rewrites schema files unconditionally during runtime builds. | Gate behind `export_schemas=False` and expose an explicit CLI command. |
| `GENERATED_DOCS_STALE` | WARN | `docs/generated/<entity>.md` omits records present in `data/<entity>/`. | Re-render deterministic Markdown views. |

---

## 2. Token Efficiency & Insertion Consistency

| Check Code | Severity | Threshold / Rule | Fix |
| :--- | :---: | :--- | :--- |
| `DATA_RECORD_PROSE_BLOAT` | WARN | Prose fields (`notes`, `description`, `summary`) > 35% of JSON and > 600 chars. | Move structured metrics/categories into typed fields; keep notes brief. |
| `LARGE_DATA_RECORD` | INFO | Single JSON file > 2,500 est. tokens. | Ensure callers query projected `view=` slices instead of raw files. |
| `PROMPT_TOKEN_BLOAT` | WARN | Configured prompt renderer exceeds its token budget. | Project underlying records with a compact `view=` before rendering. |
| `NO_VIEW_PROJECTION_IN_KB_TOOLS` | WARN | `json_blob` getter functions lack a `view=` / `fields=` projection argument. | Add compact `summary` / `header` / `full` projections. |
| `NO_INCREMENTAL_UPSERTS` | WARN | DB module only supports full rebuilds (no `upsert_*` / `insert_*`). | Add WAL-mode incremental `upsert_*` helpers. |

---

## 3. Retrieval Semantics & CLI Parity

| Check Code | Severity | What It Detects | Fix |
| :--- | :---: | :--- | :--- |
| `BEST_QUERY_MISSING_OUTCOME_FILTER` | ERROR | `get_best_*()` ranks records without filtering `outcome`. | Filter passing outcomes explicitly and scope by regime keys. |
| `FTS5_INDEX_OUT_OF_SYNC` | ERROR | Populated FTS5 table returns 0 hits for a token present in its own row. | Rebuild FTS5 index and attach sync triggers. |
| `VOCABULARY_DRIFT` | ERROR | Configured record tags/labels contain orphan values not in canonical emitter. | Align values to canonical vocabulary and add a unit test. |
| `FTS5_ZERO_HIT_PROBES` | WARN | Configured FTS5 query probes return 0 hits. | Add 2-stage `AND -> OR` BM25 fallback + synonym expansion. |
| `JSON_LIKE_TABLE_SCAN` | WARN | Query filters JSON/tag columns via substring `LIKE`. | Normalize tags into indexed SQLite junction tables. |
| `KB_TOOLS_UNEXPOSED_IN_CLI` | WARN | Public query/write functions in `tools.py` are absent from `cli.py`. | Expose matching CLI subcommands. |

---

## 4. Script & Skill Contracts (Schema Gap Discovery)

| Check Code | Severity | What It Detects | Fix |
| :--- | :---: | :--- | :--- |
| `SKILL_PHANTOM_CONTRACT_FILE` | ERROR | Skill references a backticked `.json`/`.yaml`/`.toml` manifest that no repo file or code reads/writes. | Replace phantom file contract with a live DB readiness/query CLI. |
| `REGEX_SCRAPING_FREE_TEXT_COLUMN` | WARN | Code scrapes `key=value` out of `reason`/`notes`/`summary` via regex without reading typed columns first. | Promote scraped attributes into typed columns on the schema/table. |
| `SKILL_READS_RAW_DATA_DIRECTLY` | WARN | Skill instructs reading/catting raw `data/*.json` files directly. | Use compact projected CLI queries instead. |

---

## 5. Pillar 6 — Mechanical / Automatic Memory Population Ladder

Every measurement, evaluation, benchmark, probe, or scoring script is
classified on a 4-tier ladder:

| Tier | Behavior | Finding Emitted | Target State |
| :--- | :--- | :---: | :--- |
| **Tier A (`auto_default_on`)** | Automatically persists verified outputs via WAL `upsert_*`, with `--no-save` / `--no-persist` opt-out. | *Clean (Gold Standard)* | Keep; verify top-level field sync. |
| **Tier B (`opt_in_only`)** | Has a DB writer gated behind `--persist` / `--log-*` (default drops facts). | `WARN: SCRIPT_OPT_IN_PERSISTENCE` | Flip to default-on + `--no-save` opt-out. |
| **Tier C (`ephemeral_producer`)** | Computes structured outputs (`--out`/`--json`/`stdout`) with 0 DB writes. | `WARN: PRODUCER_SCRIPT_NO_AUTO_POPULATE` | Wire into WAL `upsert_*` (or add schema table). |
| **Tier D (Manual / Partial / Full-Rebuild)** | Skill tells agent to hand-edit `data/*.json` (`SKILL_MANUAL_DB_UPDATE_FOR_AUTOMATABLE_DATA`), persister calls full `build_database()` (`NON_INCREMENTAL_PERSISTER`), or nested block fails to sync top-level fields (`PARTIAL_AUTO_SYNC`). | `WARN` | Make script auto-sync all derived fields via WAL upsert and remove manual edit steps from skills. |

---

## 6. Optional Declarative Config (`memory/audit_config.json`)

The auditor runs cleanly with **zero config** on any repository. To add
domain-specific invariants declaratively, place `memory/audit_config.json` (or
`.agents/memory_audit_config.json`):

```json
{
  "thresholds": {
    "max_notes_share_pct": 35.0,
    "max_single_record_tokens": 2500
  },
  "required_tables": ["attempts", "rooflines"],
  "required_table_pks": {
    "rooflines": ["task_id", "sku_id", "wgps", "n_items", "clock_mode"]
  },
  "required_table_columns": {
    "attempts": ["sku_id", "code_hash", "hypothesis", "diff_summary"]
  },
  "fts_probes": {
    "callable": "kb.tools:query_patterns",
    "terms": ["bank conflict", "coalescing"]
  },
  "vocabulary_checks": [
    {
      "name": "pattern_bottleneck_tags",
      "records_glob": "data/patterns/*.json",
      "record_field": "bottleneck_tags",
      "id_field": "pattern_id",
      "canonical_attr": "loop.core.tagging:RULES",
      "canonical_item_attr": "tag"
    }
  ],
  "partial_sync_rules": [
    {
      "file": "scripts/bw_sweep.py",
      "function": "_persist_bw_sweep",
      "expected_synced_fields": ["measured_dram_read_bw_gb_s", "measured_l2_rw_bw_per_sm_gb_s"]
    }
  ]
}
```
