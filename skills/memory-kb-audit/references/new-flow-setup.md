# Blueprint: Setting Up a New Memory-Backed Flow

Follow this domain-agnostic checklist whenever you add a new workflow,
evaluation harness, benchmark family, or multi-step agent skill that reads or
writes durable project memory.

---

## 1. Define the Storage Topology (Truth vs. Index)

Keep the dual-mode separation clean:
- **Version-controlled declarative truth (`data/<entity>/*.json`):** typed
  environment specs, capability manifests, curated knowledge cards, and
  references.
- **Append-only episodic log (`memory/playbook.jsonl` or `memory/episodes.jsonl`):**
  every verified run, experiment, dead end, and regression as one JSON line.
- **Query & retrieval index (`memory/knowledge.db`):** SQLite (WAL mode) +
  FTS5 + normalized junction tables. Rebuildable from `data/` + JSONL at any
  time, and updatable in O(1) via incremental `upsert_*` calls during live runs.

---

## 2. Design the Schema Around Real Query & Invalidation Axes

1. **Composite keys over flat scalars:** include every regime/scope axis that
   changes measurements or validity (e.g. `(env_id, hardware_id, concurrency,
   dataset_size, mode)` rather than a single global scalar).
2. **Typed fields over prose `notes`:** any number or category a script
   compares, filters, or plugs into a model MUST have a typed field. Reserve
   prose `notes` strictly for short non-numeric caveats (`<= 35%` of JSON).
3. **Honest telemetry invariants:** unmeasured or unsupported fields stay
   `None` / `null` with an explicit reason—never `0`, `0.0`, or `"none"`.
4. **Indexes, junction tables, and FTS5 sync triggers upfront:**
   - Add compound B-tree indexes matching your `WHERE` + `ORDER BY` clauses.
   - Normalize multi-value tags into junction tables (`<entity>_<tag_kind>`)
     instead of querying JSON arrays with `LIKE`.
   - Attach FTS5 virtual tables with `AFTER INSERT / UPDATE / DELETE` triggers
     so incremental WAL upserts never desync full-text search.
5. **Explicit schema export:** export JSON Schemas via an explicit CLI command
   (never as a hidden side effect of runtime DB builds).

---

## 3. Default to Mechanical / Automatic Memory Population

Separate **mechanically verifiable facts** from **curated high-level synthesis**:

| Memory Type | Population Mode | Pattern |
| :--- | :--- | :--- |
| Deterministic measurements, calibrations, benchmarks, test/eval runs, derived ceilings | **Automatic Default-On (Tier A)** | Script automatically writes typed JSON/JSONL + WAL `upsert_*` into SQLite; provide `--no-save` / `--no-persist` for dry-runs & unit tests. Never rely on agents remembering opt-in `--persist` flags or hand-editing `data/*.json`. |
| Top-level summary fields derived from nested measurements | **Automatic Field Sync** | Sync top-level scalar ceilings inside the same persister that writes detailed nested profiles so no manual follow-up edit is needed. |
| Reusable high-level pattern/strategy cards | **Evidence-Gated Promotion** | Surface candidate wins automatically from episodic tables (`outcome = 'improved'`, verified, repeatable) and promote into `data/patterns/` with canonical vocabulary validation. |

---

## 4. Build Token-Efficient Read & Consistent Write Surfaces

1. **Projected views (`view=`):** every getter returning blobs `> 500` tokens
   must expose compact projections (`summary` / `header` / `full`) so prompt
   prefixes and CLI calls stay small.
2. **WAL incremental upserts:** implement `upsert_<entity>()` so scripts update
   truth + SQLite in milliseconds without full-DB rebuilds.
3. **Full CLI parity:** expose every read/write function in the DB CLI so
   agents never write ad-hoc SQL or read 20 KB raw JSON files.
4. **Declarative audit config:** add `memory/audit_config.json` declaring your
   flow's required table PKs, structured columns, canonical tag vocabularies,
   FTS5 probes, and prompt token budgets.

---

## 5. Ship Deterministic Verification Tests

Add offline unit tests verifying:
- Schema validation accepts valid records and rejects malformed values.
- Incremental `upsert_*` matches full DB rebuilds and keeps FTS5 in sync.
- Projected views stay under token budgets and retain required fields.
- Producer scripts default-on persist (and respect `--no-save` in dry-runs).
- `audit_memory_kb.py --fail-on-error` and `validate_skill.py` both pass.
