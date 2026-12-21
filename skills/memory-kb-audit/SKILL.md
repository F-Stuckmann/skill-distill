---
name: memory-kb-audit
description: >-
  Audit any agent memory databank (SQLite/FTS5 DB, typed JSON/JSONL records,
  and schemas) together with scripts and workspace skills to verify
  token-efficient and consistent DB access/insertion, detect mechanical
  auto-population opportunities, uncover missing schema fields, guide setup of
  new memory-backed workflows, and track work performed across sessions. Use
  when auditing a memory databank, checking DB token efficiency or
  auto-population, evaluating scripts/skills for schema gaps, setting up a new
  memory-backed flow, or establishing work-tracking hygiene.
---

# Memory Databank, Token-Efficiency & Auto-Population Audit

Use this domain-agnostic workflow to audit any project's memory databank
(SQLite/FTS5, typed JSON/JSONL records, and query/write CLIs) together with its
scripts and skills—detecting token waste, missing schema fields, and missed
opportunities for **mechanical/automatic memory population**, designing clean
new memory-backed flows, and tracking work durably across sessions.

---

## Step 0: Check Audit History & Scope

Inspect prior audit checkpoints before running a fresh pass:

```bash
python3 ./scripts/audit_memory_kb.py --show-checkpoints
```

Decide whether you are:
- **Auditing an existing databank + skills/scripts** (Steps 1–2 + Step 5),
- **Evaluating a greenfield repo (no DB yet) for databank & schema possibilities** (Steps 1 + 3 + 5),
- **Setting up a new memory-backed workflow** (Step 3 + Step 5), or
- **Hardening work tracking & cross-session continuity** (Step 4 + Step 5).

---

## Step 1: Run Deterministic 6-Pillar Audit

Run the bundled domain-agnostic auditor first (auto-discovers SQLite DBs,
`data/`, KB code, `scripts/`, `.agents/skills/`, and optional
`memory/audit_config.json` for repo-specific invariants):

```bash
python3 ./scripts/audit_memory_kb.py \
  --out /tmp/memory_kb_audit.md

# Optional: override DB/config paths, audit a session transcript, or emit teacher routing
python3 ./scripts/audit_memory_kb.py \
  --config memory/audit_config.json --session-log /tmp/session.jsonl \
  --for-agent --json --out /tmp/memory_kb_audit.json
```

When a repository has **no SQLite databank yet** (and no `kb/` package or
`audit_config.json` expecting one), the auditor automatically switches to
**Greenfield Databank Opportunity Evaluation** (`databank_mode:
greenfield_evaluation`): it scans structured data files, measurement/producer
scripts, and optional session logs, scores `worth_creating` (`high` | `medium`
| `low`), and emits concrete candidate SQLite/FTS5 `CREATE TABLE` sketches plus
Tier-A auto-population candidates.

Review all six deterministic audit pillars (details in
[references/audit-checks.md](./references/audit-checks.md)):

1. **Databank Health & Schema Integrity:** table row counts, compound indexes
   on timestamp/parent/metric columns, FTS5 sync triggers on mutable tables,
   composite PKs, runtime schema-write side effects, and generated-doc staleness.
2. **Token Efficiency & Insertion Consistency:** unstructured prose share in
   JSON records (`<= 35%`), oversized records lacking `view=`/`fields=`
   projections, prompt token budgets, and WAL incremental `upsert_*` vs. full
   rebuilds.
3. **Retrieval Semantics & CLI Parity:** FTS5 index sync & recall probes,
   normalized tag junction tables vs. JSON `LIKE` scans, outcome filtering on
   `get_best_*` queries, optional vocabulary drift, and full CLI parity.
4. **Script & Skill DB-Access Contracts (Schema Gap Discovery):**
   - Phantom manifest files referenced in skills with zero code producers,
   - Skills instructing raw `data/*.json` reads instead of compact CLI views,
   - Code regex-scraping `key=value` pairs out of free-text columns (`reason`,
     `notes`, `summary`)—a direct signal of missing schema columns.
5. **Work-Tracking & Episodic Coverage:** empty episodic/log tables,
   session-log DB CLI vs. raw-JSON reads, and audit checkpoint history.
6. **Mechanical / Automatic Memory Population:** classifies every measurement,
   evaluation, benchmark, or discovery script onto a **4-tier ladder**:
   - **Tier A (`auto_default_on`):** persists verified results to DB/data by
     default via WAL upsert, with `--no-save` / `--no-persist` opt-out.
   - **Tier B (`opt_in_only`):** requires an opt-in flag (`--persist`,
     `--log-*`) so default runs silently drop facts (`SCRIPT_OPT_IN_PERSISTENCE`).
   - **Tier C (`ephemeral_producer`):** computes structured outputs with 0 DB
     writes (`PRODUCER_SCRIPT_NO_AUTO_POPULATE`).
   - **Tier D (`manual / non-incremental`):** skills asking agents to hand-edit
     `data/*.json` for automatable data, partial field sync, or persisters
     calling full `build_database()` instead of incremental `upsert_*`.

---

## Step 2: Classify Findings & Upgrade Schema / Auto-Population Layer

Group fixes by leverage before editing:

1. **Priority 1 — Schema & Key Integrity:** add missing typed columns/models
   and composite PKs covering every regime/scope axis; export JSON Schemas via
   an explicit command rather than runtime DB builds.
2. **Priority 2 — Mechanical Auto-Population & Token Efficiency:** promote
   Tier B/C producer scripts to **Tier A (default-on WAL upsert + `--no-save`
   opt-out)**, sync top-level summary fields automatically, add `view=`
   projections, normalized junction tables, and full CLI subcommands.
3. **Priority 3 — Skill Contracts & Work Tracking:** remove phantom manifests,
   manual JSON-edit steps, and raw JSON reads from skills; re-render generated
   docs.

---

## Step 3: Setting Up a New Memory-Backed Flow

When adding a new domain, benchmark suite, or multi-step agent workflow, follow
[references/new-flow-setup.md](./references/new-flow-setup.md):

1. **Separate truth from index:** keep human-diffable typed JSON in `data/`
   and append-only episodic JSONL in `memory/`; treat SQLite + FTS5 as a fast,
   rebuildable + WAL-upsertable query index.
2. **Design keys around real query & invalidation axes:** include every regime
   dimension that changes measurements. Never bury structured numbers in prose.
3. **Default to mechanical auto-population:** every deterministic measurement,
   verification, or evaluation script should auto-populate memory by default
   (`--no-save` opt-out) via WAL `upsert_*`—reserve manual/agent review only
   for curated, high-level knowledge cards.
4. **Ship progressive disclosure & optional `audit_config.json`:** expose
   compact `summary`/`header` views via CLI and declare domain-specific PKs,
   vocabularies, and token budgets in `memory/audit_config.json`.

---

## Step 4: Keeping Track of Work Performed

To eliminate compaction amnesia and cross-session rework, follow
[references/work-tracking.md](./references/work-tracking.md):

1. **Auto-record every verified run:** append typed episodic records with
   artifact/code hash, scope keys, structured hypothesis/diff, and outcome.
2. **Query before proposing:** check top passing baselines, dead ends, and FTS5
   search over prior hypotheses before starting new work.
3. **Advance checkpoints & promote wins:** record audit checkpoints in
   `memory/memory_audit_checkpoints.json` and promote repeatable breakthroughs
   into curated pattern/knowledge cards.

---

## Step 5: Mandatory Verification Gate

```bash
# 1. Fail-closed 6-pillar audit (0 ERROR findings)
python3 ./scripts/audit_memory_kb.py --fail-on-error

# 2. Run this mini-skill's self-contained unit tests (including contract validation)
python3 -m unittest ./tests/test_memory_kb_audit.py
```

Once green, advance the checkpoint watermark:

```bash
python3 ./scripts/audit_memory_kb.py \
  --record-checkpoint --note "<concise summary of audit & updates>"
```

---

## Progressive-Disclosure References

- [references/audit-checks.md](./references/audit-checks.md)
  — Complete catalog of all 6 generic audit pillars, 4-tier mechanical
  auto-population ladder, and optional `audit_config.json` schema.
- [references/new-flow-setup.md](./references/new-flow-setup.md)
  — Domain-agnostic blueprint for designing a new memory-backed flow.
- [references/work-tracking.md](./references/work-tracking.md)
  — Playbook for compaction-proof experiment logging, checkpoints, and
  post-run consolidation.
