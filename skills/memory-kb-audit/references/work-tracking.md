# Playbook: Keeping Track of Work Performed

Long engineering and optimization campaigns span multiple turns, context
compactions, and separate sessions. Use this domain-agnostic protocol so every
experiment, measurement, dead end, and audit leaves a compact, queryable trail
in `memory/` without bloating context windows.

---

## 1. Per-Experiment Episodic Tracking

Every verified run worth remembering should be recorded as an append-only
structured record (e.g., `memory/playbook.jsonl`) AND WAL-upserted into your
episodic table in `memory/knowledge.db`:

| Field Group | Recommended Fields | Purpose |
| :--- | :--- | :--- |
| **Identity & Lineage** | `attempt_id`, `run_id`, `task_id`, `parent_id` | Lineage DAG and parent-child diff chain. |
| **Regime / Scope Keys** | environment/hardware ID, workload size, concurrency/mode | Prevents cross-regime mixing when ranking baselines. |
| **Deduplication** | `code_hash` (or normalized artifact hash) | Seeds resume deduplication so failed ideas are never repeated. |
| **Classification** | `strategy_tags`, `bottleneck_in` / `failure_tags`, `topology` | Enables precise dead-end and strategy filtering. |
| **Outcome & Metrics** | `outcome`, `failure_stage`, primary latency/score metrics | Honest measured values (`null` when unmeasured—never `0`). |
| **Structured Rationale** | `hypothesis`, `diff_summary`, `reason`, `created_at` | Eliminates fragile regex scraping of free-text notes. |

### Recording Work Mechanically

Prefer **Tier A automatic persistence** inside your evaluation/benchmark
scripts (default-on WAL upsert with `--no-save` opt-out for dry-runs). Where a
script still uses opt-in logging or for manual/ad-hoc experiments, log via the
CLI directly:

```bash
# Example CLI logging (adapt flags to your repo's KB CLI)
python3 -m kb log-attempt --task <task_id> --arch <env_or_arch> \
  --outcome regressed --hypothesis "<what changed and why>" \
  --reason "<concise measured delta>"
```

---

## 2. Pre-Work Memory Retrieval (Avoiding Repeat Experiments)

Before proposing a new variant or resuming after context compaction:

1. **Check environment/calibration readiness** via your DB CLI (never guess
   stale ceilings or rely on phantom manifest files).
2. **Retrieve top passing baselines** scoped to the exact task and regime
   (`outcome IN ('improved', 'neutral')` only).
3. **Inspect recent dead ends and search prior hypotheses via FTS5** before
   writing code, and seed automated loops' `seen_hashes` directly from the DB.

---

## 3. Tracking Audits & Schema Evolution (`memory_audit_checkpoints.json`)

After every databank/skill audit or schema upgrade, advance the watermark in
`memory/memory_audit_checkpoints.json`:

```bash
python3 ./scripts/audit_memory_kb.py \
  --record-checkpoint --note "<concise summary of audit & schema/script changes>"
```

Each checkpoint logs `audited_at`, `counts` (`ERROR` / `WARN` / `INFO`),
optional `session_log`, and `note` so future sessions can verify immediately
when the databank was last audited and whether regressions crept in.

---

## 4. Post-Run Consolidation (Promoting Wins into Curated Memory)

At the end of a campaign:
1. Query top verified `improved` episodic records for generalizable wins
   (repeatable gain, full verification pass, zero regressions).
2. Distill each reusable lesson into a typed curated card in `data/patterns/`
   (or your domain's knowledge directory) using only canonical tags/vocabularies.
3. Mark obsolete cards with `superseded_at` rather than deleting history, then
   rebuild the DB index and re-render `docs/generated/`.
