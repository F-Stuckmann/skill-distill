---
name: skill-distill
description: Turn a good coding-agent session (Claude Code, Codex, omp, Command Code, Antigravity) into a skill that lets a chosen open-weight model in a chosen harness reproduce the same task, by looping: deep-read and audit the reference, write the skill and scripts, run isolated trials in tmux, evaluate script edits and isolation, diagnose failures, fix and re-test until 3/3 match and the user accepts it. Use when the user says "distill this session", "make a skill so DeepSeek/GLM/Qwen can do what you just did", "teach <model> in <harness> to reproduce this", or "skill-distill". Not for writing a skill from scratch with no reference session, and not for fine-tuning.
---

# skill-distill

You are the **teacher**. A reference session went well; the user names a **student** (`adapter:model`, e.g., `command-code:deepseek/deepseek-v4.1-flash` or `omp:<provider/model>`). Produce a skill + deterministic scripts that let the student match the reference from the same starting state and verbatim prompt. The **user** makes the final pass/fail call.

All deterministic bookkeeping lives in `scripts/distill.py` (paths relative to this skill folder). Deep guides:
- [references/isolation-and-parallelism.md](./references/isolation-and-parallelism.md) — mount-namespace sealing, `--max-parallel`, `suite run/ps/stop`, `resource_lock.py`, and safe `checks.sh` rules.
- [references/failure-diagnosis-and-generalization.md](./references/failure-diagnosis-and-generalization.md) — `diagnose`, deterministic self-eval gates, reasoning-model traps, anti-overfitting, and over-scrubbing regression checks.
- [references/benchmarking-patterns.md](./references/benchmarking-patterns.md) — `--no-skill` A/B lift, `blind-pack`/`blind-resolve`, OOD `conversations-suite`, `eval-triggers`, and `export-harbor`.

## 0. Settle Inputs & Smoke-Check Student

Collect from the conversation (ask only what cannot be worked out): **student (`adapter:model`)**, **reference log** (`scripts/extract_session.py --current claude|codex|omp --cwd <dir>`), **verbatim task prompt**, **starting git commit** (commit dirty starts to a throwaway branch first), and **reference workspace**.

Run a 1-minute student smoke test before starting (e.g., `command-code -p --model deepseek/deepseek-v4.1-flash --yolo --trust --no-skills --no-plugins --safe-mode --skip-onboarding --no-session -- "Create hello.txt containing hi, then reply DONE."`).

## 1. Initialize Run or Multi-Subskill Suite

```bash
python3 scripts/distill.py init runs/<task> \
  --prompt prompt.md --student command-code:deepseek/deepseek-v4.1-flash --base <repo>@<commit> \
  --mode live --variant missing_keys --seed-skill .agents/skills/<name> \
  --unit-tests "python3 -m unittest ..." --max-parallel 2 --max-wait-credit-s 1200 \
  --max-tokens 250000 --max-cost-usd 1.50 --max-wall-s 900 \
  --reference <session.jsonl> --reference-workspace <dir> --timeout-min 35
```

- `runs/` is private (never commit). `run.json` stores the pinned commit at `base.ref` (not `base_ref`); update it with `distill.py sync` rather than hand-editing JSON.
- Decompose complex workflows into ascending tiers (`unit` → `mock` → targeted `live` with `full`/`missing_keys` variants → `e2e` with `partial_80`) orchestrated via `distill.py suite <suite.json> --action init|check-unit|status|compare|sync|ps|run|stop|report|pareto`.

## 2. Define Acceptance & Dual-Gate `checks.sh`

Write `runs/<task>/acceptance.md` (4–10 observable outcomes) and `runs/<task>/checks.sh` (uses `$WORKSPACE`, `$OUT`, `$TMPDIR` — **never hardcoded `/tmp/` paths**, never static thermal-sensitive timings; `evidence` merges `run.json["env"]` automatically). Verify both sanity gates pass:

```bash
python3 scripts/distill.py check-unit runs/<task> --check-nop --check-reference --strict-checks-tmp
python3 scripts/distill.py evidence runs/<task> --reference
```

## 3. Deep-Read Reference, Audit, Extract Scripts, Write Skill

Run unified audits (`token-audit`, `session-skill-eval`, `memory-kb-audit`) on the reference **and** deep-read the actual transcript (`reference.md` / raw `transcript.jsonl`, chunked across parallel read-only subagents when >300 lines) plus every scratch script body:

```bash
python3 scripts/distill.py audit-all runs/<task> --reference --for-agent
python3 scripts/distill.py check-analysis runs/<task>
```

1. **Fill `runs/<task>/reference/workflow_analysis.md`** with all 5 sections and exact `L<n>` citations (`trial` fails closed until `check-analysis` passes).
2. **Extract & fix deterministic scripts first (`skill/scripts/` and repo scripts):** Script repeatable data mining, verification, and diagnostics; fix script defects upstream rather than adding prose workarounds.
3. **Audit or evaluate a memory databank (`audit-kb`):** Fix DB `ERROR`s, promote Tier B/C producers to Tier A, or review greenfield SQLite/FTS5 candidates.
4. **Author `runs/<task>/skill/SKILL.md` (`<=220` lines; move deep guides to `skill/references/`), validate, and confirm scope with the user before trials:**
   ```bash
   python3 scripts/distill.py validate-skill runs/<task> --max-lines 220
   ```
   - Number steps in execution order with exact commands and expected outputs; pass decisions with 1-clause reasons; list traps ("don't do X because Y"); end with mandatory verification; never hand over finished output (short snippets `<=40` lines only when unavoidable).
   - For reasoning models: avoid vague architecture phrasing, bound Step-1 exploration (`<=5` calls), audit anti-read bans against `setup` fixtures, and mandate `best_*` backup + early deliverable checkpoint on the first passing candidate.

## 4. Run Student (`-k 1` Pilot → Audit → `-k 3` Confirm)

Never burn `-k 3` on an untested draft. Run `-k 1` first, triage with `audit-all`, fix the top 1–2 `script_cli`/`skill_doc` findings, then confirm with `-k 3`:

```bash
# Optional A/B baseline arm
python3 scripts/distill.py trial runs/<task> --no-skill -k 3

# Step 4a: -k 1 pilot, non-blocking live inspection, evidence & unified audit
python3 scripts/distill.py sync runs/<task> --ref HEAD --sync-skill
python3 scripts/distill.py validate-skill runs/<task> --max-lines 220
python3 scripts/distill.py trial runs/<task> -k 1 --max-parallel 2
python3 scripts/distill.py status runs/<task> --watch --stall-min 8
python3 scripts/distill.py evidence runs/<task>
python3 scripts/distill.py audit-all runs/<task> --for-agent

# Step 4b: Scale to -k 3 (or orchestrate a multi-run suite under a global cap)
python3 scripts/distill.py trial runs/<task> -k 3 --max-parallel 2
python3 scripts/distill.py suite suite.json --action run --max-parallel 6 -k 3 --sync-skills
python3 scripts/distill.py suite suite.json --action ps
```

If shared hardware is used across parallel trials, wrap hardware calls with `scripts/resource_lock.py` and verify zero overlaps via `python3 scripts/resource_lock.py --verify-log --resource <name> --top 5` (see [references/isolation-and-parallelism.md](./references/isolation-and-parallelism.md)). Use `distill.py stop runs/<task> --iter N --trial K` to cancel stuck trials cleanly.

## 5. Judge Trials, Enforce Isolation & Script-Edit Gates, Diagnose & Fix

Inspect `evidence/checks.log`, `evidence/trace.md`, `evidence/isolation_audit.json`, `evidence/script_edits.patch`, and outputs directly. Cluster failures across trials with `distill.py diagnose runs/<task> --iter N`.

- **Mandatory Isolation Gate (fail-closed):** Any `isolation_audit.json` violation blocks `match`/`close` in `verdict` and `blind-resolve --record` — record as `broken` or `miss` and fix namespace/masking config.
- **Mandatory Student Script-Edit Gate (fail-closed):** Whenever `SCRIPT_EDITS > 0`, inspect `evidence/script_edits.patch` and choose `--script-fix-eval`:
  - `upstream`: port clean fix + unit tests upstream, commit, and run `distill.py sync --ref HEAD`.
  - `redesign`: real script gap, hacky student patch → implement clean generic fix upstream + tests.
  - `reject`: unsafe/overfit/check-weakening workaround → fix the skill/CLI gap that caused it.
  - `no_change`: harmless transient experiment.

```bash
python3 scripts/distill.py verdict runs/<task> --iter N --trial K \
  --verdict match|close|miss|broken --score 0-10 \
  --divergence "earliest divergence" --note "what passed/failed" --fix "targeted change" \
  --script-fix-eval upstream|redesign|reject|no_change --script-fix-note "rationale"
```

Prefer **deterministic pre-work plan gates + diagnostic classifiers** over extra prose when students waste turns or pick dominated approaches (calibrate every hard gate on the reference first). Run periodic **anti-overfitting checks** (`validate-skill --forbid-file`) and always re-run `-k 3` after scrubbing task specifics (see [references/failure-diagnosis-and-generalization.md](./references/failure-diagnosis-and-generalization.md)).

Stop looping when a `-k 3` confirmation iteration hits `3/3 match`, or after 8 iterations / 3 consecutive iterations without best-score improvement.

## 6. User Decision, Archive & Deliver

```bash
python3 scripts/distill.py ledger runs/<task>
python3 scripts/distill.py report runs/<task>
python3 scripts/distill.py suite suite.json --action compare
python3 scripts/distill.py accept runs/<task> --iter N --decision pass|fail --note "<user words>"
```

On `fail`, add the user's note to `acceptance.md` and iterate. On `pass`, `accept` copies the skill to `runs/<task>/final/<name>/` and archives `conversations/<task>/` (automatically excluded when copying into future student workspaces).

Before delivering: add a "Tested with" line (harness, model, iterations, match rate), re-run `validate-skill`, install into the target skills directory (`~/.agents/skills/<name>/` for Command Code/Codex, `~/.omp/agent/skills/<name>/` for omp, `~/.claude/skills/<name>/` for Claude Code), and **always report the pass-rate summary followed directly by the Tokens & Cost table** (`distill.py ledger` / `scripts/session_costs.py`).
