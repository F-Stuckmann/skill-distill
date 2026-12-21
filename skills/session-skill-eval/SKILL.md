---
name: session-skill-eval
description: >-
  Evaluate coding-agent session logs (Antigravity, Claude Code, Codex, omp)
  against an existing workspace skill and its scripts to uncover bypassed
  tooling, repeated ad-hoc boilerplate, friction/error loops, and instruction
  gaps, then apply evidence-backed script + skill updates with mandatory
  unit-testing and contract validation. Use when auditing a prior session log,
  checking whether scripts cover real agent workflows, updating a skill from
  session evidence, or verifying a skill update with unit tests.
---

# Session Log Evaluation for Skill & Script Updating

Use this workflow to audit a completed coding-agent session log, identify where
an existing skill or its scripts fell short, upgrade the scripts and skill from
evidence, and **prove every update with deterministic unit tests** before
finishing.

*(Scope note: this skill evaluates and updates a workspace skill + its scripts
from session evidence. If you want to iteratively train/test a weaker student
model in `tmux` against a reference session, follow `skill-distill` after your
skill and unit tests pass here.)*

---

## Step 0: Locate & Slice the Target Session Log

Identify the target skill directory (e.g. `.agents/skills/<target>/`) and the
session JSONL transcript:

- **Antigravity:** list recent conversations via the `conversations` skill
  (`ListConversations`) and locate
  `<appDataDir>/brain/<conversation-id>/.system_generated/logs/transcript.jsonl`
  (use `transcript_full.jsonl` only for lines with `truncated_fields`).
- **Claude Code / Codex / omp:** locate `~/.claude/projects/<slug>/*.jsonl`,
  `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`, or
  `~/.omp/agent/sessions/<slug>/*.jsonl` (or a user-provided `.jsonl` path).
- **Slicing:** if only part of a long conversation applies, determine the
  1-indexed `--start-line` / `--end-line` window first so unrelated turns do
  not distort coverage metrics.

---

## Step 1: Run Deterministic Session Audit First

Always run the bundled deterministic auditor before manually skimming logs:

```bash
# Inspect already-analyzed transcript watermarks
python3 ./scripts/audit_session.py --show-checkpoints

# Audit new lines since the last checkpoint (read-only first; record checkpoint after approved edits)
python3 ./scripts/audit_session.py <session.jsonl> \
  --skill <target_skill_dir> \
  --since-last --top 12 \
  --out /tmp/session_audit.md

# Advance the checkpoint watermark once the audit/update is complete
python3 ./scripts/audit_session.py <session.jsonl> \
  --skill <target_skill_dir> \
  --start-line <N> --end-line <M> --record-checkpoint --note "<summary>"
```

Checkpoints are stored in `<repo>/memory/session_eval_checkpoints.json` (override
with `--checkpoint-file <path>`), keyed by conversation ID / relative log path,
so incremental evaluations never re-audit prior turns. Use `--start-line <N>
--end-line <M>` for explicit slices and `--json` for structured output. If an
Antigravity transcript lives in a sibling `<appDataDir>/brain/<other-id>/`
directory not mounted in the standard sandbox (`Session log not found`), retry
`audit_session.py` outside the sandbox (or inspect chunks via `read_file` in
Step 2).

Review the auditor's four core signals:
1. **Skill Script Coverage:** any documented script at `UNUSED` (0×) or
   `HIGH_ERROR` (>= 30% failure rate).
2. **Ad-Hoc & Bypass Work:** high inline `python -c`, `| python`, heredocs, or
   new throwaway/scratch `.py`/`.sh` harnesses written instead of calling a CLI.
3. **Friction & Error Categories:** recurring `sandbox_or_permission`,
   `timeout`, `quoting_or_shell_syntax`, `edit_target_mismatch`,
   `cli_flag_or_signature`, `missing_file_or_key`, or consecutive retry streaks.
4. **Tokens & Cost:** uncached/cached input, output, reasoning tokens, and API
   cost (missing metrics stay `n/a`, never fabricated zeros).

---

## Step 2: Deep-Dive Transcript Segments

When the log exceeds ~250 lines or exhibits repeated ad-hoc scripts/failures,
split the transcript into line chunks and fan out parallel read-only `research`
subagents using [references/audit-rubric.md](./references/audit-rubric.md) to
catalog:

1. Every `USER_INPUT` pivot or correction (exact line numbers).
2. Why each `UNUSED` or `HIGH_ERROR` script was bypassed or failed (missing
   flag, missing telemetry column, double-dispatch overhead, timeout without
   partial output, wrong schema key, etc.).
3. Exact boilerplate duplicated across ad-hoc harnesses or inline one-liners.
4. Skill instruction gaps (missing decision gate, outdated CLI flag, missing
   trap/caveat, or misleading ordering).

Never generalize from memory—tie every proposed change to concrete line numbers
and observed session evidence.

---

## Step 3: Explain Findings, Propose Changes & Ask Before Editing

**Mandatory Pre-Edit Approval Gate:** Before creating or modifying any file
(scripts, core modules, `SKILL.md`, `references/`, tests, or checkpoints),
**STOP** and present a concise, evidence-backed plan to the user:

1. **Audit Findings:** summarize the exact line range, script coverage gaps,
   repeated ad-hoc boilerplate, and friction/errors with line numbers.
2. **Proposed Edits & Rationale:** list every planned change grouped by
   priority (**scripts-first, fix-don't-bypass**), naming the exact files to
   create/edit and the regression unit tests to add:
   - **Priority 1 — Fix & Upgrade Existing Scripts:** patch bugs, missing
     flags, duplicate dispatches, silent failures, and timeout/error blind
     spots in existing scripts rather than adding prose workarounds in
     `SKILL.md`.
   - **Priority 2 — Extract Repeated Ad-Hoc Work into Reusable CLIs:** factor
     duplicated runner/metric/formatting/inspection boilerplate into generic
     core modules + clean CLIs (keep target-specific logic inside target
     drivers and declarative data files; never hardcode problem-specific hacks).
   - **Priority 3 — Update Target Skill Docs (`SKILL.md` + `references/`):**
     document *when to use which script* with verified CLI flags, add concise
     "don't do X because Y" traps, guide any unavoidable one-off `.py`/`.sh`
     helpers into `scratch/` (or `/tmp/`) or `tmp_` / `scratch_` / `adhoc_`
     filenames so `audit_session.py` detects bypasses reliably, keep `SKILL.md`
     `<= 220` lines via progressive disclosure, and keep skills free of private
     paths/leaks.
3. **Ask for Confirmation:** explicitly ask the user to approve or adjust the
   plan and **wait for their reply** before making any edits (skip this pause
   only if the user explicitly instructed you to apply edits directly without
   asking first).

Once approved, implement the agreed changes cleanly.

---

## Step 4: Mandatory Unit-Testing & Contract Validation Gate

**No skill or script update is complete until unit tests are added/updated and
verified passing.** Follow
[references/unit-test-checklist.md](./references/unit-test-checklist.md) and
execute all three layers:

1. **Layer 1 — Deterministic Skill Contract & Trigger Validation (required on every edit):**
   ```bash
   python3 ./scripts/validate_skill.py \
     <target_skill_dir> --max-lines 220

   # Optional: benchmark YAML description trigger precision/recall & sibling routing
   python3 ./scripts/eval_triggers.py \
     --skill <target_skill_dir> --cases triggers.jsonl --skills-dir <skills_dir> --min-f1 0.80
   ```
   Verifies YAML frontmatter, line budget, progressive-disclosure links,
   private-path/secret leak hygiene, live `--help` acceptance of every CLI
   flag documented in `SKILL.md`, and (when trigger cases are provided)
   trigger precision/recall, FPR, and multi-skill routing confusion matrix.
2. **Layer 2 — Deterministic Unit Tests for Every Added/Changed Script & Core Module:**
   - Write or extend `tests/test_<area>.py` using mocked drivers/runners and
     minimal fixtures (must run offline, fast, and deterministically without
     live GPUs or external APIs).
   - Include at least one **regression test per session-discovered bug or
     friction item** (e.g., timeout partial triage, spill gate, schema key
     parsing, nested preprocessor splicing, fail-clear on corrupt/missing input).
   - Assert honest telemetry invariants: missing values stay `None`/`n/a`,
     never zero-filled.
3. **Layer 3 — Skill Contract & Self-Contained Unit Suite Run:**
   ```bash
   python3 -m unittest ./tests/test_session_skill_eval.py
   ```
   Run both this mini-skill's self-contained tests and the target skill's unit
   test file(s). Fix every regression you introduced; if an unrelated
   pre-existing failure exists in the environment, verify and report it
   explicitly rather than hiding or skipping it.

---

## Step 5: Report Evidence, Changes & Verification

Deliver a concise final report containing:
1. **Session Audit Summary:** source conversation/log, line range, key script
   coverage gaps, ad-hoc boilerplate eliminated, and friction patterns found.
2. **Changes Applied:** grouped by Priority 1 / 2 / 3 with clickable file links.
3. **Verification Results:** exact `validate_skill.py` status (`PASS`) and
   `unittest` pass/fail counts for every suite executed.

---

## Progressive-Disclosure References

- [references/audit-rubric.md](./references/audit-rubric.md)
  — Subagent chunk-auditing prompt template, failure taxonomy, and rules to
  avoid overfitting skills to a single session.
- [references/unit-test-checklist.md](./references/unit-test-checklist.md)
  — 3-layer unit-testing checklist, regression-test mapping from session
  evidence, and `unittest` templates for skills and scripts.
