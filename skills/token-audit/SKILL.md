---
name: token-audit
description: >-
  Audit any coding-agent session transcript (codex-exec, codex, claude, omp,
  antigravity, opencode, or Harbor/SkillsBench ATIF JSON) for token spend,
  cached-input context amplification, and universal tool-friction waste (source reads before use, --help/usage loops,
  verbose early stdout, ad-hoc reparsing, unbatched reads, redundant calls,
  error streaks), then route fixes to script CLIs or skill docs. Use when
  auditing agent token waste, diagnosing high context per turn, optimizing
  tool UX/CLI output size, or running a single-session pilot check before
  multi-trial distillation.
---

# Token & Tool-Friction Audit

Use this domain-agnostic mini-skill standalone on any coding-agent session log
(or inside `skill-distill` via `distill.py audit-tokens`) to diagnose where
tokens are wasted and fix the highest-ROI tool or skill bottlenecks before
scaling up trials.

---

## Step 1: Run the Deterministic Token Auditor

Run the bundled auditor directly on a session transcript (and optional
`usage.json` with exact token/cost totals):

```bash
# Agent-ready diagnostic with clipped evidence and fix routing
python3 ./scripts/token_audit.py <session.jsonl> [usage.json] --for-agent

# Machine-readable JSON (schema: token_audit_v2)
python3 ./scripts/token_audit.py <session.jsonl> [usage.json] --json
```

Read the prioritized findings report first for token-waste triage (clipped
evidence snippets are already included). When distilling a reference session
into a skill, combine this report with a deep read of the session transcript
and scratch scripts so the high-level workflow and domain methodology are
captured alongside token efficiency.

---

## Step 2: Interpret the 9 Universal Waste Signals

| Finding Code | Root Cause | Default Fix Route |
| :--- | :--- | :--- |
| `TOOL_SOURCE_READ_BEFORE_USE` | Agent read a script's source before executing it (docs/schema unclear). | `skill_doc+script_cli` |
| `TOOL_USAGE_UNCLEAR` | Repeated `--help` lookups or exit-2 usage/argument/schema errors. | `skill_doc+script_cli` |
| `TOOL_OUTPUT_TOO_VERBOSE` | Early call emitted >= 8 KB stdout, re-read across every remaining turn. | `script_cli` |
| `EARLY_CONTEXT_BLOAT` | >= 45% of total stdout entered in the first 5 steps. | `skill_doc+script_cli` |
| `OUTPUT_REPARSED_BY_AGENT` | Agent wrote ad-hoc `python -c`/`jq`/`awk`/`sed` to parse tool output. | `script_cli` |
| `REDUNDANT_CALL` | Identical successful read-only command executed multiple times. | `skill_doc` |
| `UNBATCHED_READ_STREAK` | >= 4 consecutive tiny sequential read-only turns. | `skill_doc` |
| `HIGH_ERROR_RATE` | Consecutive error streaks or elevated tool failure rate. | `script_cli+harness_env` |
| `HIGH_CONTEXT_PER_CMD` | Average >= 35k input tokens/step across the session. | `script_cli+skill_doc` |

---

## Step 3: Fix in Priority Order (`script_cli` -> `skill_doc` -> `harness_env`)

1. **Fix noisy/unclear CLIs first (`script_cli`):**
   - Add `--out <file>` so full payloads write to disk while stdout stays a
     compact `<= 30`-line summary table.
   - Add `--summary` / `--fields` / `--print-schema` so the agent never writes
     post-processing one-liners or reads tool source code.
2. **Clarify canonical usage in `SKILL.md` (`skill_doc`):**
   - Put one copy-pasteable invocation + expected output fields at the exact
     step where the tool is called.
   - Replace multi-file startup dumps with a single compact status/audit call.
3. **Re-verify on a single run before scaling:**
   - Re-run `token_audit.py` after fixing the top 1–2 findings and confirm
     `in/step`, `first 5 steps %`, and estimated wasted tokens drop cleanly.

---

## Step 4: Self-Contained Unit Tests

Run this mini-skill's bundled unit test suite after any edit to
`scripts/token_audit.py` or `SKILL.md`:

```bash
python3 -m unittest ./tests/test_token_audit.py
```
