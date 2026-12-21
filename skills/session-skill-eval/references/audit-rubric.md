# Session Audit Rubric & Subagent Guide

Use this rubric during **Step 2** when deep-diving a session transcript after
running `scripts/audit_session.py`.

---

## 1. Parallel Chunking Strategy for Long Transcripts

For logs longer than ~250 lines, split into 2–4 contiguous line ranges (e.g.,
`1–450`, `451–900`) and invoke parallel read-only `research` subagents. Give
each subagent this exact checklist:

1. **User Prompts & Pivots:** list every `USER_INPUT` with line number and a
   verbatim or tight summary (especially user corrections — every user
   correction is a high-signal skill or script gap).
2. **Existing Script Usage vs. Bypasses:** for every script documented in the
   target skill, record exact CLI flags used, whether it succeeded, and if it
   was bypassed or patched mid-session.
3. **Ad-Hoc / Throwaway Boilerplate:** list every inline `python -c`, shell
   wrapper, custom benchmark/probe/parser script written during the session,
   total lines written, and what plumbing was copy-pasted across them.
4. **Friction, Errors & Retries:** record every failure with line number:
   - Missing CLI flag or double-execution overhead
   - Timeouts that lost partial progress
   - Schema/JSON key mismatches or wrong file names
   - Shell quoting/escaping errors (`python -c "..."` with backticks/quotes)
   - Sandbox or OS bridge issues
   - Silent anomalies (e.g., register spills, bad measurement artifacts,
     missing sanity warnings)
5. **Decision & Ordering Gaps:** record where the agent spent turns on low-value
   micro-tuning, forgot a gate, or had to be redirected by the user.

---

## 2. Classifying Findings: Script vs. Skill vs. Environment

Route every finding to the right layer so `SKILL.md` stays short and generic:

| Evidence Observed in Session | Root Cause Layer | Correct Fix |
| :--- | :--- | :--- |
| Agent wrote 3+ inline `python -c` post-processors or a 500-line harness | Missing/incomplete script capability | **Upgrade existing script or add a generic CLI**; document invocation in `SKILL.md`. |
| Existing script was used 0× because it lacked a flag or ran 2× slower | Broken/underpowered script | **Fix the script itself** (never add a prose workaround that bypasses it). |
| Agent hit a schema/key mismatch or silent anomaly (e.g., spill, aliasing) | Missing fail-clear guard or warning | **Add deterministic validation/warning in core/script** + regression unit test. |
| Agent skipped a workflow gate or ran steps in the wrong order | Unclear skill structure or buried gate | **Tighten `SKILL.md` step ordering**; move bulky detail into `references/*.md`. |
| Agent misconfigured one machine-specific path or local tool | Environment/driver config | **Make path configurable via env var / CLI flag** (never hardcode `/Users/<user>/` or `C:\Users\<user>\`). |

---

## 3. Anti-Overfitting Guardrails

Before editing the target skill, audit your planned edits against these rules:

- **No problem/answer leaks:** teach the *method, gate, and script invocation*
  — never hardcode one session's task-specific constants, filenames, or final
  solution into a general skill.
- **No private machine paths or secrets:** replace user home paths with CLI
  flags, env vars, or placeholders (`<path>`, `<user>`).
- **Generic algorithm vs. target driver:** keep target-agnostic orchestration,
  math, and reporting in shared core modules (`loop/core/`, `scripts/`); keep
  hardware/OS/compiler specifics inside target drivers and declarative data.
- **Progressive disclosure:** keep `SKILL.md` under `220` lines. Move tables,
  templates, and detailed caveats to `references/*.md` and link them with
  relative `./references/<name>.md` links.
- **Ad-hoc script naming convention (auditability):** instruct agents in the
  target skill to put any unavoidable temporary `.py`/`.sh` helper under
  `scratch/` (or `/tmp/`) or prefix the filename with `tmp_`, `scratch_`, or
  `adhoc_` (outside managed `scripts/`, `tests/`, `loop/`, `.agents/skills/`).
  This keeps repositories clean and guarantees `audit_session.py`'s
  `_is_likely_adhoc_file()` (which also matches `opt_`, `verify_`, `probe`,
  `bench`, `ablation`, `shootout`, `pareto_`, `sweep_`, `tune_`, `exp_`) catches
  every tooling bypass in future sessions.
