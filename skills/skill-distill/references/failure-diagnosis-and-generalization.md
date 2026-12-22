# Failure Diagnosis, Deterministic Self-Eval Gates & Generalization

Distillation patterns distilled from multi-model (Codex + DeepSeek) live distillation runs.

---

## 1. Failure-to-Fix Routing (Deterministic Self-Eval Gates > Prose)

First cluster failures across trials with one command instead of reading raw logs manually:

```bash
python3 scripts/distill.py diagnose runs/<task> --iter N
```

Then match the failure mode to the right fix:

| Failure Mode Observed in Trials | Root Fix |
| :--- | :--- |
| Agent skips logical steps, picks dominated algorithms, or wastes turns exploring | Build a **deterministic pre-work plan gate** (`<1s`, fail-closed exit 1 with `--print-schema`) and a **metric-driven bottleneck classifier** (`DIAGNOSIS[...]`) rather than adding more prose. |
| Agent claims "90% efficiency" on a bad approach | Eliminate **self-referential grading**: display an absolute problem-level baseline/floor alongside per-variant efficiency in tools and reports. |
| Agent reads tool source or runs `--help` (`TOOL_SOURCE_READ_BEFORE_USE` / `TOOL_USAGE_UNCLEAR`) | Add a copy-pasteable invocation + minimal schema in `SKILL.md`, or add `--print-schema` to the CLI. |
| Agent repeats ad-hoc parsing/measurement across trials (`audit-scripts`) | Extract it into a verified deterministic script in `skill/scripts/` and call that script from `SKILL.md`. |
| Student edited a repo/skill script (`SCRIPT_EDITS > 0`) | Inspect `evidence/script_edits.patch`, decide `upstream` / `redesign` / `reject` / `no_change`, fix real bugs upstream with unit tests, and run `distill.py sync --ref HEAD`. |
| Hard gate causes student to quit cleanly in 2 min without delivering | Calibrate gate thresholds against the **reference solution's exact parameters** first, validate impossible floor inputs, and instruct: *"revise/redesign plan until gate PASS — never exit without delivering the artifact."* |
| Student hits `exit 8 [TURN_CAP]` or `exit 124 [TIMEOUT]` before writing final report | Mandate building all required deliverables / first passing solution first, backing up `best_*`, capping late micro-tuning to 2–3 targeted attempts, and checkpointing the final report immediately on passing the gate. |
| Monolithic 15–25 min thinking stalls (`THINKING_STALL`) on reasoning models | Replace vague/aspirational architecture phrases with concrete, bounded Stage-1-first steps and expose every referenced scalar config value directly in Step-1 CLI output. |
| Over-broad anti-read ban breaks adaptation of provided fixtures | Audit forbidden file globs against `run.json["setup"]`: ban repo internals, explicitly allow provided workspace fixtures via `cp` + targeted `sed -n` slices (never unbounded `read_file` dumps). |
| Environment / `checks.sh` failure | Rerun `checks.sh` on the reference first (`--check-reference`); fix `checks.sh` or `--setup`, not the skill, and do not count the broken trial. |

---

## 2. Generalization & Anti-Overfitting Review Cadence

Iterative distillation on a single task silently leaks task-specific thresholds, file names, dataset labels, or hardware constants into both `SKILL.md` and repo scripts.

1. **Periodic Anti-Overfitting Audit:** Every 2–3 iterations (and before `accept`), audit `SKILL.md` and helper scripts for task/benchmark/SKU-specific constants:
   ```bash
   python3 scripts/distill.py validate-skill runs/<task> --forbid-file forbidden_domain_terms.txt
   ```
2. **Generalize Scripts First, Not Prose:** If a script hardcodes a single workload's dimensions, metric units, or paths, move those into a declarative workload/config spec and unit-test it on a second synthetic workload.
3. **Mandatory Over-Scrubbing Regression Rule:** Scrubbing concrete examples out of a skill often accidentally weakens hard invariants (turning a strict ban into soft prose like *"consider evaluating"*). **Always re-run `-k 3` confirmation immediately after scrubbing** and verify every hard invariant still holds in generic form.
4. **Multi-Trace OOD Verification:** Once the primary task passes `3/3`, attach real-world out-of-distribution cases via `distill.py add-conversation --role ood` and run `conversations-suite` (see [benchmarking-patterns.md](./benchmarking-patterns.md)).

---

## 3. Judging Craft & High-Stakes Verification

- **Never trust the student's final summary.** Run `checks.sh`, inspect `evidence/isolation_audit.json`, `evidence/script_edits.patch`, `evidence/checks.log`, and inspect the output directly (full-resolution screenshots or live execution, checking start/middle/end states).
- **Strict `match` standard:** `match` means you would hand this result to the user as equal to the reference; if you hesitate, score `close`.
- **Eliminate confirmation bias:** On high-stakes iterations, use `acceptance.json` + `blind-pack` / `blind-resolve --record` (which enforces both `script_edits` and `isolation_audit` gates).
- **Stop looping** when all 3 trials of a confirmation iteration are `match`, or after 8 iterations / 3 consecutive iterations with no improvement in best score.
