---
name: skill-distill
description: Turn a good coding-agent session (Claude Code, Codex, omp) into a skill that lets a chosen open-weight model in a chosen harness reproduce the same task, by looping: write the skill, run the student in tmux on a fresh copy of the starting state, compare its result with the reference, fix the skill, run again, until the student matches and the user accepts it. Use when the user says "distill this session", "make a skill so DeepSeek/GLM/Qwen can do what you just did", "teach <model> in <harness> to reproduce this", or "skill-distill". Not for writing a general-purpose skill from scratch with no reference session, and not for fine-tuning.
---

# skill-distill

You are the **teacher**. A session just went well: the reference. The user names a **student**: an agent
harness plus a model (for example omp with DeepSeek-V4.1-Flash). Your job is to produce a skill that lets the
student do the same task from the same starting state, with the same prompt, and get a result as good.

You do not stop at a draft. You test the skill on the student, look at what it actually did, fix the skill
where the student went wrong, and test again. The **user** makes the final pass/fail call. Calling this
skill on a session already tells you the user considers that session good.

Everything deterministic is in `scripts/distill.py` (paths below are relative to this skill's folder).
You do the parts that need judgement: what the skill says, and whether a trial matches.

## 0. Settle the inputs

Get these from the conversation. Ask only for what is missing and cannot be worked out:

| input | default |
|---|---|
| student harness + model | must be named by the user. Check that it answers before going further (step 1) |
| reference session | the current session: `scripts/extract_session.py --current claude --cwd <dir>` (or `codex`, `omp`) |
| task prompt | the first user message of the reference, verbatim. Do not improve it: the student gets the same prompt |
| starting state | the git commit the reference started from (`git rev-list -1 --before=<session start> HEAD`), or `empty` |
| where the reference's result lives | the reference's working directory |

If the reference started from uncommitted changes, commit them to a throwaway branch first so the start can be
reproduced. If the task needs machines, services or data outside the repo (a GPU box, an API), write down how
each trial gets a clean copy, and pass that as `--setup`. A trial that starts in a dirty state cannot be judged.

## 1. Check that the student works at all

Run a 1-minute task through the adapter before anything else, e.g. for Command Code:
`command-code -p --model deepseek/deepseek-v4.1-flash --yolo --trust --no-skills --no-plugins --safe-mode --skip-onboarding --no-session -- "Create hello.txt containing hi, then reply DONE."`
(or for omp: `omp -p --no-session --model <provider/id> "Create hello.txt containing hi, then reply DONE."`).
Wrong model id, missing key, or a server that is down will otherwise look like a skill failure.

## 2. Create the run (and modular subskill unit-test suites)

```
python3 scripts/distill.py init runs/<task> \
  --prompt prompt.md --student omp:<provider/model> --base <repo>@<commit>|empty \
  --mode unit|mock|live|e2e --variant full|missing_keys|partial_80|mock_hw \
  --seed-skill .agents/skills/<subskill> --unit-tests "python3 -m unittest ..." \
  --max-tokens 250000 --max-cost-usd 1.50 --max-wall-s 900 \
  --reference <session.jsonl> --reference-workspace <dir> [--setup "npm ci"] [--timeout-min 90]
```

`runs/` holds private material (raw session logs, your machine's paths). Never commit it or publish it.

### Modular Subskill Unit-Testing, Mockers & Staged Promotion

When a complex workflow decomposes into distinct subskills (for example: HW/ISA benchmarking,
algorithm roofline evaluation, Pareto evaluation, forced algorithm switching, and end-to-end
optimization), **never jump straight to expensive end-to-end runs.** Distill and unit-test each
subskill individually in four ascending tiers before running end-to-end:

1. **Deterministic Python unit tests (`--unit-tests`, `distill.py check-unit`):** Verify scripts,
   hardware mockers, trace-analysis parsers, and unknown-architecture driver contracts locally in
   seconds before spending any student tokens.
2. **Fast hardware-mocker trials (`--mode mock --variant mock_hw`):** Run the student against a
   deterministic hardware mocker (zero real GPU required) to verify reasoning, CLI flags, gap
   detection, and decision contracts rapidly and reproducibly.
3. **Targeted subsystem live-HW trials (`--mode live` with paired variants):** Do not force a full
   sweep when a targeted subsystem test proves the capability (e.g., list the ISA ops required by
   one algorithm and calibrate only the missing 2–3 keys). For every subskill that consumes upstream
   data, test **two** fixture variants:
   - `--variant full`: complete prerequisite data pre-populated so the subskill is tested in isolation.
   - `--variant missing_keys`: 2–3 critical measurements intentionally stripped so the student must
     detect the exact gaps and regenerate only what is missing.
4. **End-to-end integration (`--mode e2e --variant partial_80 --depends-on ... --extra-skill ...`):**
   Only after individual subskills pass, run the end-to-end task with ~80% of prerequisite HW/ISA
   specs pre-calibrated so the student proves it reliably identifies the remaining ~20% gaps and
   executes the full optimization loop end-to-end.

Use `distill.py suite <suite.json> --action init|check-unit|status|report|pareto` to initialize, gate, track, and compute cross-model Cost–Quality Pareto frontiers across all subskills, variants, and students in one place.

Read `runs/<task>/reference/reference.md` all the way through, and look at the reference result itself:
open it, run it, read the important files. The summary is a map, not the result.

## 3. Write down what "as good" means

Write `runs/<task>/acceptance.md`: 4–10 observable things that made the reference good, each one a thing
you can check in a trial. For example: "the game starts with no console errors", "walking to a tent and
pressing E feeds a person and the street count drops", "README says how to run it", "tok/s at C1 is within
5% of the reference". Prefer outcomes over method, and say how each is checked.

Then write `runs/<task>/checks.sh`, which checks as much of that list as a script can. It gets `$WORKSPACE`
and `$OUT`. Put screenshots and logs in `$OUT`, and exit 0 only when every scripted check passes.
For web apps, call `scripts/capture_web.py`. Run it on the reference first:

```
python3 scripts/distill.py check-unit runs/<task> --check-nop --check-reference
python3 scripts/distill.py evidence runs/<task> --reference
```

**Both sanity gates must pass:** `checks.sh` must **fail** on the untouched starting state (`--check-nop`) and **pass** on the reference (`--check-reference`). Optionally emit structured per-criterion results in `$OUT/results.json` (or Harbor `ctrf.json` / `reward.txt`). If either sanity check fails, fix `checks.sh` before judging any trial.

## 4. Read Reference Transcripts, Run Pre-Distill Audits, Extract Scripts, Then Write the Skill

`skill-distill` combines **two mandatory inputs** before authoring any skill:
(A) **deeply reading the actual reference session transcript(s) and scratch scripts**, and
(B) **running the three deterministic analysis mini-skills** (each usable standalone from `../<mini-skill>/` or via `distill.py` actions):

| Mini-Skill | Standalone / `distill.py` Action | What It Checks Before & During Distillation |
| :--- | :--- | :--- |
| `token-audit` | `distill.py audit-tokens` | Context bloat, cached re-read amplification, `--help`/usage loops, verbose dumps (`script_cli` vs `skill_doc` fix routing) |
| `session-skill-eval` | `distill.py audit-scripts` & `distill.py validate-skill` | Script coverage (`UNUSED`/`HIGH_ERROR`), ad-hoc `python -c`/scratch bypasses, error streaks, skill contract/flag/leak gate |
| `memory-kb-audit` | `distill.py audit-kb` | 6-pillar DB health/token-efficiency/Tier-A auto-population audit — or **greenfield databank & schema evaluation** if no DB exists |

Run all three deterministic audits on the reference session **and** deeply inspect the actual transcript(s):

```bash
python3 scripts/distill.py audit-all runs/<task> --reference --for-agent
```

Then build the skill in order:

1. **Deep-read the reference session transcript(s) & scratch artifacts (mandatory — never rely on `audit-all` summaries alone).**
   Deterministic script summaries count tool calls and surface filenames, but they miss the
   *why*, the *methodology*, and the *outer iterative loops*. Actually read the transcript
   (`reference.md` and/or raw `transcript.jsonl` — for long logs `> 300` lines, split into line
   chunks and fan out parallel read-only subagents) **plus the full contents of every scratch
   script and recurring inline probe** to extract:
   - **High-level outer workflow & cadence:** the complete multi-stage loop (e.g., data/representation
     audit → run → deep forensics → root-cause fix → matched verification → periodic generalization /
     anti-special-casing review → periodic performance/roofline optimization pass).
   - **Domain reasoning, user pivots & decision gates:** every user correction, forensic question,
     data/representation check, and architectural invariant (grounded in exact transcript line numbers).
   - **Real computations inside scripts:** exact formulas, repo APIs, parity checks, and diagnostic
     breakdowns inside scratch scripts—not just their headers or filenames.
   - **Modular skill boundaries:** decide whether the workflow is one skill or an **orchestrator +
     focused subskills** (each independently testable and composable).
   - **Record & gate your analysis:** fill out `runs/<task>/reference/workflow_analysis.md`
     (scaffolded by `init`) with every required section and exact transcript line citations (`L<n>`),
     then verify it passes the fail-closed gate (`distill.py check-unit` and `distill.py trial` block
     until it passes):
     ```bash
     python3 scripts/distill.py check-analysis runs/<task>
     ```
2. **Extract & fix deterministic data-mining & analysis scripts first (`skill/scripts/` and repo scripts).**
   Use both the deep transcript reading and `session-skill-eval` (`audit-scripts`) findings:
   whenever the reference (or a student trial) performs repeatable data analysis, representation
   checks, data mining, forensics, measurement, calibration, log parsing, or verification that can
   be scripted, **put it in a deterministic script (`skill/scripts/`) and have the distilled skill
   invoke that script** instead of burning student tokens re-writing ad-hoc probes.
   **Find and fix script bugs instead of bypassing them:** whenever a reference
   or trial hits a defect or missing flag in an existing repo or skill script,
   **fix the script itself** and verify it rather than adding prose workarounds.
3. **Audit or evaluate a memory databank (`memory-kb-audit` / `audit-kb`).**
   - If the repo already has a databank, fix `ERROR` findings, promote Tier B/C
     producer scripts to Tier A default-on WAL upserts (`--no-save` opt-out),
     and ensure skills use compact projected CLI views rather than raw JSON reads.
   - If no databank exists yet, review the **Greenfield Databank Opportunity
     Evaluation** (`worth_creating` + candidate SQLite/FTS5 `CREATE TABLE`
     sketches) to decide whether introducing a lightweight databank will
     eliminate repeated lookups or cross-session amnesia before integrating the
     workflow.
4. **Write `runs/<task>/skill/SKILL.md` around the full workflow + scripts, validate, and confer with the user before starting trials** (it starts from
   `templates/student-skill/SKILL.md`):
   ```bash
   python3 scripts/distill.py validate-skill runs/<task> --max-lines 220
   ```
   Present the generated `SKILL.md` (and any subskills/scripts) to the user and get their
   confirmation on scope and workflow fidelity **before** launching student distillation trials.
   The student is weaker than you, often has a shorter usable context, and
   follows text literally. Write for that reader:

- **Order matters.** Number the steps in the order the reference did the work that mattered (skip its
  dead ends). Each step says what to do, the exact command or file, and what the student should see if it
  worked. Add "if you see X instead, do Y" where the reference hit trouble.
- **Pass on the decisions, with reasons.** These are the choices the reference made that shaped the result:
  structure, libraries and versions, file layout, the mechanics or numbers that matter. Give the reason in
  one clause, so the student can adapt when its situation is slightly different.
- **List the traps.** Every dead end the reference hit, and every one you see the student hit, becomes a
  "don't do X, because Y" line.
- **Verification goes in the skill.** End with the exact checks the student must run before it says it is
  done, and what passing looks like. Open models often stop early or report success without checking.
- **Harness notes.** Add what this harness and model get wrong: long-running servers that block the tool
  call (start them in the background, kill them after), tools the model misuses, output it truncates.
- **Scripts beat prose.** If the student keeps fumbling a mechanical step (a build command, a check, a
  data conversion), write a script into `skill/scripts/` and tell the student to run it.
- **Do not hand over the answer.** The skill must not contain the reference's finished output, or a script
  that writes it. Short snippets (≤ ~40 lines) are fine for the few parts the student cannot get right
  otherwise; say in the ledger note why each one was needed. The point is a skill that makes the student
  able to do the task, not an installer.
- **Keep SKILL.md short**: under ~250 lines. Move long reference material to `skill/references/*.md` and
  link it from the step that needs it.

## 5. Run the student (Modified: `-k 1` Pilot + Unified Mini-Skill Audits → `-k 3` Confirm)

```bash
# Optional Step 5.0: Run a no-skill baseline arm to measure true skill A/B lift (Δ pass rate, score, tokens, cost)
python3 scripts/distill.py trial runs/<task> --no-skill -k 3

# Step 5a: Single-session pilot + unified token, script-bypass, and memory-kb audit (saves 3x quota!)
python3 scripts/distill.py validate-skill runs/<task> --max-lines 220
python3 scripts/distill.py trial runs/<task> -k 1
python3 scripts/distill.py wait runs/<task> --timeout 540
python3 scripts/distill.py evidence runs/<task>                       # auto-writes trace.atif.json, verifier, budget, and all 3 audits
python3 scripts/distill.py audit-all runs/<task> --for-agent          # or run audit-tokens / audit-scripts / audit-kb individually

# Step 5b: Once -k 1 passes cleanly with CLEAN audit findings, confirm with k=3 trials
python3 scripts/distill.py trial runs/<task> -k 3
python3 scripts/distill.py status runs/<task>            # tmux attach -t distill-<task> to watch
python3 scripts/distill.py wait runs/<task> --timeout 540
```

Each trial gets a fresh copy of the starting state, a frozen copy of the skill in `.skill/<name>/`, and the
original prompt plus one line pointing at the skill. Nothing else.

**Single-session pilot & unified mini-skill analysis gate:** Never burn 3 trials (`-k 3`) on an untested
skill draft or noisy tool! Run **`-k 1`** first, then run `distill.py audit-all runs/<task> --for-agent`
(or inspect `evidence/token_audit.md`, `evidence/script_audit.md`, and `evidence/memory_kb_audit.md`)
for fast token/friction triage alongside `evidence/trace.md` (unlike reference distillation in Step 4,
where deep transcript reading is mandatory, pilot token triage uses clipped findings first):
- **`token-audit` (`audit-tokens`):** detects universal waste signals (`TOOL_SOURCE_READ_BEFORE_USE`,
  `TOOL_USAGE_UNCLEAR`, `TOOL_OUTPUT_TOO_VERBOSE`, `OUTPUT_REPARSED_BY_AGENT`, `EARLY_CONTEXT_BLOAT`,
  `UNBATCHED_READ_STREAK`, `REDUNDANT_CALL`, `HIGH_ERROR_RATE`, `HIGH_CONTEXT_PER_CMD`), ranks them by
  estimated wasted tokens/USD, and routes each fix to `script_cli`, `skill_doc`, or `harness_env`.
- **`session-skill-eval` (`audit-scripts` / `validate-skill`):** flags `UNUSED` or `HIGH_ERROR`
  documented scripts, repeated inline `python -c` / scratch-file bypasses, error streaks, and broken
  skill contracts or leaked paths.
- **`memory-kb-audit` (`audit-kb`):** checks existing databank health, Tier-A auto-population, and raw
  JSON bypasses — or evaluates greenfield databank/schema possibilities when no DB exists yet.

Fix the top 1–2 findings, re-validate with `distill.py validate-skill runs/<task>`, and re-verify on
`-k 1` before scaling up to **`-k 3`** for statistical confirmation. Only a **`3/3` confirmation
iteration** counts as final `match` pass! Keep working while trials run (prepare the next checks, re-read the
reference); check back every few minutes. Don't sit idle, and don't stop trials early unless they are clearly
stuck (same error repeating for 10+ minutes); if you do, say so in the verdict.

## 6. Judge each trial

```
python3 scripts/distill.py evidence runs/<task>
```

For each trial, read `evidence/trace.md` (what the student did), `evidence/checks.log`, `evidence/script_edits.patch` (if present), and the screenshots,
and open the result yourself when the checks can't capture it. Compare it item by item with `acceptance.md`
and with the reference. Then find the **first divergence**: the earliest point where the student's path went
wrong in a way that explains the gap. Fixing a later symptom usually fails.

### Mandatory Gate: Evaluate Student Script Edits (`script_edits.patch`)

Students are permitted to fix real bugs or gaps in repo/skill scripts during a trial, so **the distill teacher must explicitly inspect and evaluate every student script edit** before advancing to the next iteration. `distill.py evidence` and `distill.py audit-all` automatically detect tracked/added edits under `scripts/`, `tools/`, `bin/`, `loop/`, and `.agents/skills/` into `evidence/script_edits.json` + `evidence/script_edits.patch` and flag `SCRIPT_EDITS=N -> TEACHER REVIEW REQUIRED`.

For every trial with `SCRIPT_EDITS > 0`, read `evidence/script_edits.patch` and decide:
- **`upstream`**: genuine bug fix or clean generic improvement → port into the repo/skill script, add/run unit tests, commit, and update `base_ref` before the next iteration.
- **`redesign`**: real script gap or missing safeguard, but the student's patch is narrow/hacky → design and implement the clean generic fix upstream, unit-test, and commit.
- **`reject`**: unsafe, task-overfit, or check/benchmark-weakening workaround → do **not** upstream; fix the root skill/CLI gap that drove the student to attempt it.
- **`no_change`**: harmless transient experiment not needed upstream.

`distill.py verdict` **fails closed** if `evidence/script_edits.json` reports edits and `--script-fix-eval` is omitted:

```
python3 scripts/distill.py verdict runs/<task> --iter N --trial K \
  --verdict match|close|miss|broken --score 0-10 \
  --divergence "step 4: started vite in the foreground, tool call hung for 20 min" \
  --note "what it got right / wrong" --fix "what you will change" \
  [--script-fix-eval upstream|redesign|reject|no_change --script-fix-note "rationale"]
```

To eliminate teacher confirmation bias on high-stakes iterations, use decomposed criteria (`acceptance.json` + `--criteria`) and an independent blind A/B judge (`distill.py blind-pack` → separate read-only judge subagent → `distill.py blind-resolve --record`). See [references/benchmarking-patterns.md](./references/benchmarking-patterns.md).

`match` means you would show this to the user as equal to the reference. Be strict: if you'd hesitate, it's `close`.

How to judge well (learned on real runs):

- **Judge craft at full resolution, side by side.** Feature parity is not "as good". In the pilot, all
  three trials had every feature and matched at thumbnail size; I scored them 8.5–9 and the user rejected
  them at once ("not even close in quality"). Up close the student worlds were sparse and plain. Capture both at
  2× scale, look at the same region of each, and list concrete craft gaps (detail per object, density,
  typography, motion) before you score.
- **The student often cannot see.** Give it a number it can check for each visual property you care about.
  In the pilot, "share of screen cells with visible detail" separated the reference (56%) from rejected
  trials (33–40%); the student skill got a script that prints it with a map of the empty regions.
- **The student's final message is not evidence.** Students routinely say "verified, all tests pass".
  Run the result yourself: the checks, then drive it by hand the way a user would (walk up, press the key,
  click the button) and look at the frame.
- **Probe the state, not only the first screen.** If the task has a core loop, check it at three points:
  start, middle and end. For apps with saved state, build a mid-way and a finished state with the student's own
  code, inject it before the page's scripts run (Playwright `add_init_script`; setting it and reloading
  fails because many pages save over it on unload), and check the UI and world show it.
- **When a check fails, suspect the check first.** Rerun it on the reference. In the pilot, three of four
  "failures" were probe bugs: a guessed storage key, Escape opening a pause menu, a dismiss click that missed.
- Compare like with like: whatever you do to a trial (live drive, injected state), do to the reference
  too, and put both in the report.

## 7. Fix the skill, then run again

Choose the fix from the kind of failure:

| what happened | fix |
|---|---|
| skipped or never read a step | move it earlier, make it shorter, add a "stop and check" gate |
| misread a step | rewrite it concretely; add an example of the expected result |
| harness/tool misuse or broken script (blocking server, wrong flags, buggy profiler/probe) | inspect any `evidence/script_edits.patch` first; evaluate (`upstream`/`redesign`/`reject`), fix the underlying script cleanly with unit tests (or add a deterministic helper in `skill/scripts/`) instead of bypassing it with prose workarounds; document the exact invocation |
| repeated ad-hoc data mining, parsing, or measurement across trials | extract it into a verified `skill/scripts/` script so the student invokes it instead of burning tokens re-implementing it |
| could not do a hard part even when told what to do | give a short snippet, or a script in `skill/scripts/` |
| declared done without checking, or stopped early | make the verification step mandatory, with the exact command and the expected output |
| lost the thread in a long run (context) | cut prose; split into `references/` files read only at the step that needs them |
| the trial's environment was broken | fix `--setup` or `checks.sh`, not the skill; rerun and don't count the trial |

Make the changes for the failures you saw, in one edit, and say what each change targets in the verdict's
`--fix`. If the next iteration scores worse, revert the change that caused it rather than piling more on top.
Then start the next iteration (step 5).

**When to stop looping:**
- all 3 trials of an iteration are `match` → go to step 8;
- 8 iterations, or 3 in a row with no improvement in the best score → stop, go to step 8 anyway, and tell
  the user what the student still cannot do and what you tried. That is a useful result too.

## 8. The user decides

```
python3 scripts/distill.py report runs/<task>   # report.html: reference vs trials, ledger, the skill
```

Show the user the report (publish it as a private page if your environment can, otherwise open the file)
and point them at the best trial's workspace so they can run it themselves. Ask: is this session as good as
the reference? Record the answer:

```
python3 scripts/distill.py accept runs/<task> --iter N --decision pass|fail --note "<their words>"
```

On `fail`, the user's note is the most important evidence you have. Add it to `acceptance.md` and go back to
step 7. On `pass`, the skill is copied to `runs/<task>/final/<name>/` and `conversations/<task>/` (containing
`reproducer.json`, `prompt.md`, `acceptance.md`, `checks.sh`, `reference.md`, `transcript.jsonl`, and `rerun.sh`)
is automatically recorded inside the skill so future distillation attempts can reproduce the exact starting state.
You can also archive conversations, expand an already-distilled skill with additional real-world OOD traces, benchmark skill triggering, or export Harbor task packages at any time (details in [references/benchmarking-patterns.md](./references/benchmarking-patterns.md)):

```bash
python3 scripts/distill.py record runs/<task> --dest <skill_dir> --conversation-id <id> --start-line <line>
python3 scripts/distill.py add-conversation --skill <skill_dir> --task-id <ood-case> --prompt prompt.md --base <repo>@<ref> --reference session.jsonl --checks checks.sh
python3 scripts/distill.py conversations-suite <skill_dir> --out suite_ood.json
python3 scripts/distill.py eval-triggers runs/<task> --cases triggers.jsonl --skills-dir skills/
python3 scripts/distill.py export-harbor --skill <skill_dir> --out harbor_dataset/ --include-skill
```

`distill.py trial` automatically excludes `conversations/` when copying the skill into student trial workspaces
so student runs never see the archived reference transcript.

## 9. Deliver

Before handing over, add a short "Tested with" line at the end of the final SKILL.md (harness, model,
iterations, how many of the last trials matched), then check the skill contains no secrets, private
hostnames, or personal data copied from the reference. Install it where the student harness looks for skills,
if the user wants that:

| harness | user skills folder |
|---|---|
| command-code | `~/.agents/skills/<name>/` or `--skill <dir>` |
| omp | `~/.omp/agent/skills/<name>/` |
| pi | `~/.pi/agent/skills/<name>/` or `--skill <dir>` |
| Claude Code | `~/.claude/skills/<name>/` |
| Codex | `~/.agents/skills/<name>/` |

Report: the skill's path, the pass rate per iteration (from `distill.py ledger`), what changed between versions
and why, and anything the student still does worse than the reference.

Directly below the reached-goal / pass-rate summary, **always include the Tokens & Cost table** (generated automatically by `distill.py evidence` / `distill.py ledger` / `distill.py report` via `scripts/session_costs.py`, which supports `claude`, `codex`, `antigravity`, and `command-code` with transparent API pricing and optional `SKILL_DISTILL_PRICING_JSON` overrides).
