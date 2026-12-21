# skill-distill

A frontier model did a task well. Can an open-weight model do the same task, given the right instructions?

`skill-distill` is a skill for Claude Code or Codex (the **teacher**). You call it at the end of a good
session and name a **student**: an agent harness plus a model, for example omp with DeepSeek-V4.1-Flash.
The teacher then loops:

1. reads the session and writes a skill for the student;
2. starts the student in tmux, on a fresh copy of the starting state, with the original prompt and the skill;
3. compares what the student produced with what the reference produced;
4. finds the first place the student went wrong and fixes the skill there;
5. runs again, three trials per version, until the student matches the reference.

You make the final call: the teacher shows you the reference and the student's best results side by side,
and the skill counts as done only when you accept it.

The result is two things: the reusable **operator skill** in this repo, and a **produced skill** for one task,
one model and one harness.

## Install

Each skill under `skills/` is **self-contained** with its own `SKILL.md`, `scripts/`, `references/` (where applicable), and `tests/`. Install the orchestrator and any/all standalone analysis mini-skills:

```bash
git clone https://github.com/F-Stuckmann/skill-distill
for s in skill-distill token-audit session-skill-eval memory-kb-audit; do
  ln -s "$PWD/skill-distill/skills/$s" ~/.claude/skills/$s    # Claude Code
  ln -s "$PWD/skill-distill/skills/$s" ~/.agents/skills/$s    # Codex / Antigravity
done
```

Requirements: `tmux`, `git`, Python 3.10+, and the student harness installed and pointed at its model.
For web results, `pip install playwright pillow && playwright install chromium`.

## Use

At the end of a session that went well:

> distill this session into a skill for omp with deepseek-v4.1-flash on my local server

The teacher follows [`skills/skill-distill/SKILL.md`](skills/skill-distill/SKILL.md). You can watch the
students work with `tmux attach -t distill-<task>`.

## What's in it

| path | what |
|---|---|
| `skills/skill-distill/` | Orchestrator teacher-loop skill (`SKILL.md`, `adapters/`, `templates/`, `scripts/distill.py`, `tests/`) |
| `skills/token-audit/` | Standalone mini-skill for token spend, context amplification, and tool-friction audit (`scripts/token_audit.py`, `tests/`) |
| `skills/session-skill-eval/` | Standalone mini-skill for script coverage, ad-hoc bypass detection, skill contract validation, and trigger/routing evaluation (`scripts/audit_session.py`, `scripts/validate_skill.py`, `scripts/eval_triggers.py`, `references/`, `tests/`) |
| `skills/memory-kb-audit/` | Standalone mini-skill for 6-pillar memory databank audit, Tier-A auto-population, and greenfield schema evaluation (`scripts/audit_memory_kb.py`, `references/`, `tests/`) |
| `skills/skill-distill/scripts/distill.py` | Run bookkeeping & benchmarking CLI: `init`, `check-unit` (`--check-nop`), `suite` (matrix + `report`/`pareto`), `trial` (`--no-skill` baseline), `status`, `wait`, `evidence` (ATIF + verifier + budgets), `audit-tokens`, `audit-scripts`, `audit-kb`, `validate-skill`, `eval-triggers`, `audit-all`, `blind-pack`, `blind-resolve`, `verdict`, `ledger` (`pass@k`/`pass^k` + A/B lift), `report`, `record`, `add-conversation`, `list-conversations`, `conversations-suite`, `export-harbor`, `accept` |
| `skills/skill-distill/scripts/extract_session.py` | Claude Code / Codex / Antigravity / Command Code / omp / OpenCode / ATIF session log → readable reference & canonical `ATIF-v1.6` JSON |
| `skills/skill-distill/scripts/session_costs.py` | Multi-harness API token & cost accounting (`claude`, `codex`, `antigravity`, `command-code`, `opencode`, `atif`) |
| `skills/skill-distill/scripts/capture_web.py` | Serve a web app, drive it in headless Chromium, save screenshots and errors |

### Running Self-Contained Tests

Every skill can be unit-tested independently, or all together from the repo root:

```bash
python3 -m unittest discover -s skills/token-audit/tests -p 'test_*.py'
python3 -m unittest discover -s skills/session-skill-eval/tests -p 'test_*.py'
python3 -m unittest discover -s skills/memory-kb-audit/tests -p 'test_*.py'
python3 -m unittest discover -s skills/skill-distill/tests -p 'test_*.py'
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Rules the teacher follows

- The student gets the reference's prompt verbatim, a clean starting state, and the skill. Nothing else:
  the student harness's own global context files and skills are turned off where the harness allows it.
- The skill may not contain the reference's finished output or a script that writes it. It teaches the
  steps, decisions, traps and checks; short snippets only where the student can't get a part right otherwise.
- Three trials per skill version. One lucky run proves nothing.
- Checks are tested on the reference first. A check that fails on the reference is a broken check.
- Raw session logs stay in `runs/`, which is git-ignored: they contain your machine's paths and context.

## Adapters

| harness | status |
|---|---|
| Command Code (`command-code`) | tested with `deepseek/deepseek-v4.1-flash` (default model when passed as `--student command-code` or `--student command-code:deepseek/deepseek-v4.1-flash`); full NDJSON parser, ATIF export, token audit, and cost accounting |
| omp (oh-my-pi) | tested |
| Codex CLI | tested as the teacher; as a student needs a provider in `STUDENT_ARGS` |
| Claude Code | written; open models need `ANTHROPIC_BASE_URL` to an Anthropic-compatible server |
| pi | written, untested |
| opencode | written; JSON log parser & ATIF export supported in `extract_session.py` and `session_costs.py` |

## License

MIT
