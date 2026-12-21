# Benchmarking, Generalization & Harbor Patterns in `skill-distill`

Reference guide for the benchmarking, OOD multi-trace, blind judging, matrix Pareto, ATIF, and Harbor-export commands built into `scripts/distill.py`.

---

## 1. Dual Sanity Gate (`nop` + `oracle`)

Before trusting any student score, verify `checks.sh` fails on the untouched starting state (`nop`) and passes on the reference (`oracle`):

```bash
python3 scripts/distill.py check-unit runs/<task> --check-nop --check-reference --validate-skill
```

## 2. Baseline (`--no-skill`) vs. Candidate A/B Lift

Measure true skill lift (Δ pass rate, Δ `pass^k`, Δ score, Δ tokens, Δ cost, Δ wall time) by running a baseline arm without `.skill/` or `SKILL_POINTER`:

```bash
python3 scripts/distill.py trial runs/<task> --no-skill -k 3
python3 scripts/distill.py evidence runs/<task> --iter 0
# Then run candidate iterations (iter 1+) and view the A/B lift table:
python3 scripts/distill.py ledger runs/<task>
python3 scripts/distill.py report runs/<task>
```

## 3. Structured Verifiers, Efficiency Budgets & Reliability Stats

- `checks.sh` can optionally write `$OUT/results.json` (`{"reward": 0.0..1.0, "criteria": [{"id": "c1", "name": "...", "passed": true, "detail": "..."}], "metrics": {...}}`), Harbor `$OUT/ctrf.json`, or `$OUT/reward.txt`.
- Configure efficiency gates on `init`: `--max-tokens <N> --max-cost-usd <F> --max-wall-s <S>`.
- `ledger` and `report.html` automatically compute `pass@1`, `pass@k`, `pass^k`, score `mean±sd`, and `p50`/`p95` tokens, cost, and wall time.

## 4. Real-World OOD Generalization via Multi-Conversation Suites

Resolve out-of-distribution (OOD) generalization by attaching additional real-world traces directly to an already-distilled skill, then running a unified multi-conversation suite:

```bash
# Attach a new real-world conversation to an already-distilled skill
python3 scripts/distill.py add-conversation \
  --skill <skill_dir> --task-id <new-case> --role ood \
  --prompt prompt.md --base <repo>@<commit> \
  --reference session.jsonl --checks checks.sh --acceptance acceptance.md

# Inspect all archived conversations and generate a runnable multi-trace suite
python3 scripts/distill.py list-conversations <skill_dir>
python3 scripts/distill.py conversations-suite <skill_dir> \
  --out suite_ood.json --students omp:model-a --students codex:model-b
```

## 5. Skill Trigger / Routing Evaluation

Benchmark whether `SKILL.md`'s YAML `description` activates on positive/paraphrased prompts and stays silent on negatives or sibling skills:

```bash
python3 scripts/distill.py eval-triggers runs/<task> \
  --cases triggers.jsonl --skills-dir skills/ --min-f1 0.85 --max-fpr 0.10
```

Supports `--mode lexical` (fast offline) and `--mode runner --runner-cmd "<cmd>"` (live harness routing).

## 6. Decomposed Rubrics & Independent Blind Judge

Define `runs/<task>/acceptance.json` (or bullet items in `acceptance.md`), generate anonymized A/B packets (`blind_key.json` kept separate from the judge), and resolve independent judgements:

```bash
python3 scripts/distill.py blind-pack runs/<task> --iter N --against reference
# Hand runs/<task>/iters/NN/blind_eval/blind_*.md to an independent judge subagent
python3 scripts/distill.py blind-resolve runs/<task> --iter N \
  --judgements judgements.json --record
```

## 7. Cross-Model Matrix, Cost–Quality Pareto Frontier, ATIF & Harbor Export

- **Cross-model matrix & Pareto:** list `"students": ["adapter:model-a", ...]` in `suite.json`, then run:
  ```bash
  python3 scripts/distill.py suite suite.json --action report
  python3 scripts/distill.py suite suite.json --action pareto --json
  ```
- **ATIF canonical trajectories:** `extract_session.py --atif trace.atif.json` (also emitted automatically during `evidence` and `record`) normalizes `claude`, `codex`, `codex-exec`, `command-code`, `omp`, `antigravity`, and `opencode` into Harbor-compatible `ATIF-v1.6` JSON readable by all audit mini-skills.
- **Harbor task export:** export a single run/conversation or batch-export every archived conversation of a skill into Harbor task packages (`task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/test.sh`, `solution/solve.sh`):
  ```bash
  python3 scripts/distill.py export-harbor --skill <skill_dir> --out harbor_dataset/ --include-skill
  ```
