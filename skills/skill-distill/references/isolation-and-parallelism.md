# Isolation, Parallelism & Exclusive Hardware Locking in `skill-distill`

Guide for running multi-trial and multi-run distillation safely in parallel without workspace contamination, `/tmp` collisions, or shared-hardware interference.

---

## 1. Per-Trial Workspace Isolation & Fail-Closed Escape Audit

Every trial created by `distill.py trial` runs in an isolated git clone with:
- **Stripped `skill-distill/` directory:** `make_workspace` removes `skill-distill/` from cloned workspaces so students cannot search harness internals for hints.
- **Non-`/tmp` per-trial directories:** `tK/work` (`TMPDIR`/`TEMP`/`TMP`/`SKILL_DISTILL_WORK_DIR`), `tK/work/sys_tmp`, `tK/cache`, and `tK/state`.
- **Mount-namespace sealing (`unshare -r -m`):** When supported (native Linux, or WSL2 when a host exec socket is active at `SKILL_DISTILL_EXEC_SOCK`), `launch_isolated.sh` bind-mounts `tK/work/sys_tmp` over `/tmp`, mounts read-only 1 MiB `tmpfs` over sibling trials, sibling runs, `reference/`, `skill/`, and configured host-repo subdirs (`--mask-dir`), and bind-mounts `/dev/null` over `checks.sh`, `run.json`, `acceptance.*`, and `ledger.jsonl`.
- **Recorded mode:** `tK/work/isolation_mode` records `isolated` vs `fallback`.
- **Fail-closed post-hoc audit (`evidence/isolation_audit.json`):** `distill.py evidence` scans both `trace.md` and unclipped raw `trace/session.jsonl` for reads of harness files, sibling trials, or host-repo paths. `distill.py verdict` and `distill.py blind-resolve --record` **block** `match` or `close` on any violation (`record as broken` or `miss`).

---

## 2. Parallel Execution & Global Cross-Run Concurrency

- **Within one run:** pass `--max-parallel N` (or `--serial` for sequential execution). `distill.py trial` slices available CPUs with `taskset -c` and caps `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MAKEFLAGS`.
- **Across a multi-run suite:** use a global concurrency cap so separate runs never overlap CPU slices or exhaust host RAM/API quotas:

```bash
python3 scripts/distill.py suite suite.json --action sync --ref HEAD --sync-skills
python3 scripts/distill.py suite suite.json --action run --max-parallel 6 -k 3 --sync-skills
python3 scripts/distill.py suite suite.json --action ps --stall-min 8
python3 scripts/distill.py suite suite.json --action stop --only <run_id> --cleanup
```

- **Live monitoring & stall detection:** Use `distill.py status <run> --watch --stall-min 8` or `suite --action ps` instead of ad-hoc polling loops. Both surface elapsed time, `stdout.log` idle time, `[THINKING_STALL]` warnings (growing `thinking_delta` trace while stdout is idle), `dead/orphan` killed processes, `exit 8 [TURN_CAP]`, and `exit 124 [TIMEOUT]`.

---

## 3. Exclusive Shared Hardware (`scripts/resource_lock.py`) & Wait Credit

When parallel student trials share a single physical accelerator, board, or benchmark rig, **never benchmark concurrently** — serialize access to the shared hardware while letting agents edit/compile/reason in parallel:

```bash
# Wrap any exclusive hardware command inside a trial or check script
python3 scripts/resource_lock.py --resource gpu0 --tool bench --cooldown 2.0 -- python3 my_bench.py

# Inspect live queue / owner or audit zero overlaps + top-N longest leases after a round
python3 scripts/resource_lock.py --status --resource gpu0
python3 scripts/resource_lock.py --verify-log --resource gpu0 --since <epoch> --top 5
```

- `resource_lock.py` uses `fcntl.flock` + a live-PID FIFO `.ticket` queue, supports nested re-entrancy via `SKILL_DISTILL_LOCK_TOKEN`, and logs wait + cooldown seconds into `SKILL_DISTILL_WAIT_LOG` (`tK/work/resource_wait.jsonl`).
- `distill.py trial`'s timeout supervisor automatically extends the trial deadline by up to `--max-wait-credit-s` (default `1200s`), and `distill.py evidence` computes `active_wall_seconds = max(0, wall_seconds - resource_wait_seconds)` for budget checks and `ledger` stats.
- **Always inspect `--verify-log --top 5`** after a parallel wave: abnormally long `held_s` leases catch lock-ordering deadlocks immediately even when overlap count is zero.

---

## 4. Safe `checks.sh` Rules for Parallel & Live-Hardware Suites

1. **Write only to `$OUT` or `$TMPDIR`, never hardcoded `/tmp/<file>`:** `distill.py check-unit --strict-checks-tmp` flags hardcoded `/tmp/` writes that collide across concurrent `evidence` runs.
2. **Inherit `run.json["env"]` automatically:** `distill.py evidence` and `check-unit` merge `run.json["env"]` (e.g., virtualenv `PATH`) into `checks.sh` automatically.
3. **Dynamic live-hardware baselines:** On thermally/DVFS-sensitive hardware, measure the live ceiling during verification instead of hardcoding static microsecond thresholds that fail the reference on a warm machine.
4. **Avoid brittle raw-substring checks:** Strip comments before scanning source files (so a comment mentioning a forbidden symbol does not fail a clean solution), and accept equivalent domain phrasing in report regexes.
