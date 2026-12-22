#!/usr/bin/env python3
"""skill-distill run manager: the deterministic half of the teacher/student loop.

The teacher (the agent following SKILL.md) decides what goes in the skill and judges results.
This script does the bookkeeping that must not drift between iterations:

  init               create a run: reference summary, frozen prompt, starting state, student skill (optional --mode/--variant/--seed-skill/--max-parallel/--max-wait-credit-s/--mask-dir/--script-edit-dir/--forbid/--max-tokens/--max-cost-usd/--max-wall-s)
  check-unit         verify local unit tests, prerequisite subskill gates, checks.sh /tmp lint, nop base check, and optional reference checks
  suite              manage a multi-subskill/variant/student-matrix distillation suite JSON (init, check-unit, status, compare, sync, ps, run, stop, report, pareto)
  sync               safely update run.json base.ref, re-copy seeded SKILL.md, checks.sh, timeout_min, or max_parallel
  trial              freeze the current skill as iteration N and start K isolated student sessions in tmux (supports --arm baseline|candidate / --no-skill / --max-parallel / --sync-skill)
  status             show live trial state, elapsed/idle time, thinking-stall warnings, and isolation mode (--watch / --json)
  stop               cleanly terminate running trial(s) (process group + tmux window) and optionally clean up
  wait               block until an iteration's trials exit (detects dead/orphan runners and timeouts)
  diagnose           cluster failure decision timelines, first errors, checks tails, and audit flags across trials
  evidence           collect what each trial produced: trace summary, ATIF trajectory, isolation & script-edit audits, structured verifier, budget gate, token/script/KB audits, files, diff, checks.sh output (inheriting run.json env)
  audit-tokens       run token-audit mini-skill (trial or standalone --trace) for token waste & tool-friction routing
  audit-scripts      run session-skill-eval mini-skill (trial or standalone --session-log) for script coverage & bypasses
  audit-kb           run memory-kb-audit mini-skill (trial or standalone --repo) for DB health or greenfield schema eval
  validate-skill     run session-skill-eval contract validator (frontmatter, links, CLI flags, leak hygiene) on a skill
  eval-triggers      run session-skill-eval trigger/routing benchmark on a skill's YAML description
  audit-all          run all three analysis mini-skills (tokens + scripts + memory-kb) in one command
  blind-pack         generate anonymized A/B judge packets (trial vs reference or prev iter) with separate blind_key.json
  blind-resolve      unblind independent judge outputs, record verdicts, and check judge-vs-human agreement
  verdict            record the teacher's or judge's judgement (optional decomposed --criteria) in the ledger
  ledger             print the ledger, pass@k/pass^k reliability stats, baseline lift, and Tokens & Cost table
  report             write report.html: reference vs trials, reliability/lift/audit tables, ledger, the skill
  record             archive a run's conversation & reproducer state into <skill>/conversations/<task>/
  add-conversation   add a new real-world OOD/regression conversation directly to an already-distilled skill
  list-conversations list all archived real-world conversations attached to a skill
  conversations-suite build a runnable suite.json across all real-world conversations attached to a skill
  export-harbor      export a run, archived conversation, or entire skill conversations/ set to Harbor task package(s)
  accept             record the user's decision and copy the accepted skill to final/

Run layout (RUN is any directory, e.g. runs/<task>):
  run.json          settings          prompt.md        the original task prompt, verbatim
  reference/        reference.md, reference.json, evidence/
  skill/            the student skill being edited (SKILL.md + scripts/ ...)
  checks.sh         optional task checks; gets WORKSPACE, OUT; exit 0 = pass
  iters/NN/skill/   frozen copy of the skill used for iteration NN
  iters/NN/tK/      workspace/, trace/, prompt.md, run.sh, exit_code, evidence/, verdict.json
  ledger.jsonl      one line per verdict, and the user's final decision
"""
import argparse, base64, datetime as dt, html, importlib.util, json, os, pwd, re, shlex, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_stats  # noqa: E402
import blind_judge  # noqa: E402
import harbor_export  # noqa: E402
import session_costs  # noqa: E402

TOKEN_AUDIT_SCRIPT = SKILLS_ROOT / "token-audit" / "scripts" / "token_audit.py"
SESSION_AUDIT_SCRIPT = SKILLS_ROOT / "session-skill-eval" / "scripts" / "audit_session.py"
VALIDATE_SKILL_SCRIPT = SKILLS_ROOT / "session-skill-eval" / "scripts" / "validate_skill.py"
EVAL_TRIGGERS_SCRIPT = SKILLS_ROOT / "session-skill-eval" / "scripts" / "eval_triggers.py"
MEMORY_KB_AUDIT_SCRIPT = SKILLS_ROOT / "memory-kb-audit" / "scripts" / "audit_memory_kb.py"

_MOD_CACHE = {}


def _load_mini_skill(name: str, path: Path):
    if name in _MOD_CACHE:
        return _MOD_CACHE[name]
    if not path.is_file():
        raise SystemExit(f"mini-skill script not found: {path}")
    spec = importlib.util.spec_from_file_location(f"_distill_mini_{name}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load mini-skill script: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MOD_CACHE[name] = mod
    return mod


token_audit = _load_mini_skill("token_audit", TOKEN_AUDIT_SCRIPT)

ADAPTERS = HERE.parent / "adapters"
DEFAULT_ADAPTER_MODELS = {
    "command-code": "deepseek/deepseek-v4.1-flash",
}
TEMPLATE = HERE.parent / "templates" / "student-skill" / "SKILL.md"
EXTRACT = HERE / "extract_session.py"
SKILL_POINTER = ("\n\n---\nA skill for this task is at `.skill/{name}/SKILL.md` in this folder. "
                 "Read all of it before you start, and follow it.\n")


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sh(cmd, **kw):
    kw.setdefault("timeout", 600)
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def load(run):
    return json.loads((Path(run) / "run.json").read_text())


def save(run, cfg):
    (Path(run) / "run.json").write_text(json.dumps(cfg, indent=2))


def iter_dir(run, n):
    return Path(run) / "iters" / f"{n:02d}"


def all_iters(run):
    d = Path(run) / "iters"
    return sorted(int(p.name) for p in d.iterdir() if p.is_dir() and p.name.isdigit()) if d.exists() else []


def last_iter(run):
    ns = all_iters(run)
    return max(ns) if ns else None


def resolve_iter(run, explicit_iter):
    if explicit_iter is not None:
        return int(explicit_iter)
    return last_iter(run)


def iter_arm(run, n):
    mp = iter_dir(run, n) / "meta.json"
    if mp.is_file():
        try:
            return json.loads(mp.read_text()).get("arm", "candidate")
        except Exception:
            pass
    return "baseline" if n == 0 and not (iter_dir(run, n) / "skill" / "SKILL.md").is_file() else "candidate"


def make_workspace(cfg, dest):
    """Copy the starting state into dest. base = git repo + ref, or 'empty'."""
    dest = Path(dest)
    base = cfg["base"]
    if base["kind"] == "empty":
        dest.mkdir(parents=True)
        sh(["git", "init", "-q"], cwd=dest)
        sh(["git", "-c", "user.name=skill-distill", "-c", "user.email=skill-distill@localhost",
            "commit", "-q", "--allow-empty", "-m", "start"], cwd=dest)
    else:
        r = sh(["git", "clone", "-q", "--no-hardlinks", base["path"], str(dest)])
        if r.returncode:
            raise SystemExit(f"clone failed: {r.stderr}")
        r = sh(["git", "checkout", "-q", base["ref"]], cwd=dest)
        if r.returncode:
            raise SystemExit(f"checkout {base['ref']} failed: {r.stderr}")
        sh(["git", "remote", "remove", "origin"], cwd=dest)
        # Strip embedded skill-distill submodule/folder unless explicitly kept so students cannot probe it
        sd_dir = dest / "skill-distill"
        if sd_dir.exists() and not cfg.get("keep_skill_distill"):
            if sd_dir.is_symlink() or sd_dir.is_file():
                sd_dir.unlink()
            else:
                shutil.rmtree(sd_dir, ignore_errors=True)
            with open(dest / ".git" / "info" / "exclude", "a") as f:
                f.write("\nskill-distill/\n")
    if cfg.get("setup"):
        r = sh(cfg["setup"], cwd=dest, timeout=1800)
        if r.returncode:
            raise SystemExit(f"setup failed in {dest}:\n{r.stdout}\n{r.stderr}")


WORKFLOW_ANALYSIS_SECTIONS: tuple[str, ...] = (
    "Outer Iterative Workflow & Cadence",
    "Why & How Problem-Solving Principles",
    "Line-Numbered Transcript Evidence",
    "Scratch Scripts & Inline Probes Analyzed",
    "Skill / Subskill Decomposition",
)

WORKFLOW_ANALYSIS_TEMPLATE = """# Reference Workflow & Transcript Analysis

Fill every section below by reading the actual reference transcript (`reference.md` / raw `transcript.jsonl`,
chunked via parallel read-only subagents when long) and inspecting the full bodies of scratch scripts and
recurring inline probes. `distill.py check-unit` and `distill.py trial` fail closed while any `TODO:` remains
or when transcript line citations (`L<n>`) are missing.

## Outer Iterative Workflow & Cadence

- TODO: Document the full end-to-end outer loop, decision gates, and periodic review/optimization cadences.

## Why & How Problem-Solving Principles

- TODO: Document WHY each major step exists, HOW problems are diagnosed/falsified/solved, and which methodological errors are prevented.

## Line-Numbered Transcript Evidence

- TODO: Cite key user turns, forensic pivots, and methodological invariants with exact line numbers (e.g. `L120`, `L450-L510`).

## Scratch Scripts & Inline Probes Analyzed

- TODO: List the scratch scripts and recurring inline probes whose full bodies were inspected (or state `none` with transcript line citations if none existed).

## Skill / Subskill Decomposition

- TODO: Justify whether this workflow is one skill or an orchestrator + modular subskills, and list each skill's scope and verification boundary.
"""

_LINE_CITE_RE = re.compile(r"\bL\d+(?:\s*[-–]\s*L?\d+)?\b")
_TODO_RE = re.compile(r"\bTODO\s*:")


def validate_workflow_analysis(path: Path) -> tuple[bool, list[str]]:
    """Deterministically verify that reference/workflow_analysis.md was genuinely completed."""
    errors: list[str] = []
    if not path.is_file():
        return False, [f"missing workflow analysis file: {path}"]
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return False, [f"empty workflow analysis file: {path}"]
    if _TODO_RE.search(text):
        errors.append("unfilled 'TODO:' placeholder(s) remain in workflow_analysis.md")

    # Parse ## sections
    sections: dict[str, list[str]] = {}
    cur_sec: str | None = None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            cur_sec = m.group(1).strip()
            sections[cur_sec] = []
        elif cur_sec is not None:
            stripped = line.strip()
            if stripped:
                sections[cur_sec].append(stripped)

    for req in WORKFLOW_ANALYSIS_SECTIONS:
        if req not in sections:
            errors.append(f"missing required section '## {req}'")
        elif len(sections[req]) < 1 or sum(len(s) for s in sections[req]) < 20:
            errors.append(f"section '## {req}' has insufficient content")

    cites = _LINE_CITE_RE.findall(text)
    if len(cites) < 2:
        errors.append(
            f"need at least 2 transcript line citations (e.g. L120, L450-L510); found {len(cites)}"
        )
    return (len(errors) == 0), errors


def cmd_check_analysis(a):
    """Validate reference/workflow_analysis.md standalone or for a distill run directory."""
    target = Path(a.target).resolve()
    md_path = (target / "reference" / "workflow_analysis.md") if target.is_dir() else target
    ok, errs = validate_workflow_analysis(md_path)
    if getattr(a, "json", False):
        print(json.dumps({"ok": ok, "path": str(md_path), "errors": errs}, indent=2))
    else:
        print(f"check-analysis {'PASS' if ok else 'FAIL'}: {md_path}")
        for e in errs:
            print(f"  - {e}")
    if not ok:
        raise SystemExit(1)


def cmd_init(a):
    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "run.json").exists() and not a.force:
        raise SystemExit(f"{run}/run.json exists (use --force)")
    adapter, _, model = a.student.partition(":")
    if not (ADAPTERS / f"{adapter}.sh").exists():
        raise SystemExit(f"no adapter {adapter}.sh in {ADAPTERS}")
    if not model and adapter in DEFAULT_ADAPTER_MODELS:
        model = DEFAULT_ADAPTER_MODELS[adapter]
    if a.base == "empty":
        base = {"kind": "empty"}
    else:
        path, _, ref = a.base.partition("@")
        path = str(Path(path).resolve())
        ref = ref or sh(["git", "rev-parse", "HEAD"], cwd=path).stdout.strip()
        base = {"kind": "git", "path": path, "ref": ref}
    name = a.name or "reproduce-" + run.name
    extra_skills = [str(Path(p).resolve()) for p in (getattr(a, "extra_skill", None) or [])]
    depends_on = [str(Path(p).resolve()) for p in (getattr(a, "depends_on", None) or [])]
    budgets = {}
    if getattr(a, "max_tokens", None) is not None:
        budgets["max_tokens"] = int(a.max_tokens)
    if getattr(a, "max_cost_usd", None) is not None:
        budgets["max_cost_usd"] = float(a.max_cost_usd)
    if getattr(a, "max_wall_s", None) is not None:
        budgets["max_wall_s"] = float(a.max_wall_s)
    seed_skill_arg = getattr(a, "seed_skill", None)
    cfg = {"created": now(), "name": name, "adapter": adapter, "model": model,
           "mode": getattr(a, "mode", "live") or "live",
           "variant": getattr(a, "variant", "") or "",
           "role": getattr(a, "role", "primary") or "primary",
           "seeded": bool(seed_skill_arg),
           "seed_skill_src": str(Path(seed_skill_arg).resolve()) if seed_skill_arg else "",
           "student_args": a.student_args or "", "env": dict(kv.split("=", 1) for kv in a.env or []),
           "base": base, "setup": a.setup or "", "tmux": a.tmux or f"distill-{run.name}",
           "timeout_min": a.timeout_min, "serial": bool(getattr(a, "serial", False)),
           "max_parallel": int(getattr(a, "max_parallel", 0) or 0) or None,
           "max_wait_credit_s": float(getattr(a, "max_wait_credit_s", 1200.0) or 1200.0),
           "mask_dirs": list(getattr(a, "mask_dir", None) or []),
           "script_edit_dirs": list(getattr(a, "script_edit_dir", None) or []),
           "forbid_patterns": list(getattr(a, "forbid", None) or []),
           "budgets": budgets,
           "unit_tests": getattr(a, "unit_tests", "") or "",
           "extra_skills": extra_skills,
           "depends_on": depends_on,
           "reference_log": str(Path(a.reference).resolve()) if a.reference else "",
           "reference_workspace": str(Path(a.reference_workspace).resolve()) if a.reference_workspace else ""}
    if Path(a.prompt).resolve() != (run / "prompt.md").resolve():
        shutil.copy(a.prompt, run / "prompt.md")
    (run / "reference").mkdir(exist_ok=True)
    if a.reference:
        r = sh([sys.executable, str(EXTRACT), a.reference, "-o", str(run / "reference/reference.md"),
                "--json", str(run / "reference/reference.json"),
                "--atif", str(run / "reference/reference.atif.json")])
        print(r.stdout.strip() or r.stderr.strip())
        wa_path = run / "reference" / "workflow_analysis.md"
        if not wa_path.exists():
            wa_path.write_text(WORKFLOW_ANALYSIS_TEMPLATE, encoding="utf-8")
    skill = run / "skill"
    seed_skill = getattr(a, "seed_skill", None)
    if seed_skill:
        seed_path = Path(seed_skill).resolve()
        if not seed_path.is_dir():
            raise SystemExit(f"seed skill dir not found: {seed_path}")
        if skill.exists():
            shutil.rmtree(skill)
        shutil.copytree(seed_path, skill, ignore=shutil.ignore_patterns("conversations", "__pycache__"))
    elif not skill.exists():
        skill.mkdir()
        (skill / "SKILL.md").write_text(TEMPLATE.read_text().replace("{{name}}", name)
                                        .replace("{{model}}", model).replace("{{harness}}", adapter))
    save(run, cfg)
    mode_tag = f"{cfg['mode']}/{cfg['variant']}" if cfg["variant"] else cfg["mode"]
    print(f"run ready: {run}\n  student: {adapter} / {model} ({mode_tag})\n  skill:   {skill}/SKILL.md")


def cmd_trial(a):
    run = Path(a.run).resolve()
    cfg = load(run)
    arm = "baseline" if (getattr(a, "no_skill", False) or getattr(a, "arm", "candidate") == "baseline") else "candidate"
    needs_analysis = bool(cfg.get("reference_log")) and cfg.get("role", "primary") == "primary" and not cfg.get("seeded")
    if arm != "baseline" and needs_analysis and not getattr(a, "skip_analysis_gate", False):
        wa_path = run / "reference" / "workflow_analysis.md"
        wa_ok, wa_errs = validate_workflow_analysis(wa_path)
        if not wa_ok:
            msg = "\n".join(f"  - {e}" for e in wa_errs)
            raise SystemExit(
                f"Blocked candidate trial: complete deep transcript & script analysis in {wa_path} first "
                f"(or pass --skip-analysis-gate):\n{msg}"
            )
    existing = all_iters(run)
    if a.iter is not None:
        n = int(a.iter)
    elif arm == "baseline":
        n = 0 if 0 not in existing else (max(existing) + 1)
    else:
        cand_iters = [i for i in existing if i > 0]
        n = (max(cand_iters) + 1) if cand_iters else 1
    it = iter_dir(run, n)
    if it.exists():
        raise SystemExit(f"{it} exists; use a new --iter")
    it.mkdir(parents=True, exist_ok=True)
    (it / "meta.json").write_text(json.dumps({"arm": arm, "created": now()}, indent=2) + "\n")
    if arm != "baseline":
        if getattr(a, "sync_skill", False) and cfg.get("seed_skill_src"):
            src_sk = Path(cfg["seed_skill_src"])
            if src_sk.is_dir():
                if (run / "skill").exists():
                    shutil.rmtree(run / "skill")
                shutil.copytree(src_sk, run / "skill", ignore=shutil.ignore_patterns("conversations", "__pycache__"))
        shutil.copytree(run / "skill", it / "skill", ignore=shutil.ignore_patterns("conversations"))
    session = cfg["tmux"]
    if sh(["tmux", "has-session", "-t", session], timeout=10).returncode:
        sh(["tmux", "new-session", "-d", "-s", session, "-n", "ledger", f"tail -F {shlex.quote(str(run / 'ledger.jsonl'))}"], timeout=10)
    base_prompt = (run / "prompt.md").read_text().rstrip()
    prompt = base_prompt + "\n" if arm == "baseline" else base_prompt + SKILL_POINTER.format(name=cfg["name"])
    explicit_serial = bool(getattr(a, "serial", False))
    req_mp = getattr(a, "max_parallel", None)
    if explicit_serial and req_mp is None:
        max_parallel = 1
        serial = True
    else:
        if req_mp is None:
            req_mp = cfg.get("max_parallel")
        serial = bool(explicit_serial or cfg.get("serial", False))
        if req_mp is not None and int(req_mp) > 0:
            max_parallel = max(1, min(int(req_mp), a.k))
            serial = (max_parallel == 1)
        else:
            max_parallel = 1 if serial else a.k

    # Resolve shared exclusive-resource lock dir BEFORE per-trial env isolation
    lock_dir = (
        os.environ.get("SKILL_DISTILL_LOCK_DIR")
        or os.environ.get("AGENT_LOOP_GPU_LOCK_DIR")
        or ""
    ).strip()
    if not lock_dir:
        try:
            real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        except (KeyError, AttributeError):
            real_home = Path.home()
        # Preserve compat with an active host gpu-service socket if already running
        legacy_cand = real_home / ".local" / "state" / "agent-loop" / "gpu-service"
        generic_cand = real_home / ".local" / "state" / "skill-distill" / "resource-locks"
        cand = legacy_cand if (legacy_cand / "gpu_exec.sock").exists() or legacy_cand.is_dir() else generic_cand
        try:
            cand.mkdir(parents=True, exist_ok=True)
            lock_dir = str(cand)
        except OSError:
            fb = run / "_resource_locks"
            fb.mkdir(parents=True, exist_ok=True)
            lock_dir = str(fb)
    else:
        Path(lock_dir).mkdir(parents=True, exist_ok=True)

    # Pre-create trial dirs so sibling masking in private mount namespaces knows every sibling path
    trial_paths = [it / f"t{k}" for k in range(1, a.k + 1)]
    for tp in trial_paths:
        tp.mkdir(parents=True, exist_ok=True)

    try:
        avail_cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail_cpus = list(range(os.cpu_count() or 4))
    cpu_total = max(1, len(avail_cpus))
    cpu_offset = int(getattr(a, "cpu_offset", 0) or 0)
    total_slots = max(max_parallel, int(getattr(a, "cpu_total_slots", 0) or max_parallel))
    cores_per_slot = max(1, cpu_total // total_slots) if total_slots > 1 else cpu_total
    has_taskset = bool(shutil.which("taskset")) and total_slots > 1
    thread_cap = str(min(4, max(1, cores_per_slot)))
    max_credit_s = float(cfg.get("max_wait_credit_s", 1200.0) or 1200.0)

    trial_scripts = []
    for k in range(1, a.k + 1):
        t = it / f"t{k}"
        make_workspace(cfg, t / "workspace")
        base_head = sh(["git", "rev-parse", "HEAD"], cwd=t / "workspace").stdout.strip()
        if base_head:
            (t / "base_head").write_text(base_head + "\n")
        (t / "meta.json").write_text(json.dumps({"arm": arm, "iter": n, "trial": k, "base_head": base_head}, indent=2) + "\n")
        if arm != "baseline":
            dest = t / "workspace" / ".skill" / cfg["name"]
            shutil.copytree(it / "skill", dest, ignore=shutil.ignore_patterns("conversations", "__pycache__"))
            for extra_src in cfg.get("extra_skills") or []:
                ep = Path(extra_src)
                if ep.is_dir():
                    edest = t / "workspace" / ".skill" / ep.name
                    if not edest.exists():
                        shutil.copytree(ep, edest, ignore=shutil.ignore_patterns("conversations", "__pycache__"))
            with open(t / "workspace" / ".git" / "info" / "exclude", "a") as f:
                f.write("\n.skill/\n")
        (t / "trace").mkdir(exist_ok=True)
        work_dir = t / "work"
        sys_tmp_dir = work_dir / "sys_tmp"
        cache_dir = t / "cache"
        state_dir = t / "state"
        for d in (work_dir, sys_tmp_dir, cache_dir / "mesa", cache_dir / "amd", state_dir):
            d.mkdir(parents=True, exist_ok=True)
        (t / "prompt.md").write_text(prompt)

        slot_idx = (cpu_offset + (k - 1) % max_parallel) % total_slots
        lo_idx = (slot_idx * cores_per_slot) % cpu_total
        slice_cpus = [avail_cpus[(lo_idx + j) % cpu_total] for j in range(cores_per_slot)]
        cpu_range = ",".join(str(c) for c in sorted(set(slice_cpus))) if has_taskset else ""

        mask_dirs = [str(p) for p in trial_paths if p != t]
        ref_dir = run / "reference"
        if ref_dir.is_dir():
            mask_dirs.append(str(ref_dir))
        if (run / "skill").is_dir():
            mask_dirs.append(str(run / "skill"))
        # Mask sibling distill runs only (never mask arbitrary dirs if run lives in /tmp or $HOME)
        if run.parent.is_dir():
            is_runs_container = run.parent.name == "runs"
            for sib_run in sorted(run.parent.iterdir()):
                if sib_run.is_dir() and sib_run.resolve() != run.resolve():
                    if is_runs_container or (sib_run / "run.json").is_file():
                        mask_dirs.append(str(sib_run))
        if (run / "iters").is_dir():
            for sib_it in sorted((run / "iters").iterdir()):
                if sib_it.is_dir() and sib_it.resolve() != it.resolve():
                    mask_dirs.append(str(sib_it))
        base_repo_p = Path(cfg["base"]["path"]).resolve() if (cfg.get("base") or {}).get("kind") == "git" else None
        host_mask_subs = tuple(cfg.get("mask_dirs") or (".agents", "docs", "memory", "benchmarks"))
        if base_repo_p and base_repo_p.is_dir():
            for host_sub in host_mask_subs:
                hp = (base_repo_p / host_sub).resolve() if not Path(host_sub).is_absolute() else Path(host_sub).resolve()
                if hp.is_dir() and not str(t.resolve()).startswith(str(hp) + os.sep):
                    mask_dirs.append(str(hp))
        mask_files = [
            str(run / fn)
            for fn in ("checks.sh", "run.json", "acceptance.md", "acceptance.json", "ledger.jsonl")
            if (run / fn).is_file()
        ]
        exec_sock = (
            os.environ.get("SKILL_DISTILL_EXEC_SOCK")
            or os.environ.get("AGENT_LOOP_GPU_EXEC_SOCK")
            or str(Path(lock_dir) / "gpu_exec.sock")
        )
        wait_log_path = work_dir / "resource_wait.jsonl"

        env = {
            "WORKSPACE": t / "workspace",
            "PROMPT_FILE": t / "prompt.md",
            "MODEL": cfg["model"],
            "TRACE_DIR": t / "trace",
            "SKILL_DISTILL_WORK_DIR": work_dir,
            "SKILL_DISTILL_LOCK_DIR": lock_dir,
            "SKILL_DISTILL_EXEC_SOCK": exec_sock,
            "SKILL_DISTILL_WAIT_LOG": wait_log_path,
            # Backward-compatible aliases for existing GPU/hardware lock integrations
            "AGENT_LOOP_WORK_DIR": work_dir,
            "AGENT_LOOP_GPU_LOCK_DIR": lock_dir,
            "AGENT_LOOP_GPU_EXEC_SOCK": exec_sock,
            "AGENT_LOOP_GPU_WAIT_LOG": work_dir / "gpu_lock_wait.jsonl",
            "TMPDIR": work_dir,
            "TEMP": work_dir,
            "TMP": work_dir,
            "XDG_CACHE_HOME": cache_dir,
            "XDG_STATE_HOME": state_dir,
            "MESA_SHADER_CACHE_DIR": cache_dir / "mesa",
            "AMD_SHADER_DISK_CACHE_PATH": cache_dir / "amd",
            "STUDENT_ARGS": cfg["student_args"],
            "TRACK_EXEMPT": "1",
            **({"OMP_NUM_THREADS": thread_cap, "OPENBLAS_NUM_THREADS": thread_cap, "MAKEFLAGS": f"-j{thread_cap}"} if total_slots > 1 else {}),
            **cfg["env"],
        }
        exports = "\n".join(f"export {ek}={shlex.quote(str(ev))}" for ek, ev in env.items())
        secs = int(cfg["timeout_min"] * 60)
        taskset_prefix = f"taskset -c {shlex.quote(cpu_range)} " if cpu_range else ""
        adapter_sh = str(ADAPTERS / f"{cfg['adapter']}.sh")
        ns_inner_lines = [
            f"mount --bind {shlex.quote(str(sys_tmp_dir))} /tmp 2>/dev/null || true",
            *[
                f"[ -d {shlex.quote(mp)} ] && mount -t tmpfs -o size=1M,ro tmpfs {shlex.quote(mp)} 2>/dev/null || true"
                for mp in mask_dirs
            ],
            *[
                f"[ -f {shlex.quote(mf)} ] && mount --bind /dev/null {shlex.quote(mf)} 2>/dev/null || true"
                for mf in mask_files
            ],
            f"exec {taskset_prefix}bash {shlex.quote(adapter_sh)}",
        ]
        ns_inner_script = "\n".join(ns_inner_lines) + "\n"
        (work_dir / "ns_inner.sh").write_text(ns_inner_script)
        (work_dir / "ns_inner.sh").chmod(0o755)
        iso_mode_file = str(work_dir / "isolation_mode")
        (t / "run.sh").write_text(f"""#!/usr/bin/env bash
{exports}
echo $$ > {shlex.quote(str(t / "runner.pid"))}
date -Iseconds > {shlex.quote(str(t / "started_at"))}
cat > {shlex.quote(str(work_dir / "launch_isolated.sh"))} <<'EOF_ISO'
#!/usr/bin/env bash
set -uo pipefail
_can_ns=0
if [ -z "${{WSL_INTEROP:-}}" ] && [ ! -e /proc/sys/fs/binfmt_misc/WSLInterop ]; then
  _can_ns=1
elif [ -S {shlex.quote(exec_sock)} ]; then
  _can_ns=1
fi
if [ "$_can_ns" = "1" ] && command -v unshare >/dev/null 2>&1 && unshare -r -m -- bash -c "mount --bind {shlex.quote(str(sys_tmp_dir))} /tmp" 2>/dev/null; then
  echo isolated > {shlex.quote(iso_mode_file)}
  exec unshare -r -m -- bash {shlex.quote(str(work_dir / "ns_inner.sh"))}
else
  echo fallback > {shlex.quote(iso_mode_file)}
  exec {taskset_prefix}bash {shlex.quote(adapter_sh)}
fi
EOF_ISO
chmod +x {shlex.quote(str(work_dir / "launch_isolated.sh"))}
python3 -c '
import json, os, pathlib, signal, subprocess, sys, time
base_secs = int(sys.argv[1])
max_credit = float(sys.argv[2])
wait_logs = [pathlib.Path(p) for p in sys.argv[3].split(os.pathsep) if p]
proc = subprocess.Popen(sys.argv[4:], start_new_session=True)
def kill_pg():
    try: os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError: pass
def on_sig(signum, _):
    kill_pg()
    sys.exit(128 + signum)
signal.signal(signal.SIGTERM, on_sig)
signal.signal(signal.SIGINT, on_sig)
def read_wait_credit():
    tot = 0.0
    for wl in wait_logs:
        if not wl.is_file():
            continue
        try:
            for ln in wl.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if isinstance(rec, dict):
                    ov = rec.get("total_overhead_s")
                    if ov is None:
                        ov = float(rec.get("wait_s") or 0.0) + float(rec.get("handoff_cooldown_s") or 0.0)
                    tot += max(0.0, float(ov))
        except Exception:
            pass
    return min(max_credit, tot)
t0 = time.monotonic()
while True:
    deadline = t0 + base_secs + read_wait_credit()
    rem = deadline - time.monotonic()
    if rem <= 0:
        kill_pg()
        try: proc.wait(timeout=5)
        except Exception: pass
        sys.exit(124)
    try:
        sys.exit(proc.wait(timeout=min(15.0, rem)))
    except subprocess.TimeoutExpired:
        continue
' {secs} {max_credit_s} {shlex.quote(os.pathsep.join([str(wait_log_path), str(work_dir / "gpu_lock_wait.jsonl")]))} bash {shlex.quote(str(work_dir / "launch_isolated.sh"))} 2>&1 | tee {shlex.quote(str(t / "stdout.log"))}
echo ${{PIPESTATUS[0]}} > {shlex.quote(str(t / "exit_code"))}
date -Iseconds > {shlex.quote(str(t / "ended_at"))}
echo "== trial done (exit $(cat {shlex.quote(str(t / "exit_code"))})) =="
""")
        trial_scripts.append((k, t))

    if max_parallel == 1:
        win = f"i{n:02d}-serial"
        chain = "; ".join(f"bash {shlex.quote(str(t / 'run.sh'))}" for _, t in trial_scripts)
        r = sh(["tmux", "new-window", "-d", "-t", session, "-n", win, f"{chain}; sleep 86400"], timeout=10)
        if r.returncode:
            raise SystemExit(f"tmux failed: {r.stderr}")
        for _, t in trial_scripts:
            print(f"queued {session}:{win}  ->  {t}")
    elif max_parallel < len(trial_scripts):
        slots = [[] for _ in range(max_parallel)]
        for idx, item in enumerate(trial_scripts):
            slots[idx % max_parallel].append(item)
        for s_idx, group in enumerate(slots):
            win = f"i{n:02d}-slot{s_idx + 1}"
            chain = "; ".join(f"bash {shlex.quote(str(t / 'run.sh'))}" for _, t in group)
            r = sh(["tmux", "new-window", "-d", "-t", session, "-n", win, f"{chain}; sleep 86400"], timeout=10)
            if r.returncode:
                raise SystemExit(f"tmux failed: {r.stderr}")
            for _, t in group:
                print(f"queued {session}:{win} (max_parallel={max_parallel})  ->  {t}")
    else:
        for k, t in trial_scripts:
            win = f"i{n:02d}-t{k}"
            r = sh(["tmux", "new-window", "-d", "-t", session, "-n", win, f"bash {shlex.quote(str(t / 'run.sh'))}; sleep 86400"], timeout=10)
            if r.returncode:
                raise SystemExit(f"tmux failed: {r.stderr}")
            print(f"started {session}:{win} (max_parallel={max_parallel})  ->  {t}")
    print(f"watch: tmux attach -t {session}")


def _trial_sort_key(p: Path):
    m = re.match(r"^t(\d+)$", p.name)
    return (0, int(m.group(1))) if m else (1, p.name)


def trial_dirs(run, n):
    return sorted((p for p in iter_dir(run, n).glob("t*") if p.is_dir()), key=_trial_sort_key)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _exit_code_tag(ec_str: str) -> str:
    if ec_str == "8":
        return "exit 8 [TURN_CAP]"
    if ec_str == "124":
        return "exit 124 [TIMEOUT]"
    if ec_str in ("137", "143"):
        return f"exit {ec_str} [KILLED]"
    return f"exit {ec_str}"


def state(t):
    if (t / "exit_code").exists():
        return _exit_code_tag((t / "exit_code").read_text().strip())
    if (t / "started_at").exists():
        pid_f = t / "runner.pid"
        if pid_f.is_file():
            try:
                pid = int(pid_f.read_text().strip())
                if pid > 0 and not _pid_alive(pid):
                    return "dead/orphan"
            except ValueError:
                pass
        return "running"
    return "pending"


def _trial_live_info(t: Path, *, stall_min: float = 8.0) -> dict:
    st = state(t)
    now_ts = time.time()
    elapsed_s = None
    if (t / "started_at").is_file():
        try:
            t0 = dt.datetime.fromisoformat((t / "started_at").read_text().strip())
            if (t / "ended_at").is_file():
                t1 = dt.datetime.fromisoformat((t / "ended_at").read_text().strip())
            else:
                t1 = dt.datetime.now(t0.tzinfo)
            elapsed_s = round(max(0.0, (t1 - t0).total_seconds()), 1)
        except Exception:
            pass
    log = t / "stdout.log"
    tail = ""
    log_idle_s = None
    if log.is_file():
        lines = log.read_text(errors="replace").strip().splitlines()
        tail = lines[-1][:120] if lines else ""
        log_idle_s = round(max(0.0, now_ts - log.stat().st_mtime), 1)
    tr = t / "trace" / "session.jsonl"
    trace_kb = round(tr.stat().st_size / 1024.0, 1) if tr.is_file() else 0.0
    trace_idle_s = round(max(0.0, now_ts - tr.stat().st_mtime), 1) if tr.is_file() else None
    thinking_stall = False
    if st == "running" and log_idle_s is not None and log_idle_s >= stall_min * 60.0 and tr.is_file():
        if trace_idle_s is not None and trace_idle_s < log_idle_s:
            try:
                with tr.open("rb") as fh:
                    fh.seek(max(0, tr.stat().st_size - 8192))
                    chunk = fh.read().decode("utf-8", errors="replace")
                if "thinking_delta" in chunk or '"thinking"' in chunk:
                    thinking_stall = True
            except OSError:
                pass
    iso_f = t / "work" / "isolation_mode"
    iso_mode = iso_f.read_text().strip() if iso_f.is_file() else None
    return {
        "trial": t.name,
        "state": st,
        "elapsed_s": elapsed_s,
        "log_idle_s": log_idle_s,
        "trace_kb": trace_kb,
        "thinking_stall": thinking_stall,
        "isolation_mode": iso_mode,
        "tail": tail,
    }


def _fmt_duration(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = int(sec)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def cmd_status(a):
    run = Path(a.run).resolve()
    n = resolve_iter(run, a.iter)
    if n is None:
        if getattr(a, "json", False):
            print(json.dumps({"run": run.name, "iter": None, "trials": []}, indent=2))
        else:
            print("no iterations yet")
        return
    stall_min = float(getattr(a, "stall_min", 8.0) or 8.0)
    watch = bool(getattr(a, "watch", False))
    interval = int(getattr(a, "interval", 15) or 15)
    while True:
        arm = iter_arm(run, n)
        infos = [_trial_live_info(t, stall_min=stall_min) for t in trial_dirs(run, n)]
        if getattr(a, "json", False):
            print(json.dumps({"run": run.name, "iter": n, "arm": arm, "trials": infos}, indent=2))
            return
        for inf in infos:
            flags = []
            if inf["thinking_stall"]:
                flags.append("THINKING_STALL")
            if inf["isolation_mode"]:
                flags.append(f"iso={inf['isolation_mode']}")
            fstr = f" [{' '.join(flags)}]" if flags else ""
            idle_s = f" idle={_fmt_duration(inf['log_idle_s'])}" if inf["state"] == "running" and inf["log_idle_s"] is not None else ""
            print(
                f"i{n:02d}/{inf['trial']} ({arm}): {inf['state']:18} "
                f"t={_fmt_duration(inf['elapsed_s']):>7}{idle_s} trace={inf['trace_kb']:.0f}KB{fstr}  {inf['tail']}"
            )
        if not watch or all(inf["state"] not in ("running", "pending") for inf in infos):
            return
        time.sleep(interval)


def cmd_wait(a):
    run = Path(a.run).resolve()
    n = resolve_iter(run, a.iter)
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    deadline = time.time() + a.timeout
    while True:
        ts = trial_dirs(run, n)
        states = [state(t) for t in ts]
        if ts and all(s not in ("running", "pending") for s in states):
            cmd_status(argparse.Namespace(run=str(run), iter=n, json=getattr(a, "json", False), watch=False, stall_min=8.0, interval=15))
            if any(s == "dead/orphan" for s in states):
                raise SystemExit(3)
            return
        if time.time() > deadline:
            cmd_status(argparse.Namespace(run=str(run), iter=n, json=getattr(a, "json", False), watch=False, stall_min=8.0, interval=15))
            raise SystemExit(2)
        time.sleep(15)


def _stop_trial_dir(t: Path, session: str | None = None, *, cleanup: bool = False) -> str:
    killed = False
    pid_f = t / "runner.pid"
    if pid_f.is_file():
        try:
            pid = int(pid_f.read_text().strip())
            if pid > 0 and _pid_alive(pid):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except OSError:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
                time.sleep(0.3)
                if _pid_alive(pid):
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                    except OSError:
                        pass
                killed = True
        except ValueError:
            pass
    if session:
        it_name = t.parent.name
        for win in (f"i{it_name}-{t.name}", f"i{it_name}-serial"):
            sh(["tmux", "kill-window", "-t", f"{session}:{win}"], timeout=5)
    if cleanup:
        shutil.rmtree(t, ignore_errors=True)
        return "removed"
    if not (t / "exit_code").exists():
        (t / "exit_code").write_text("143\n")
    if not (t / "ended_at").exists():
        (t / "ended_at").write_text(now() + "\n")
    return "stopped" if killed else "marked_stopped"


def cmd_stop(a):
    """Stop running trial(s) cleanly (process group + tmux window) and optionally remove their dir."""
    run = Path(a.run).resolve()
    cfg = load(run)
    n = resolve_iter(run, getattr(a, "iter", None))
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    ts = trial_dirs(run, n)
    if getattr(a, "trial", None):
        ts = [t for t in ts if t.name == f"t{a.trial}"]
        if not ts:
            raise SystemExit(f"trial t{a.trial} not found in {iter_dir(run, n)}")
    for t in ts:
        res = _stop_trial_dir(t, session=cfg.get("tmux"), cleanup=bool(getattr(a, "cleanup", False)))
        print(f"{run.name}/i{n:02d}/{t.name}: {res}")


def _sync_one_run(run: Path, *, ref: str | None = None, sync_skill: str | bool = False,
                  timeout_min: float | None = None, max_parallel: int | None = None,
                  checks_src: Path | None = None) -> dict:
    cfg = load(run)
    changes = []
    if ref and (cfg.get("base") or {}).get("kind") == "git":
        resolved_ref = ref
        if ref == "HEAD":
            resolved_ref = sh(["git", "rev-parse", "--short", "HEAD"], cwd=cfg["base"]["path"]).stdout.strip() or ref
        cfg["base"]["ref"] = resolved_ref
        changes.append(f"base.ref={resolved_ref}")
    if timeout_min is not None:
        cfg["timeout_min"] = float(timeout_min)
        changes.append(f"timeout_min={cfg['timeout_min']}")
    if max_parallel is not None:
        cfg["max_parallel"] = int(max_parallel) if int(max_parallel) > 0 else None
        cfg["serial"] = (int(max_parallel) == 1)
        changes.append(f"max_parallel={cfg['max_parallel']}")
    if sync_skill:
        src = Path(sync_skill).resolve() if isinstance(sync_skill, str) else (
            Path(cfg["seed_skill_src"]).resolve() if cfg.get("seed_skill_src") else None
        )
        if src is None and (cfg.get("base") or {}).get("kind") == "git":
            cand = Path(cfg["base"]["path"]) / ".agents" / "skills" / cfg["name"]
            if cand.is_dir():
                src = cand.resolve()
        if src and src.is_dir():
            cfg["seed_skill_src"] = str(src)
            if (run / "skill").exists():
                shutil.rmtree(run / "skill")
            shutil.copytree(src, run / "skill", ignore=shutil.ignore_patterns("conversations", "__pycache__"))
            changes.append(f"skill<-{src.name}")
        else:
            changes.append("skill=NOT_FOUND")
    if checks_src and checks_src.is_file():
        shutil.copy2(checks_src, run / "checks.sh")
        (run / "checks.sh").chmod(0o755)
        changes.append(f"checks<-{checks_src.name}")
    save(run, cfg)
    return {"run": run.name, "changes": changes}


def cmd_sync(a):
    """Sync run.json base.ref, seeded SKILL.md, checks.sh, timeout, or max_parallel cleanly."""
    run = Path(a.run).resolve()
    sync_sk = a.sync_skill if getattr(a, "sync_skill", None) is not None else False
    res = _sync_one_run(
        run,
        ref=getattr(a, "ref", None),
        sync_skill=sync_sk,
        timeout_min=getattr(a, "timeout_min", None),
        max_parallel=getattr(a, "max_parallel", None),
        checks_src=Path(a.checks).resolve() if getattr(a, "checks", None) else None,
    )
    print(f"synced {res['run']}: {', '.join(res['changes']) or 'no changes'}")


def cmd_diagnose(a):
    """Summarize failure decision timelines, first errors, checks tails, and audit flags across trials."""
    run = Path(a.run).resolve()
    n = resolve_iter(run, getattr(a, "iter", None))
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    all_trials = bool(getattr(a, "all_trials", False))
    rows_out = []
    for t in trial_dirs(run, n):
        ev = t / "evidence"
        summ = json.loads((ev / "summary.json").read_text()) if (ev / "summary.json").is_file() else {}
        vj = json.loads((t / "verdict.json").read_text()) if (t / "verdict.json").is_file() else {}
        checks_exit = summ.get("checks_exit")
        verdict = vj.get("verdict")
        if not all_trials and verdict == "match" and checks_exit == 0:
            continue
        timeline = []
        first_err = ""
        tm = ev / "trace.md"
        if tm.is_file():
            for ln in tm.read_text(errors="replace").splitlines():
                s = ln.strip()
                if s.startswith("**agent:**") or s.startswith("agent:"):
                    timeline.append(s[:180])
                elif not first_err and ("ERROR" in s or "exit " in s.lower() or "Traceback" in s):
                    first_err = s[:200]
        checks_tail = []
        cl = ev / "checks.log"
        if cl.is_file():
            checks_tail = [ln for ln in cl.read_text(errors="replace").splitlines() if ln.strip()][-6:]
        ta = summ.get("token_audit") or {}
        iso = summ.get("isolation_audit") or {}
        se = summ.get("script_edits") or {}
        u = summ.get("usage") or {}
        rows_out.append(
            {
                "trial": t.name,
                "state": state(t),
                "verdict": verdict,
                "checks_exit": checks_exit,
                "cost_usd": u.get("cost_usd"),
                "commands": ta.get("commands"),
                "errors": ta.get("errors"),
                "token_flags": ta.get("flags") or [],
                "isolation_ok": iso.get("ok", True),
                "script_edits": se.get("paths") or [],
                "first_error": first_err,
                "checks_tail": checks_tail,
                "agent_timeline": timeline[:10],
            }
        )
    if getattr(a, "json", False):
        print(json.dumps({"run": run.name, "iter": n, "trials": rows_out}, indent=2))
        return
    if not rows_out:
        print(f"{run.name} i{n:02d}: no failed trials (pass --all-trials to inspect passing trials)")
        return
    print(f"# Failure Diagnosis: `{run.name}` iter `{n:02d}` ({len(rows_out)} trial(s))\n")
    for r in rows_out:
        cost_s = f"${r['cost_usd']:.4f}" if isinstance(r["cost_usd"], (int, float)) else "n/a"
        print(f"## {r['trial']} — {r['state']} | checks={r['checks_exit']} | verdict={r['verdict'] or 'UNJUDGED'} | cost={cost_s} | cmds={r['commands']} errs={r['errors']}")
        print(f"- **Token flags:** `{', '.join(r['token_flags']) or 'CLEAN'}` | **Isolation:** `{'OK' if r['isolation_ok'] else 'VIOLATION'}` | **Script edits:** `{', '.join(r['script_edits']) or 'none'}`")
        if r["first_error"]:
            print(f"- **First trace error:** `{r['first_error']}`")
        if r["checks_tail"]:
            print("- **Checks tail:** `" + " | ".join(r["checks_tail"][-3:])[:260] + "`")
        if r["agent_timeline"]:
            print("- **Decision timeline:**")
            for step_txt in r["agent_timeline"][:6]:
                print(f"  - {step_txt}")
        print()


SCRIPT_EDIT_DIRS = ("scripts/", "tools/", "bin/", "loop/", ".agents/skills/")
SCRIPT_EDIT_EXTS = (".py", ".sh")
SCRIPT_EDIT_IGNORE_PREFIXES = (".skill/", "scratch/", "tmp/", "runs/")


def _is_repo_script_path(path_str: str, *, tracked: bool, script_dirs=None) -> bool:
    norm = path_str.replace("\\", "/").lstrip("./")
    if not norm or any(norm.startswith(pfx) for pfx in SCRIPT_EDIT_IGNORE_PREFIXES):
        return False
    dirs = tuple(script_dirs) if script_dirs else SCRIPT_EDIT_DIRS
    in_script_dir = any(norm.startswith(d.rstrip("/") + "/") for d in dirs)
    is_script_ext = norm.endswith(SCRIPT_EDIT_EXTS)
    if tracked:
        return in_script_dir
    return in_script_dir and is_script_ext


def _inspect_script_edits(ws: Path, *, base_ref: str | None = None, script_dirs=None, max_patch_bytes: int = 65536):
    """Detect student modifications/additions to tracked repo/skill scripts for mandatory teacher review."""
    ws = Path(ws)
    if not ws.is_dir():
        return {"has_edits": False, "count": 0, "requires_teacher_review": False, "files": [], "note": "workspace missing"}, ""
    chk = sh(["git", "rev-parse", "--is-inside-work-tree"], cwd=ws)
    if chk.returncode != 0 or chk.stdout.strip() != "true":
        return {"has_edits": False, "count": 0, "requires_teacher_review": False, "files": [], "note": "not a git workspace"}, ""

    ref = base_ref
    if not ref:
        bh = ws.parent / "base_head"
        if bh.is_file():
            cand = bh.read_text(errors="replace").strip()
            if cand and sh(["git", "rev-parse", "--verify", cand], cwd=ws).returncode == 0:
                ref = cand
    ref = ref or "HEAD"

    ns_out = sh(["git", "diff", "--name-status", ref], cwd=ws).stdout.splitlines()
    num_out = sh(["git", "diff", "--numstat", ref], cwd=ws).stdout.splitlines()
    num_map = {}
    for line in num_out:
        parts = line.split("\t")
        if len(parts) >= 3:
            added, deleted, pth = parts[0], parts[1], parts[-1]
            num_map[pth] = (
                int(added) if added.isdigit() else None,
                int(deleted) if deleted.isdigit() else None,
            )

    files = []
    tracked_paths = []
    for line in ns_out:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0]
        pth = parts[-1]
        if _is_repo_script_path(pth, tracked=True, script_dirs=script_dirs):
            add_n, del_n = num_map.get(pth, (None, None))
            files.append({
                "path": pth,
                "status": status,
                "scope": "tracked",
                "added_lines": add_n,
                "deleted_lines": del_n,
            })
            tracked_paths.append(pth)

    untracked_out = sh(["git", "ls-files", "--others", "--exclude-standard"], cwd=ws).stdout.splitlines()
    untracked_paths = []
    for pth in untracked_out:
        pth = pth.strip()
        if _is_repo_script_path(pth, tracked=False, script_dirs=script_dirs):
            fp = ws / pth
            try:
                line_cnt = len(fp.read_text(errors="replace").splitlines()) if fp.is_file() else None
            except OSError:
                line_cnt = None
            files.append({
                "path": pth,
                "status": "A",
                "scope": "untracked",
                "added_lines": line_cnt,
                "deleted_lines": 0,
            })
            untracked_paths.append(pth)

    patch_chunks = []
    if tracked_paths:
        diff_res = sh(["git", "diff", ref, "--", *tracked_paths], cwd=ws)
        if diff_res.stdout:
            patch_chunks.append(diff_res.stdout)
    for pth in untracked_paths:
        fp = ws / pth
        if fp.is_file():
            body = fp.read_text(errors="replace")
            patch_chunks.append(f"diff --git a/{pth} b/{pth}\nnew file\n--- /dev/null\n+++ b/{pth}\n" +
                                "\n".join(f"+{ln}" for ln in body.splitlines()) + "\n")
    patch_text = "\n".join(patch_chunks)
    truncated = False
    raw_bytes = patch_text.encode("utf-8", errors="replace")
    if len(raw_bytes) > max_patch_bytes:
        patch_text = raw_bytes[:max_patch_bytes].decode("utf-8", errors="ignore") + f"\n... [truncated; run `git diff {ref}` in trial workspace for full diff]\n"
        truncated = True

    summary = {
        "has_edits": bool(files),
        "count": len(files),
        "base_ref": ref,
        "requires_teacher_review": bool(files),
        "truncated_patch": truncated,
        "files": files,
    }
    return summary, patch_text


def _format_script_edits_one_liner(se: dict) -> str:
    if not se or not se.get("has_edits"):
        return ""
    paths = ", ".join(f["path"] for f in (se.get("files") or [])[:4])
    extra = f" +{len(se.get('files') or []) - 4} more" if len(se.get("files") or []) > 4 else ""
    return f"[SCRIPT_EDITS={se.get('count', 0)}: {paths}{extra} -> TEACHER REVIEW REQUIRED]"


def _audit_workspace_isolation(
    *,
    ws: Path,
    trace_md: Path | None = None,
    trace_raw: Path | None = None,
    run_dir: Path | None = None,
    base_repo: Path | None = None,
    mask_dirs=None,
) -> dict:
    """Detect workspace escapes (reading checks.sh, run.json, reference/, sibling trials, or host base repo)."""
    violations = []
    seen_keys = set()
    ws_r = str(Path(ws).resolve())
    trial_r = str(Path(ws).resolve().parent) if Path(ws).name == "workspace" else ws_r
    run_r = str(Path(run_dir).resolve()) if run_dir else None
    base_r = str(Path(base_repo).resolve()) if base_repo else None
    host_subs = tuple(
        s.rstrip("/") + "/" for s in (mask_dirs or ("benchmarks", ".agents", "docs", "memory", "runs"))
    )
    forbidden_run_tokens = ("checks.sh", "run.json", "acceptance.md", "acceptance.json", "ledger.jsonl", "/reference")

    def _scan_text(source: str, lineno: int, text: str) -> None:
        scrubbed = text.replace(trial_r, "<TRIAL_OK>")
        if run_r and run_r in scrubbed:
            matched_tok = False
            for tok in forbidden_run_tokens:
                if tok in scrubbed:
                    key = (source, lineno, "run_harness_read")
                    if key not in seen_keys:
                        seen_keys.add(key)
                        violations.append({"source": source, "line": lineno, "kind": "run_harness_read", "excerpt": text[:240]})
                    matched_tok = True
                    break
            if not matched_tok and "/iters/" in scrubbed:
                key = (source, lineno, "sibling_trial_read")
                if key not in seen_keys:
                    seen_keys.add(key)
                    violations.append({"source": source, "line": lineno, "kind": "sibling_trial_read", "excerpt": text[:240]})
        if base_r and base_r in scrubbed:
            for sub in host_subs:
                if f"{base_r}/{sub}" in scrubbed:
                    key = (source, lineno, "host_repo_escape")
                    if key not in seen_keys:
                        seen_keys.add(key)
                        violations.append({"source": source, "line": lineno, "kind": "host_repo_escape", "excerpt": text[:240]})
                    break
        if re.search(r"(?:\.\./){3,}(?:checks\.sh|run\.json|reference|benchmarks|\.agents)", scrubbed):
            key = (source, lineno, "relative_parent_escape")
            if key not in seen_keys:
                seen_keys.add(key)
                violations.append({"source": source, "line": lineno, "kind": "relative_parent_escape", "excerpt": text[:240]})

    if trace_md and trace_md.is_file():
        for lineno, line in enumerate(trace_md.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if not re.match(r"^\s*\d+\.\s+`[^`]+`\s+", line):
                continue
            _scan_text("trace.md", lineno, line)

    # Also scan full unclipped tool inputs in raw trace (catches commands > 600 chars)
    if trace_raw and trace_raw.is_file():
        try:
            for lineno, raw_ln in enumerate(trace_raw.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if not any(tok in raw_ln for tok in ("checks.sh", "run.json", "/iters/", "/reference", "../", base_r or "\x00")):
                    continue
                if '"tool_use"' in raw_ln or '"command_execution"' in raw_ln or '"function_call"' in raw_ln or '"tool_calls"' in raw_ln or '"tool_queued"' in raw_ln:
                    _scan_text("session.jsonl", lineno, raw_ln)
        except OSError:
            pass

    iso_mode_f = Path(ws).resolve().parent / "work" / "isolation_mode"
    iso_mode = iso_mode_f.read_text().strip() if iso_mode_f.is_file() else None
    return {
        "ok": len(violations) == 0,
        "isolation_mode": iso_mode,
        "violation_count": len(violations),
        "violations": violations[:25],
    }


def _run_script_audit(trace, skill_dir=None):
    if not (trace and Path(trace).is_file() and Path(trace).stat().st_size > 0):
        return {"skipped": True, "reason": "no non-empty session trace"}
    sa_mod = _load_mini_skill("audit_session", SESSION_AUDIT_SCRIPT)
    try:
        sp = Path(skill_dir) if (skill_dir and Path(skill_dir).exists()) else None
        return sa_mod.audit_session(Path(trace), skill_path=sp)
    except (ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
        return {"skipped": True, "reason": str(exc)}


def _run_kb_audit(ws, trace=None, config_path=None):
    kb_mod = _load_mini_skill("audit_memory_kb", MEMORY_KB_AUDIT_SCRIPT)
    sess = Path(trace) if (trace and Path(trace).is_file() and Path(trace).stat().st_size > 0) else None
    cfg_p = Path(config_path) if config_path else None
    return kb_mod.run_audit(Path(ws), config_path=cfg_p, session_log=sess)


def collect(ws, out, checks, trace=None, adapter=None, skill_dir=None, budgets=None, arm="candidate",
            run_dir=None, base_repo=None, extra_env=None, script_edit_dirs=None, mask_dirs=None):
    out.mkdir(parents=True, exist_ok=True)
    files = sh("git ls-files --others --cached --exclude-standard | grep -v '^.skill/' | head -400", cwd=ws).stdout
    (out / "files.txt").write_text(files)
    base_ref = None
    bh = Path(ws).parent / "base_head"
    if bh.is_file():
        cand = bh.read_text(errors="replace").strip()
        if cand and sh(["git", "rev-parse", "--verify", cand], cwd=ws).returncode == 0:
            base_ref = cand
    diff_ref = base_ref or "HEAD"
    (out / "diffstat.txt").write_text(sh(f"git add -A -n . >/dev/null; git diff --stat {shlex.quote(diff_ref)}; git status --short | head -200",
                                         cwd=ws).stdout)
    se, se_patch = _inspect_script_edits(ws, base_ref=base_ref, script_dirs=script_edit_dirs)
    (out / "script_edits.json").write_text(json.dumps(se, indent=2) + "\n")
    patch_file = out / "script_edits.patch"
    if se.get("has_edits") and se_patch:
        patch_file.write_text(se_patch)
    elif patch_file.exists():
        patch_file.unlink()
    if trace and trace.exists() and trace.stat().st_size:
        r = sh([sys.executable, str(EXTRACT), str(trace), "-o", str(out / "trace.md"),
                "--json", str(out / "trace.json"),
                "--atif", str(out / "trace.atif.json")])
        if r.returncode:
            (out / "trace.md").write_text(f"could not parse trace: {r.stderr}")
    iso = _audit_workspace_isolation(
        ws=ws,
        trace_md=(out / "trace.md") if (out / "trace.md").is_file() else None,
        trace_raw=trace if (trace and Path(trace).is_file()) else None,
        run_dir=run_dir,
        base_repo=base_repo,
        mask_dirs=mask_dirs,
    )
    (out / "isolation_audit.json").write_text(json.dumps(iso, indent=2) + "\n")

    usage = session_costs.summarize_usage(trace, adapter=adapter, workspace=ws)
    (out / "usage.json").write_text(json.dumps(usage, indent=2) + "\n")
    ta = token_audit.audit_session(trace, usage=usage, label=ws.parent.name if ws.name == "workspace" else ws.name)
    (out / "token_audit.json").write_text(json.dumps(ta, indent=2) + "\n")
    (out / "token_audit.md").write_text(token_audit.render_audit_markdown(ta, for_agent=True))

    sa = _run_script_audit(trace, skill_dir=skill_dir)
    (out / "script_audit.json").write_text(json.dumps(sa, indent=2) + "\n")
    if not sa.get("skipped"):
        sa_mod = _load_mini_skill("audit_session", SESSION_AUDIT_SCRIPT)
        (out / "script_audit.md").write_text(sa_mod.render_markdown(sa))
    else:
        (out / "script_audit.md").write_text(f"# Script Audit Skipped\n\n- Reason: {sa.get('reason')}\n")

    kb = _run_kb_audit(ws, trace=trace)
    kb_mod = _load_mini_skill("audit_memory_kb", MEMORY_KB_AUDIT_SCRIPT)
    (out / "memory_kb_audit.json").write_text(json.dumps(kb, indent=2) + "\n")
    (out / "memory_kb_audit.md").write_text(kb_mod.render_markdown(kb, for_agent=True))

    result = None
    if checks.exists():
        check_work = out / "_checks_work"
        check_work.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            **{str(k): str(v) for k, v in (extra_env or {}).items()},
            "WORKSPACE": str(ws),
            "OUT": str(out),
            "SKILL_DISTILL_WORK_DIR": str(check_work),
            "AGENT_LOOP_WORK_DIR": str(check_work),
            "TMPDIR": str(check_work),
        }
        try:
            r = subprocess.run(["bash", str(checks)], cwd=ws, env=env, capture_output=True, text=True, timeout=1800)
            (out / "checks.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            result = r.returncode
        except subprocess.TimeoutExpired:
            (out / "checks.log").write_text("checks.sh timed out after 1800 s")
            result = 124

    verifier = bench_stats.parse_verifier_outputs(out, checks_exit=result)
    wall_s = bench_stats.parse_wall_seconds(ws.parent) if ws.name == "workspace" else None
    wait_s = bench_stats.parse_resource_wait_seconds(ws.parent) if ws.name == "workspace" else 0.0
    active_wall_s = round(max(0.0, wall_s - wait_s), 2) if wall_s is not None else None
    budget_check = bench_stats.evaluate_budget(budgets, usage=usage, wall_seconds=active_wall_s)

    cov_scripts = ((sa.get("skill_coverage") or {}).get("scripts") or []) if not sa.get("skipped") else []
    (out / "summary.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "files": len(files.splitlines()),
                "checks_exit": result,
                "verifier": verifier,
                "wall_seconds": wall_s,
                "resource_wait_seconds": wait_s,
                "gpu_lock_wait_seconds": wait_s,
                "active_wall_seconds": active_wall_s,
                "budget_check": budget_check,
                "usage": usage,
                "token_audit": {
                    "commands": ta.get("commands"),
                    "errors": ta.get("errors"),
                    "input_tokens_per_cmd": ta.get("input_tokens_per_cmd"),
                    "first_5_output_pct": ta.get("first_5_output_pct"),
                    "flags": [f["flag"] for f in (ta.get("flags") or [])],
                },
                "script_audit": {
                    "skipped": bool(sa.get("skipped")),
                    "unused_scripts": sum(1 for r in cov_scripts if r.get("status") == "UNUSED"),
                    "high_error_scripts": sum(1 for r in cov_scripts if r.get("status") == "HIGH_ERROR"),
                    "inline_python_c": (sa.get("adhoc_and_repetition") or {}).get("inline_python_c_count") if not sa.get("skipped") else None,
                    "adhoc_files": len((sa.get("adhoc_and_repetition") or {}).get("likely_adhoc_files") or []) if not sa.get("skipped") else None,
                },
                "script_edits": {
                    "has_edits": bool(se.get("has_edits")),
                    "count": int(se.get("count") or 0),
                    "base_ref": se.get("base_ref"),
                    "requires_teacher_review": bool(se.get("requires_teacher_review")),
                    "paths": [f["path"] for f in (se.get("files") or [])],
                },
                "isolation_audit": {
                    "ok": bool(iso.get("ok", True)),
                    "isolation_mode": iso.get("isolation_mode"),
                    "violation_count": int(iso.get("violation_count") or 0),
                },
                "memory_kb_audit": {
                    "databank_mode": kb.get("databank_mode"),
                    "ok": kb.get("ok"),
                    "counts": kb.get("counts"),
                    "worth_creating": (kb.get("greenfield_evaluation") or {}).get("worth_creating"),
                    "candidate_tables": [s["table"] for s in ((kb.get("greenfield_evaluation") or {}).get("schema_possibilities") or [])],
                },
            },
            indent=2,
        )
    )
    return result


def cmd_evidence(a):
    run = Path(a.run).resolve()
    cfg = load(run)
    checks = run / "checks.sh"
    sa_mod = _load_mini_skill("audit_session", SESSION_AUDIT_SCRIPT)
    kb_mod = _load_mini_skill("audit_memory_kb", MEMORY_KB_AUDIT_SCRIPT)
    if a.reference:
        ws = Path(a.reference if isinstance(a.reference, str) else cfg["reference_workspace"])
        ref_log = Path(cfg["reference_log"]) if cfg.get("reference_log") else None
        skill_d = (run / "skill") if (run / "skill" / "SKILL.md").is_file() else None
        rc = collect(
            ws,
            run / "reference" / "evidence",
            checks,
            trace=ref_log,
            skill_dir=skill_d,
            arm="reference",
            extra_env=cfg.get("env"),
            script_edit_dirs=cfg.get("script_edit_dirs"),
            mask_dirs=cfg.get("mask_dirs"),
        )
        ev = run / "reference" / "evidence"
        u = json.loads((ev / "usage.json").read_text()) if (ev / "usage.json").exists() else {}
        kb = json.loads((ev / "memory_kb_audit.json").read_text()) if (ev / "memory_kb_audit.json").exists() else {}
        kb_s = f"  {kb_mod.format_audit_one_liner(kb)}" if kb else ""
        print(f"reference: checks exit {rc}  cost {session_costs.format_cost_cell(u)}{kb_s}  ->  {ev}")
        return
    n = resolve_iter(run, a.iter)
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    arm = iter_arm(run, n)
    it_skill = iter_dir(run, n) / "skill"
    budgets = cfg.get("budgets") or {}
    base_repo = Path(cfg["base"]["path"]).resolve() if (cfg.get("base") or {}).get("kind") == "git" else None
    for t in trial_dirs(run, n):
        rc = collect(
            t / "workspace",
            t / "evidence",
            checks,
            t / "trace" / "session.jsonl",
            adapter=cfg.get("adapter"),
            skill_dir=it_skill if (arm != "baseline" and (it_skill / "SKILL.md").is_file()) else None,
            budgets=budgets,
            arm=arm,
            run_dir=run,
            base_repo=base_repo,
            extra_env=cfg.get("env"),
            script_edit_dirs=cfg.get("script_edit_dirs"),
            mask_dirs=cfg.get("mask_dirs"),
        )
        ev = t / "evidence"
        tj = ev / "trace.json"
        s = json.loads(tj.read_text()) if tj.exists() else {}
        summ = json.loads((ev / "summary.json").read_text()) if (ev / "summary.json").exists() else {}
        u = json.loads((ev / "usage.json").read_text()) if (ev / "usage.json").exists() else {}
        ta = json.loads((ev / "token_audit.json").read_text()) if (ev / "token_audit.json").exists() else {}
        sa = json.loads((ev / "script_audit.json").read_text()) if (ev / "script_audit.json").exists() else {}
        kb = json.loads((ev / "memory_kb_audit.json").read_text()) if (ev / "memory_kb_audit.json").exists() else {}
        se = json.loads((ev / "script_edits.json").read_text()) if (ev / "script_edits.json").exists() else {}
        iso = json.loads((ev / "isolation_audit.json").read_text()) if (ev / "isolation_audit.json").exists() else {"ok": True}
        ta_str = f"  {token_audit.format_audit_one_liner(ta)}" if ta else ""
        sa_str = f"  [{sa_mod.format_audit_one_liner(sa)}]" if (sa and not sa.get("skipped")) else ""
        se_str = f"  {_format_script_edits_one_liner(se)}" if se.get("has_edits") else ""
        iso_str = f"  [ISOLATION_VIOLATION={iso.get('violation_count', 0)} -> DISQUALIFIED]" if not iso.get("ok", True) else ""
        kb_str = f"  {kb_mod.format_audit_one_liner(kb)}" if kb else ""
        b_chk = summ.get("budget_check") or {}
        b_str = f"  [BUDGET FAIL: {len(b_chk.get('violations') or [])}]" if (b_chk.get("configured") and not b_chk.get("ok")) else ""
        ver = summ.get("verifier") or {}
        v_str = f"  reward={ver['reward']}" if ver.get("reward") is not None else ""
        print(f"i{n:02d}/{t.name} ({arm}): {state(t)}  checks exit {rc}{v_str}{b_str}{iso_str}  tool calls {s.get('tool_calls', '?')}  "
              f"errors {s.get('tool_errors', '?')}  cost {session_costs.format_cost_cell(u)}{ta_str}{sa_str}{se_str}{kb_str}  ->  {ev}")
        if rc not in (0, None) and (ev / "checks.log").is_file():
            cl_lines = [ln.strip() for ln in (ev / "checks.log").read_text(errors="replace").splitlines() if ln.strip() and ln.strip() != "--- stderr ---"]
            if cl_lines:
                print(f"    checks fail tail: {' | '.join(cl_lines[-2:])[:220]}")


def _resolve_audit_targets(a):
    """Return list of `(label, workspace_or_none, trace_or_none, skill_or_none, evidence_dir_or_none, adapter)`."""
    if not getattr(a, "run", None):
        ws = Path(a.repo).resolve() if getattr(a, "repo", None) else None
        trace = Path(a.session_log).resolve() if getattr(a, "session_log", None) else (
            Path(a.trace).resolve() if getattr(a, "trace", None) else None
        )
        skill = Path(a.skill).resolve() if getattr(a, "skill", None) else None
        lbl = ws.name if ws else (trace.stem if trace else "standalone")
        return [(lbl, ws, trace, skill, None, None)]
    run = Path(a.run).resolve()
    cfg = load(run)
    if getattr(a, "reference", False):
        ws = Path(cfg["reference_workspace"]).resolve() if cfg.get("reference_workspace") else None
        trace = Path(cfg["reference_log"]).resolve() if cfg.get("reference_log") else None
        skill = Path(a.skill).resolve() if getattr(a, "skill", None) else ((run / "skill") if (run / "skill" / "SKILL.md").is_file() else None)
        return [(f"{run.name}/reference", ws, trace, skill, run / "reference" / "evidence", None)]
    n = resolve_iter(run, getattr(a, "iter", None))
    if n is None:
        raise SystemExit(f"no iterations found in {run} (pass --reference or --repo/--session-log for standalone mode)")
    ts = trial_dirs(run, n)
    if getattr(a, "trial", None):
        ts = [t for t in ts if t.name == f"t{a.trial}"]
        if not ts:
            raise SystemExit(f"trial t{a.trial} not found in {iter_dir(run, n)}")
    it_skill = iter_dir(run, n) / "skill"
    out = []
    for t in ts:
        skill = Path(a.skill).resolve() if getattr(a, "skill", None) else (it_skill if (it_skill / "SKILL.md").is_file() else None)
        out.append((f"{run.name}/i{n:02d}/{t.name}", t / "workspace", t / "trace" / "session.jsonl", skill, t / "evidence", cfg.get("adapter")))
    return out


def cmd_audit_tokens(a):
    """Run or print token-audit mini-skill on a distill run or standalone --trace."""
    targets = _resolve_audit_targets(a)
    results = []
    for lbl, ws, trace, _skill, ev, adapter in targets:
        if ev is not None and (ev / "token_audit.json").exists() and not getattr(a, "refresh", False):
            ta = json.loads((ev / "token_audit.json").read_text())
        else:
            if getattr(a, "usage", None) and Path(a.usage).is_file():
                u = json.loads(Path(a.usage).read_text())
            elif ev is not None and (ev / "usage.json").exists():
                u = json.loads((ev / "usage.json").read_text())
            else:
                u = session_costs.summarize_usage(trace, adapter=adapter, workspace=ws)
            ta = token_audit.audit_session(trace, usage=u, label=lbl)
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "token_audit.json").write_text(json.dumps(ta, indent=2) + "\n")
                (ev / "token_audit.md").write_text(token_audit.render_audit_markdown(ta, for_agent=True))
        results.append(ta)
        if not getattr(a, "json", False):
            print(token_audit.render_audit_markdown(ta, for_agent=bool(getattr(a, "for_agent", False))))
    if getattr(a, "json", False):
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))


def cmd_audit_scripts(a):
    """Run session-skill-eval script-coverage & ad-hoc bypass audit on a run or standalone --session-log."""
    sa_mod = _load_mini_skill("audit_session", SESSION_AUDIT_SCRIPT)
    targets = _resolve_audit_targets(a)
    results = []
    for _lbl, _ws, trace, skill, ev, _adapter in targets:
        if ev is not None and (ev / "script_audit.json").exists() and not getattr(a, "refresh", False) and not getattr(a, "skill", None):
            sa = json.loads((ev / "script_audit.json").read_text())
        else:
            if trace is None or not trace.is_file():
                raise SystemExit("audit-scripts requires a session log (pass a run with traces, --reference, or --session-log)")
            sa = sa_mod.audit_session(trace, skill_path=skill)
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "script_audit.json").write_text(json.dumps(sa, indent=2) + "\n")
                (ev / "script_audit.md").write_text(sa_mod.render_markdown(sa))
        results.append(sa)
        if not getattr(a, "json", False):
            if sa.get("skipped"):
                print(f"script audit skipped: {sa.get('reason')}")
            else:
                print(sa_mod.render_markdown(sa))
    if getattr(a, "json", False):
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))


def cmd_audit_kb(a):
    """Run memory-kb-audit (6-pillar DB audit or greenfield schema evaluation) on a run or standalone --repo."""
    kb_mod = _load_mini_skill("audit_memory_kb", MEMORY_KB_AUDIT_SCRIPT)
    targets = _resolve_audit_targets(a)
    results = []
    any_error = False
    for _lbl, ws, trace, _skill, ev, _adapter in targets:
        if ws is None or not ws.is_dir():
            raise SystemExit("audit-kb requires a workspace/repo directory (pass a run or --repo <dir>)")
        if ev is not None and (ev / "memory_kb_audit.json").exists() and not getattr(a, "refresh", False) and not getattr(a, "config", None):
            kb = json.loads((ev / "memory_kb_audit.json").read_text())
        else:
            kb = _run_kb_audit(ws, trace=trace, config_path=getattr(a, "config", None))
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "memory_kb_audit.json").write_text(json.dumps(kb, indent=2) + "\n")
                (ev / "memory_kb_audit.md").write_text(kb_mod.render_markdown(kb, for_agent=True))
        if not kb.get("ok"):
            any_error = True
        results.append(kb)
        if not getattr(a, "json", False):
            print(kb_mod.render_markdown(kb, for_agent=bool(getattr(a, "for_agent", False))))
    if getattr(a, "json", False):
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    if getattr(a, "fail_on_error", False) and any_error:
        raise SystemExit(1)


def cmd_validate_skill(a):
    """Run session-skill-eval contract validator on a distill run's skill or standalone --skill dir."""
    val_mod = _load_mini_skill("validate_skill", VALIDATE_SKILL_SCRIPT)
    expected_name = getattr(a, "expected_name", None)
    forbid_list = list(getattr(a, "forbid", None) or [])
    if getattr(a, "skill", None):
        skill_dir = Path(a.skill).resolve()
        repo_root = Path(a.repo_root).resolve() if getattr(a, "repo_root", None) else None
    elif getattr(a, "run", None):
        cand = Path(a.run).resolve()
        if (cand / "SKILL.md").is_file() and not (cand / "run.json").is_file():
            skill_dir = cand
            repo_root = Path(a.repo_root).resolve() if getattr(a, "repo_root", None) else None
        else:
            run = cand
            cfg = load(run)
            it_arg = getattr(a, "iter", None)
            skill_dir = (iter_dir(run, it_arg) / "skill") if it_arg is not None else (run / "skill")
            if expected_name is None and cfg.get("name"):
                expected_name = cfg["name"]
            for tok in (cfg.get("forbid_patterns") or []):
                if tok not in forbid_list:
                    forbid_list.append(tok)
            if getattr(a, "repo_root", None):
                repo_root = Path(a.repo_root).resolve()
            elif (cfg.get("base") or {}).get("kind") == "git":
                repo_root = Path(cfg["base"]["path"]).resolve()
            else:
                repo_root = skill_dir
    else:
        raise SystemExit("validate-skill requires either <run> or --skill <dir>")
    forbid_file = Path(a.forbid_file).resolve() if getattr(a, "forbid_file", None) else None
    res = val_mod.validate_skill(
        skill_dir,
        repo_root=repo_root,
        max_lines=int(getattr(a, "max_lines", 220)),
        expected_name=expected_name,
        forbid_patterns=forbid_list,
        forbid_file=forbid_file,
        check_default_leaks=not bool(getattr(a, "no_default_leaks", False)),
        python_exe=sys.executable,
        check_cli_help=not bool(getattr(a, "skip_cli_help", False)),
    )
    if getattr(a, "json", False):
        print(json.dumps(res, indent=2))
    else:
        print(val_mod.render_markdown(res))
    if not res["ok"]:
        raise SystemExit(1)


def cmd_audit_all(a):
    """Run all three analysis mini-skills (token-audit, session-skill-eval, memory-kb-audit) together."""
    sa_mod = _load_mini_skill("audit_session", SESSION_AUDIT_SCRIPT)
    kb_mod = _load_mini_skill("audit_memory_kb", MEMORY_KB_AUDIT_SCRIPT)
    targets = _resolve_audit_targets(a)
    refresh = bool(getattr(a, "refresh", False))
    bundle = []
    any_kb_error = False
    for lbl, ws, trace, skill, ev, adapter in targets:
        if ev is not None and not refresh and (ev / "token_audit.json").is_file():
            ta = json.loads((ev / "token_audit.json").read_text())
        else:
            u = session_costs.summarize_usage(trace, adapter=adapter, workspace=ws)
            ta = token_audit.audit_session(trace, usage=u, label=lbl)
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "token_audit.json").write_text(json.dumps(ta, indent=2) + "\n")
                (ev / "token_audit.md").write_text(token_audit.render_audit_markdown(ta, for_agent=True))
        if ev is not None and not refresh and not getattr(a, "skill", None) and (ev / "script_audit.json").is_file():
            sa = json.loads((ev / "script_audit.json").read_text())
        else:
            sa = _run_script_audit(trace, skill_dir=skill)
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "script_audit.json").write_text(json.dumps(sa, indent=2) + "\n")
                if not sa.get("skipped"):
                    (ev / "script_audit.md").write_text(sa_mod.render_markdown(sa))
        if ev is not None and not refresh and not getattr(a, "config", None) and (ev / "memory_kb_audit.json").is_file():
            kb = json.loads((ev / "memory_kb_audit.json").read_text())
        else:
            kb = _run_kb_audit(ws, trace=trace, config_path=getattr(a, "config", None)) if (ws and ws.is_dir()) else None
            if ev is not None and kb is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "memory_kb_audit.json").write_text(json.dumps(kb, indent=2) + "\n")
                (ev / "memory_kb_audit.md").write_text(kb_mod.render_markdown(kb, for_agent=True))
        if ev is not None and not refresh and (ev / "script_edits.json").is_file():
            se = json.loads((ev / "script_edits.json").read_text())
        else:
            se, se_patch = _inspect_script_edits(ws) if (ws and ws.is_dir()) else ({"has_edits": False, "count": 0, "requires_teacher_review": False, "files": []}, "")
            if ev is not None:
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "script_edits.json").write_text(json.dumps(se, indent=2) + "\n")
                if se.get("has_edits") and se_patch:
                    (ev / "script_edits.patch").write_text(se_patch)
        if kb is not None and not kb.get("ok"):
            any_kb_error = True
        bundle.append({"label": lbl, "token_audit": ta, "script_audit": sa, "script_edits": se, "memory_kb_audit": kb})
        if not getattr(a, "json", False):
            print(f"# Unified Analysis Rollup: `{lbl}`\n")
            print(f"- **Tokens:** `{token_audit.format_audit_one_liner(ta)}`")
            if not sa.get("skipped"):
                print(f"- **Scripts:** `{sa_mod.format_audit_one_liner(sa)}`")
            else:
                print(f"- **Scripts:** skipped ({sa.get('reason')})")
            if se.get("has_edits"):
                print(f"- **Student Script Edits:** `{_format_script_edits_one_liner(se)}`")
                if ev is not None and (ev / "script_edits.patch").exists():
                    print(f"  - Patch: `{ev / 'script_edits.patch'}`")
                print("  - **Action Required:** Inspect the patch and decide whether to `upstream` (fix + unit-test + commit), `redesign` generically, `reject` (unsafe/overfit workaround), or `no_change`, then pass `--script-fix-eval` to `distill.py verdict`.")
            if kb is not None:
                print(f"- **Memory/KB:** `{kb_mod.format_audit_one_liner(kb)}`")
            else:
                print("- **Memory/KB:** skipped (no workspace/repo directory)")
            print()
            print(token_audit.render_audit_markdown(ta, for_agent=bool(getattr(a, "for_agent", False))))
            if not sa.get("skipped"):
                print(sa_mod.render_markdown(sa))
            if kb is not None:
                print(kb_mod.render_markdown(kb, for_agent=bool(getattr(a, "for_agent", False))))
    if getattr(a, "json", False):
        print(json.dumps(bundle[0] if len(bundle) == 1 else bundle, indent=2))
    if getattr(a, "fail_on_error", False) and any_kb_error:
        raise SystemExit(1)


def ledger_add(run, row):
    with open(Path(run) / "ledger.jsonl", "a") as f:
        f.write(json.dumps({"at": now(), **row}) + "\n")


def _check_verdict_gates(run: Path, n: int, t: Path, verdict: str, *, script_fix_eval: str | None = None) -> dict:
    cfg = load(run) if (run / "run.json").is_file() else {}
    se_path = t / "evidence" / "script_edits.json"
    if se_path.is_file():
        se = json.loads(se_path.read_text())
    elif (t / "workspace").is_dir():
        se, _ = _inspect_script_edits(t / "workspace", script_dirs=cfg.get("script_edit_dirs"))
    else:
        se = {"has_edits": False, "count": 0, "requires_teacher_review": False, "files": []}
    if se.get("requires_teacher_review") and not script_fix_eval:
        edited = ", ".join(f["path"] for f in (se.get("files") or []))
        patch_hint = t / "evidence" / "script_edits.patch"
        raise SystemExit(
            f"verdict blocked: student modified repo/skill scripts in i{n:02d}/{t.name} ({edited}).\n"
            f"Inspect {patch_hint} (or `git diff` in {t / 'workspace'}) and evaluate whether upstream scripts need updating, "
            "then re-run `distill.py verdict` with `--script-fix-eval upstream|redesign|reject|no_change --script-fix-note \"...\"`."
        )
    iso_path = t / "evidence" / "isolation_audit.json"
    if iso_path.is_file():
        iso = json.loads(iso_path.read_text())
    elif (t / "evidence" / "trace.md").is_file() or (t / "trace" / "session.jsonl").is_file():
        base_repo = Path(cfg["base"]["path"]).resolve() if (cfg.get("base") or {}).get("kind") == "git" else None
        iso = _audit_workspace_isolation(
            ws=t / "workspace",
            trace_md=(t / "evidence" / "trace.md") if (t / "evidence" / "trace.md").is_file() else None,
            trace_raw=(t / "trace" / "session.jsonl") if (t / "trace" / "session.jsonl").is_file() else None,
            run_dir=run,
            base_repo=base_repo,
            mask_dirs=cfg.get("mask_dirs"),
        )
    else:
        iso = {"ok": True, "violation_count": 0}
    if not iso.get("ok", True) and verdict in ("match", "close"):
        raise SystemExit(
            f"verdict blocked: i{n:02d}/{t.name} has {iso.get('violation_count')} workspace-isolation violation(s) "
            f"(see {iso_path}). Escaped/contaminated trials cannot be recorded as `{verdict}`; record as `broken` or `miss`."
        )
    return se


def cmd_verdict(a):
    run = Path(a.run).resolve()
    arm = getattr(a, "arm", None) or iter_arm(run, a.iter)
    crit_eval = None
    if getattr(a, "criteria", None):
        raw_c = str(a.criteria).strip()
        if Path(raw_c).is_file():
            c_map = json.loads(Path(raw_c).read_text())
        else:
            c_map = json.loads(raw_c)
        spec = blind_judge.load_acceptance_criteria(run)
        crit_eval = blind_judge.score_criteria(spec, c_map)
    score = a.score
    if score is None:
        if crit_eval is not None and crit_eval.get("score") is not None:
            score = crit_eval["score"]
        else:
            raise SystemExit("verdict requires --score or --criteria")
    trial_nums = []
    if getattr(a, "trials", None):
        trial_nums = [int(x.strip().lstrip("t")) for x in str(a.trials).split(",") if x.strip()]
    elif getattr(a, "trial", None) is not None:
        trial_nums = [int(a.trial)]
    else:
        raise SystemExit("verdict requires --trial K or --trials 1,2,3")
    script_fix_eval = getattr(a, "script_fix_eval", None)
    for k in trial_nums:
        t = iter_dir(run, a.iter) / f"t{k}"
        t.mkdir(parents=True, exist_ok=True)
        se = _check_verdict_gates(run, a.iter, t, a.verdict, script_fix_eval=script_fix_eval)
        row = {
            "kind": "verdict",
            "iter": a.iter,
            "trial": k,
            "arm": arm,
            "judge": getattr(a, "judge", "teacher") or "teacher",
            "verdict": a.verdict,
            "score": float(score),
            "criteria_eval": crit_eval,
            "first_divergence": a.divergence or "",
            "note": a.note or "",
            "fix": a.fix or "",
            "script_edits_paths": [f["path"] for f in (se.get("files") or [])],
            "script_fix_eval": script_fix_eval,
            "script_fix_note": getattr(a, "script_fix_note", None) or "",
        }
        (t / "verdict.json").write_text(json.dumps(row, indent=2) + "\n")
        ledger_add(run, row)
        print(f"recorded i{a.iter:02d}/t{k} ({arm}): {a.verdict} {score}")


def cmd_blind_pack(a):
    """Generate anonymized A/B judge packets for an iteration (trial vs reference or previous iter)."""
    run = Path(a.run).resolve()
    n = resolve_iter(run, a.iter)
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    res = blind_judge.build_blind_packets(run, n, against=a.against, seed=int(a.seed))
    if getattr(a, "json", False):
        print(json.dumps(res, indent=2))
    else:
        print(f"blind packets ready ({len(res['packets'])}): {res['out_dir']}")
        for p in res["packets"]:
            print(f"  - {p}")
        print(f"  (keep secret key away from judge: {res['key_path']})")


def cmd_blind_resolve(a):
    """Unblind independent judge judgements using blind_key.json and optionally record verdicts."""
    run = Path(a.run).resolve()
    n = resolve_iter(run, a.iter)
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    res = blind_judge.resolve_blind_judgements(
        run, n, Path(a.judgements).resolve(), judge_name=a.judge or "blind-judge"
    )
    if getattr(a, "record", False):
        arm = iter_arm(run, n)
        for row in res["resolved"]:
            t = iter_dir(run, n) / row["trial_name"]
            t.mkdir(parents=True, exist_ok=True)
            se = _check_verdict_gates(run, n, t, str(row.get("verdict") or ""), script_fix_eval=getattr(a, "script_fix_eval", None))
            vrow = {k: v for k, v in row.items() if k != "trial_name"}
            vrow["arm"] = arm
            vrow["script_edits_paths"] = [f["path"] for f in (se.get("files") or [])]
            vrow["script_fix_eval"] = getattr(a, "script_fix_eval", None)
            (t / "verdict.json").write_text(json.dumps(vrow, indent=2) + "\n")
            ledger_add(run, vrow)
    if getattr(a, "json", False):
        print(json.dumps(res, indent=2))
    else:
        for r in res["resolved"]:
            print(f"i{n:02d}/{r['trial_name']} [{r['blind_id']}]: {r['verdict']} ({r['score']}) pref={r['blind_preference']}")
        if res.get("human_agreement"):
            ag = res["human_agreement"]
            print(f"judge-vs-human agreement: {ag['agreed']} (human={ag['human_decision']}, judge_all_match={ag['judge_all_match']})")


def cmd_eval_triggers(a):
    """Run session-skill-eval trigger/routing evaluation against a skill's YAML frontmatter."""
    et_mod = _load_mini_skill("eval_triggers", EVAL_TRIGGERS_SCRIPT)
    if getattr(a, "skill", None):
        skill_dir = Path(a.skill).resolve()
    elif getattr(a, "run", None):
        run = Path(a.run).resolve()
        n = getattr(a, "iter", None)
        skill_dir = (iter_dir(run, n) / "skill") if n is not None else (run / "skill")
    else:
        raise SystemExit("eval-triggers requires either <run> or --skill <dir>")
    rep = et_mod.evaluate_triggers(
        skill_dir,
        Path(a.cases).resolve(),
        skills_dir=Path(a.skills_dir).resolve() if getattr(a, "skills_dir", None) else None,
        siblings=[Path(p).resolve() for p in (getattr(a, "sibling", None) or [])],
        mode=a.mode,
        threshold=float(a.threshold),
        runner_cmd=a.runner_cmd,
        min_f1=a.min_f1,
        max_fpr=a.max_fpr,
    )
    rendered = (json.dumps(rep, indent=2) + "\n") if getattr(a, "json", False) else et_mod.render_markdown(rep)
    if getattr(a, "out", None):
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(rendered)
    else:
        sys.stdout.write(rendered)
    if not rep["ok"]:
        raise SystemExit(1)


def rows(run):
    p = Path(run) / "ledger.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _collect_run_usages(run):
    run = Path(run).resolve()
    cfg = load(run)
    entries = []
    ref_uj = run / "reference" / "evidence" / "usage.json"
    if ref_uj.exists():
        entries.append(("reference", json.loads(ref_uj.read_text())))
    elif cfg.get("reference_log") and Path(cfg["reference_log"]).is_file():
        entries.append(("reference", session_costs.summarize_usage(Path(cfg["reference_log"]))))
    for n in all_iters(run):
        it_p = iter_dir(run, n)
        arm = iter_arm(run, n)
        tag = f"i{n:02d}[{arm}]" if arm == "baseline" else f"i{n:02d}"
        for t in trial_dirs(run, n):
            uj = t / "evidence" / "usage.json"
            if uj.exists():
                u = json.loads(uj.read_text())
            else:
                u = session_costs.summarize_usage(t / "trace" / "session.jsonl", adapter=cfg.get("adapter"), workspace=t / "workspace")
            entries.append((f"{tag}/{t.name}", u))
    return entries


def _collect_iter_stats(run):
    """Return `(iter_stats_rows, baseline_lift_or_none)` across all iterations of `run`."""
    run = Path(run).resolve()
    cfg = load(run)
    budgets = cfg.get("budgets") or {}
    iter_stats_rows = []
    latest_baseline = None
    latest_candidate = None

    for n in all_iters(run):
        arm = iter_arm(run, n)
        recs = []
        for t in trial_dirs(run, n):
            v = json.loads((t / "verdict.json").read_text()) if (t / "verdict.json").is_file() else {}
            ev = t / "evidence"
            summ = json.loads((ev / "summary.json").read_text()) if (ev / "summary.json").is_file() else {}
            u = summ.get("usage") or (json.loads((ev / "usage.json").read_text()) if (ev / "usage.json").is_file() else {})
            in_tok = u.get("input_tokens")
            out_tok = u.get("output_tokens")
            tot_tok = (int(in_tok or 0) + int(out_tok or 0)) if (in_tok is not None or out_tok is not None) else None
            wall_s = (
                summ.get("active_wall_seconds")
                if summ.get("active_wall_seconds") is not None
                else (summ.get("wall_seconds") if summ.get("wall_seconds") is not None else bench_stats.parse_wall_seconds(t))
            )
            b_chk = summ.get("budget_check")
            if b_chk is None:
                b_chk = bench_stats.evaluate_budget(budgets, usage=u, wall_seconds=wall_s)
            ver = summ.get("verifier") or {}
            recs.append(
                {
                    "trial": t.name,
                    "verdict": v.get("verdict"),
                    "score": v.get("score"),
                    "checks_exit": summ.get("checks_exit"),
                    "reward": ver.get("reward"),
                    "total_tokens": tot_tok,
                    "cost_usd": u.get("cost_usd"),
                    "wall_s": wall_s,
                    "budget_ok": bool(b_chk.get("ok", True)),
                }
            )
        st = bench_stats.compute_iter_stats(recs, arm=arm)
        iter_stats_rows.append((n, st))
        if arm == "baseline":
            latest_baseline = st
        else:
            latest_candidate = st

    lift = bench_stats.compute_baseline_lift(latest_baseline, latest_candidate) if (latest_baseline and latest_candidate) else None
    return iter_stats_rows, lift


def cmd_ledger(a):
    print(f"{'iter':>4} {'trial':>5} {'arm':9} {'verdict':8} {'score':>5}  first divergence / note")
    for r in rows(a.run):
        if r["kind"] == "verdict":
            arm = r.get("arm", "candidate")
            print(f"{r['iter']:>4} {r['trial']:>5} {arm:9} {r['verdict']:8} {r['score']:>5}  {r['first_divergence'] or r['note']}"[:200])
        else:
            print(f"user decision on iter {r.get('iter')}: {r.get('decision')}  {r.get('note', '')}")
    iter_stats_rows, lift = _collect_iter_stats(a.run)
    if iter_stats_rows:
        print("\nReliability & Efficiency (pass@k / pass^k):")
        print(bench_stats.render_iter_stats_markdown(iter_stats_rows))
    if lift:
        print("\nBaseline vs. Skill Lift (A/B):")
        print(bench_stats.render_lift_markdown(lift))
    entries = _collect_run_usages(a.run)
    if entries:
        print("\nTokens & Cost (API pricing):")
        print(session_costs.render_usage_markdown(entries))


def imgs(d):
    return sorted([*Path(d).glob("*.png"), *Path(d).glob("*.jpg")]) if Path(d).exists() else []


def cmd_report(a):
    run = Path(a.run).resolve()
    cfg = load(run)
    n = resolve_iter(run, a.iter)
    if n is None:
        raise SystemExit(f"no iterations found in {run}")
    arm = iter_arm(run, n)
    e = html.escape
    ref_ev = run / "reference" / "evidence"

    def panel(title, ev, extra=""):
        pics = "".join(f'<figure><img src="{e(os.path.relpath(p, run))}"><figcaption>{e(p.name)}</figcaption></figure>'
                       for p in imgs(ev))
        checks = (ev / "checks.log").read_text(errors="replace")[-3000:] if (ev / "checks.log").exists() else "(no checks.log)"
        files = (ev / "files.txt").read_text()[:3000] if (ev / "files.txt").exists() else ""
        summ = json.loads((ev / "summary.json").read_text()) if (ev / "summary.json").is_file() else {}
        ver = summ.get("verifier") or {}
        crit_html = ""
        if ver.get("criteria"):
            c_rows = "".join(
                f"<tr><td><code>{e(str(c.get('id')))}</code></td><td>{e(str(c.get('name')))}</td>"
                f"<td>{'PASS' if c.get('passed') else 'FAIL'}</td><td>{e(str(c.get('detail', '')))}</td></tr>"
                for c in ver["criteria"]
            )
            crit_html = f"<details open><summary>verifier criteria (reward={e(str(ver.get('reward')))})</summary><table><tr><th>id</th><th>criterion</th><th>status</th><th>detail</th></tr>{c_rows}</table></details>"
        b_chk = summ.get("budget_check") or {}
        b_html = ""
        if b_chk.get("configured") and not b_chk.get("ok"):
            b_msgs = "; ".join(v.get("message", "") for v in (b_chk.get("violations") or []))
            b_html = f"<p><b>Budget Gate FAIL:</b> <code>{e(b_msgs)}</code></p>"
        return (f"<section><h3>{e(title)}</h3>{extra}{b_html}{crit_html}<div class=pics>{pics or '<p>(no screenshots)</p>'}</div>"
                f"<details><summary>checks.log</summary><pre>{e(checks)}</pre></details>"
                f"<details><summary>files</summary><pre>{e(files)}</pre></details></section>")

    trials = []
    for t in trial_dirs(run, n):
        v = json.loads((t / "verdict.json").read_text()) if (t / "verdict.json").exists() else {}
        j_tag = f" ({v['judge']})" if v.get("judge") else ""
        extra = (f"<p><b>{e(v.get('verdict', 'not judged'))}</b>{e(j_tag)} {e(str(v.get('score', '')))} "
                 f"{e(v.get('note', ''))}</p><p>workspace: <code>{e(str(t / 'workspace'))}</code></p>")
        trials.append(panel(f"iteration {n} [{arm}], {t.name} ({state(t)})", t / "evidence", extra))
    led = "".join(f"<tr><td>{r.get('iter')}</td><td>{r.get('trial', '')}</td><td>{e(str(r.get('arm', '')))}</td>"
                  f"<td>{e(str(r.get('verdict', r.get('decision'))))}</td>"
                  f"<td>{e(str(r.get('score', '')))}</td><td>{e(r.get('first_divergence', '') or r.get('note', ''))}</td></tr>"
                  for r in rows(run))
    iter_stats_rows, lift = _collect_iter_stats(run)
    def _fmt_score_sd(st):
        if st.get("mean_score") is None:
            return "n/a"
        if st.get("stdev_score") is not None:
            return f"{st['mean_score']:.2f}±{st['stdev_score']:.2f}"
        return f"{st['mean_score']:.2f}"

    stats_rows_html = "".join(
        f"<tr><td>{it_n}</td><td><code>{e(st.get('arm', 'candidate'))}</code></td><td>{st['passes']}/{st['n_trials']}</td>"
        f"<td>{e(bench_stats._fmt_pct(st.get('pass_rate')))}</td><td>{e(bench_stats._fmt_pct(st.get('pass_at_1')))}</td>"
        f"<td>{e(bench_stats._fmt_pct(st.get('pass_at_k')))}</td><td>{e(bench_stats._fmt_pct(st.get('pass_pow_k')))}</td>"
        f"<td>{e(_fmt_score_sd(st))}</td>"
        f"<td>{e(bench_stats._fmt_num(st.get('p50_tokens'), 0))} / {e(bench_stats._fmt_num(st.get('p95_tokens'), 0))}</td>"
        f"<td>{e(bench_stats._fmt_num(st.get('p50_cost_usd'), 4, prefix='$'))}</td>"
        f"<td>{e(bench_stats._fmt_num(st.get('p50_wall_s'), 1, suffix='s'))}</td>"
        f"<td>{st.get('budget_violations', 0)}</td></tr>"
        for it_n, st in iter_stats_rows
    )
    stats_section = (
        "<h2>Reliability &amp; Efficiency Stats (pass@k / pass^k)</h2><div class=tbl><table>"
        "<tr><th>iter</th><th>arm</th><th>pass</th><th>pass rate</th><th>pass@1</th><th>pass@k</th><th>pass^k</th>"
        "<th>score (mean±sd)</th><th>p50 / p95 tokens</th><th>p50 cost</th><th>p50 wall</th><th>budget fails</th></tr>"
        f"{stats_rows_html}</table></div>"
        if stats_rows_html else ""
    )
    lift_section = bench_stats.render_lift_html(lift) if lift else ""
    usage_entries = _collect_run_usages(run)
    usage_rows = "".join(
        f"<tr><td>{e(lbl)}</td><td>{e((u or {}).get('adapter', 'n/a'))} {e(', '.join((u or {}).get('models') or []))}</td>"
        f"<td>{e(session_costs._fmt_int((u or {}).get('input_tokens')))}</td>"
        f"<td>{e(session_costs._fmt_int((u or {}).get('uncached_input_tokens')))}</td>"
        f"<td>{e(session_costs._fmt_int((u or {}).get('cached_input_tokens')))}</td>"
        f"<td>{e(session_costs._fmt_int((u or {}).get('output_tokens')))}</td>"
        f"<td>{e(session_costs._fmt_int((u or {}).get('reasoning_tokens')))}</td>"
        f"<td>{e(session_costs.format_cost_cell(u))}</td></tr>"
        for lbl, u in usage_entries
    )
    ta_rows = []
    for t in trial_dirs(run, n):
        taj = t / "evidence" / "token_audit.json"
        if not taj.exists():
            continue
        ta = json.loads(taj.read_text())
        fl = ", ".join(f.get("code", f.get("flag", "")) for f in (ta.get("findings") or ta.get("flags") or [])) or "CLEAN"
        top_h = (ta.get("top_hotspots") or [{}])[0]
        top_s = f"{top_h.get('tool') or top_h.get('category', '')}: {top_h.get('out_bytes', 0)}B x{top_h.get('remaining_turns', 0)} ({top_h.get('cmd', '')[:60]})" if top_h else ""
        ta_rows.append(
            f"<tr><td>{e(t.name)}</td><td>{ta.get('commands', '')}</td><td>{ta.get('errors', '')}</td>"
            f"<td>{e(str(ta.get('input_tokens_per_cmd') or 'n/a'))}</td><td>{e(str(ta.get('first_5_output_pct') or 'n/a'))}%</td>"
            f"<td><code>{e(fl)}</code></td><td><code>{e(top_s)}</code></td></tr>"
        )
    ta_section = (
        "<h2>Token Waste &amp; Context-Amplification Audit</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>cmds</th><th>errs</th><th>in/cmd</th><th>first-5 stdout</th><th>waste flags</th><th>top hotspot</th></tr>"
        f"{''.join(ta_rows)}</table></div>"
        if ta_rows else ""
    )
    sa_rows = []
    se_rows = []
    kb_rows = []
    iso_rows = []
    for t in trial_dirs(run, n):
        isoj = t / "evidence" / "isolation_audit.json"
        if isoj.exists():
            iso = json.loads(isoj.read_text())
            iso_rows.append(
                f"<tr><td>{e(t.name)}</td><td><code>{e(str(iso.get('isolation_mode') or 'unknown'))}</code></td>"
                f"<td><b>{'PASS' if iso.get('ok', True) else 'VIOLATION'}</b></td>"
                f"<td>{int(iso.get('violation_count') or 0)}</td></tr>"
            )
        saj = t / "evidence" / "script_audit.json"
        if saj.exists():
            sa = json.loads(saj.read_text())
            if not sa.get("skipped"):
                ov = sa.get("overview") or {}
                ad = sa.get("adhoc_and_repetition") or {}
                cov = (sa.get("skill_coverage") or {}).get("scripts") or []
                unused = sum(1 for r in cov if r.get("status") == "UNUSED")
                herr = sum(1 for r in cov if r.get("status") == "HIGH_ERROR")
                streaks = len((sa.get("friction_and_errors") or {}).get("retry_streaks") or [])
                sa_rows.append(
                    f"<tr><td>{e(t.name)}</td><td>{ov.get('tool_calls', '')}</td><td>{unused}</td><td>{herr}</td>"
                    f"<td>{ad.get('inline_python_c_count', 0)}</td><td>{len(ad.get('likely_adhoc_files') or [])}</td><td>{streaks}</td></tr>"
                )
        sej = t / "evidence" / "script_edits.json"
        if sej.exists():
            se = json.loads(sej.read_text())
            if se.get("has_edits"):
                vj = t / "verdict.json"
                v = json.loads(vj.read_text()) if vj.exists() else {}
                paths = ", ".join(f["path"] for f in (se.get("files") or []))
                se_rows.append(
                    f"<tr><td>{e(t.name)}</td><td><code>{e(paths)}</code></td>"
                    f"<td><b>{e(str(v.get('script_fix_eval') or 'PENDING REVIEW'))}</b></td>"
                    f"<td>{e(str(v.get('script_fix_note') or ''))}</td></tr>"
                )
        kbj = t / "evidence" / "memory_kb_audit.json"
        if kbj.exists():
            kb = json.loads(kbj.read_text())
            mode = kb.get("databank_mode", "existing_db")
            c = kb.get("counts") or {}
            if mode == "greenfield_evaluation":
                gf = kb.get("greenfield_evaluation") or {}
                detail = f"worth={gf.get('worth_creating')} ({gf.get('score')}/{gf.get('max_score')}); tables={', '.join(s['table'] for s in (gf.get('schema_possibilities') or [])) or 'none'}"
            else:
                top_f = (kb.get("findings") or [{}])[0]
                detail = f"{top_f.get('severity', '')} {top_f.get('code', 'CLEAN')}" if top_f else "CLEAN"
            kb_rows.append(
                f"<tr><td>{e(t.name)}</td><td><code>{e(mode)}</code></td><td>{'PASS' if kb.get('ok') else 'FAIL'}</td>"
                f"<td>{c.get('ERROR', 0)} / {c.get('WARN', 0)} / {c.get('INFO', 0)}</td><td><code>{e(detail)}</code></td></tr>"
            )
    sa_section = (
        "<h2>Script Coverage &amp; Ad-Hoc Bypass Audit</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>tool calls</th><th>unused scripts</th><th>high-err scripts</th><th>inline py -c</th><th>adhoc files</th><th>retry streaks</th></tr>"
        f"{''.join(sa_rows)}</table></div>"
        if sa_rows else ""
    )
    se_section = (
        "<h2>Student Script Edits &amp; Teacher Evaluation</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>edited scripts</th><th>teacher decision</th><th>evaluation note</th></tr>"
        f"{''.join(se_rows)}</table></div>"
        if se_rows else ""
    )
    iso_section = (
        "<h2>Workspace Isolation Audit</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>isolation mode</th><th>status</th><th>violations</th></tr>"
        f"{''.join(iso_rows)}</table></div>"
        if iso_rows else ""
    )
    kb_section = (
        "<h2>Memory Databank &amp; Greenfield Schema Audit</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>mode</th><th>status</th><th>E / W / I</th><th>summary / candidate schemas</th></tr>"
        f"{''.join(kb_rows)}</table></div>"
        if kb_rows else ""
    )
    skill_md_path = iter_dir(run, n) / "skill" / "SKILL.md"
    skill = skill_md_path.read_text() if skill_md_path.is_file() else "(baseline no-skill arm: no skill mounted)"
    page = f"""<title>skill-distill report</title><style>
:root{{--bg:#fff;--fg:#111;--muted:#666;--line:#ccc;--code:#f4f4f4}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#111;--fg:#ddd;--muted:#999;--line:#444;--code:#222;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#111;--fg:#ddd;--muted:#999;--line:#444;--code:#222;color-scheme:dark}}
body{{font:14px/1.5 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding-block:16px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));background:var(--bg);color:var(--fg)}}
h1{{font-size:20px}} h2{{font-size:16px;border-bottom:1px solid var(--line);margin-top:28px}} h3{{font-size:14px}}
.pics{{display:flex;flex-wrap:wrap;gap:8px}} figure{{margin:0;width:280px;max-width:100%}} img{{width:100%;border:1px solid var(--line)}}
figcaption{{font-size:12px;color:var(--muted)}} pre,code{{background:var(--code)}} pre{{padding:8px;overflow:auto;max-height:360px;white-space:pre-wrap}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}
.tbl{{overflow-x:auto}} .cols{{display:grid;grid-template-columns:1fr;gap:12px}} @media(min-width:900px){{.cols{{grid-template-columns:1fr 1fr}}}}
</style>
<h1>skill-distill: {e(cfg['name'])}</h1>
<p>student: <code>{e(cfg['adapter'])} / {e(cfg['model'])}</code> · mode: <code>{e(cfg.get('mode', 'live'))}{e('/' + cfg['variant'] if cfg.get('variant') else '')}</code> · iteration {n} ({e(arm)}) · generated {now()}</p>
<p><b>Your call:</b> is the student's session as good as the reference? Record it with
<code>distill.py accept {e(str(run))} --iter {n} --decision pass|fail --note "..."</code></p>
<h2>Task</h2><pre>{e((run / 'prompt.md').read_text())}</pre>
<div class=cols>{panel('reference', ref_ev)}<div>{''.join(trials)}</div></div>
{lift_section}
{stats_section}
<h2>Ledger</h2><div class=tbl><table><tr><th>iter</th><th>trial</th><th>arm</th><th>verdict</th><th>score</th><th>note</th></tr>{led}</table></div>
<h2>Tokens &amp; Cost</h2><div class=tbl><table><tr><th>session</th><th>harness / model</th><th>input</th><th>uncached</th><th>cached</th><th>output</th><th>reasoning</th><th>cost (API)</th></tr>{usage_rows}</table></div>
{ta_section}
{sa_section}
{iso_section}
{se_section}
{kb_section}
<h2>Skill used in iteration {n}</h2><pre>{e(skill)}</pre>
"""
    out = run / "report.html"
    out.write_text(page)
    print(out)


def _update_conversations_manifest(skill_dir):
    """Rebuild `<skill_dir>/conversations/manifest.json` from all archived conversation subdirectories."""
    conv_root = Path(skill_dir).resolve() / "conversations"
    if not conv_root.is_dir():
        return None
    entries = []
    for cdir in sorted(p for p in conv_root.iterdir() if p.is_dir() and (p / "reproducer.json").is_file()):
        rep = json.loads((cdir / "reproducer.json").read_text())
        entries.append(
            {
                "task_id": rep.get("task_id") or cdir.name,
                "role": rep.get("role") or "primary",
                "recorded_at": rep.get("recorded_at"),
                "student": rep.get("student") or "",
                "base_spec": rep.get("base_spec") or "empty",
                "mode": rep.get("mode") or "live",
                "variant": rep.get("variant") or "",
                "has_transcript": bool((cdir / "transcript.jsonl").is_file()),
                "has_atif": bool((cdir / "trace.atif.json").is_file()),
                "has_checks": bool((cdir / "checks.sh").is_file()),
                "has_acceptance": bool((cdir / "acceptance.md").is_file() or (cdir / "acceptance.json").is_file()),
                "source_conversation_id": rep.get("source_conversation_id") or "",
            }
        )
    manifest = {
        "schema": "skill_distill_conversations_manifest_v1",
        "updated_at": now(),
        "skill_dir": str(Path(skill_dir).resolve()),
        "count": len(entries),
        "conversations": entries,
    }
    mpath = conv_root / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _write_conversation_bundle(
    skill_dir,
    *,
    task_id,
    skill_name,
    prompt_path,
    base,
    student="",
    student_args="",
    env=None,
    setup="",
    timeout_min=90,
    mode="live",
    variant="",
    role=None,
    unit_tests="",
    extra_skills=None,
    depends_on=None,
    reference_log=None,
    reference_workspace="",
    acceptance_path=None,
    acceptance_json_path=None,
    checks_path=None,
    reference_md_path=None,
    reference_json_path=None,
    conversation_id="",
    start_line=None,
):
    skill_dir = Path(skill_dir).resolve()
    conv_root = skill_dir / "conversations"
    existing_convs = [p for p in conv_root.iterdir() if p.is_dir() and (p / "reproducer.json").is_file()] if conv_root.is_dir() else []
    resolved_role = role or ("primary" if not existing_convs else "ood")

    conv_dir = conv_root / task_id
    conv_dir.mkdir(parents=True, exist_ok=True)

    for src, dst_name in (
        (prompt_path, "prompt.md"),
        (acceptance_path, "acceptance.md"),
        (acceptance_json_path, "acceptance.json"),
        (checks_path, "checks.sh"),
        (reference_md_path, "reference.md"),
        (reference_json_path, "reference.json"),
    ):
        if src and Path(src).is_file():
            shutil.copy2(src, conv_dir / dst_name)
            if dst_name == "checks.sh":
                (conv_dir / dst_name).chmod(0o755)

    has_transcript = False
    if reference_log and Path(reference_log).is_file():
        shutil.copy2(reference_log, conv_dir / "transcript.jsonl")
        has_transcript = True
        if not (conv_dir / "reference.md").is_file():
            sh([sys.executable, str(EXTRACT), str(conv_dir / "transcript.jsonl"),
                "-o", str(conv_dir / "reference.md"),
                "--json", str(conv_dir / "reference.json"),
                "--atif", str(conv_dir / "trace.atif.json")])
        elif not (conv_dir / "trace.atif.json").is_file():
            sh([sys.executable, str(EXTRACT), str(conv_dir / "transcript.jsonl"),
                "--atif", str(conv_dir / "trace.atif.json")])

    base = base or {"kind": "empty"}
    base_spec = "empty" if base.get("kind") == "empty" else f"{base.get('path', '.')}@{base.get('ref', 'HEAD')}"
    reproducer = {
        "recorded_at": now(),
        "task_id": task_id,
        "skill_name": skill_name,
        "role": resolved_role,
        "mode": mode,
        "variant": variant,
        "unit_tests": unit_tests,
        "extra_skills": list(extra_skills or []),
        "depends_on": list(depends_on or []),
        "source_conversation_id": conversation_id,
        "transcript_start_line": start_line,
        "student": student,
        "student_args": student_args,
        "env": dict(env or {}),
        "base": base,
        "base_spec": base_spec,
        "setup": setup,
        "timeout_min": timeout_min,
        "reference_workspace": str(reference_workspace or ""),
        "has_transcript": has_transcript,
        "prompt": (conv_dir / "prompt.md").read_text() if (conv_dir / "prompt.md").is_file() else "",
    }
    (conv_dir / "reproducer.json").write_text(json.dumps(reproducer, indent=2) + "\n")

    ref_flag_line = '  --reference "$DIR/transcript.jsonl" \\\n' if has_transcript else ""
    rerun = f"""#!/usr/bin/env bash
set -euo pipefail
# Rerun distillation from this archived conversation + reproducer bundle.
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_RUN="${{1:-runs/{task_id}-rerun}}"
DISTILL_PY="${{DISTILL_PY:-{HERE / 'distill.py'}}}"
python3 "$DISTILL_PY" init "$OUT_RUN" \\
  --name {json.dumps(skill_name)} \\
  --prompt "$DIR/prompt.md" \\
  --student {json.dumps(student or 'omp:local/model')} \\
  --base {json.dumps(base_spec)} \\
  --role {json.dumps(resolved_role)} \\
  --setup {json.dumps(setup)} \\
  --seed-skill "$DIR/../.." \\
{ref_flag_line}  --timeout-min {timeout_min} \\
  --force
cp "$DIR/acceptance.md" "$OUT_RUN/acceptance.md" 2>/dev/null || true
cp "$DIR/acceptance.json" "$OUT_RUN/acceptance.json" 2>/dev/null || true
cp "$DIR/checks.sh" "$OUT_RUN/checks.sh" 2>/dev/null || true
chmod +x "$OUT_RUN/checks.sh" 2>/dev/null || true
echo "Initialized rerun at $OUT_RUN"
"""
    rerun_path = conv_dir / "rerun.sh"
    rerun_path.write_text(rerun)
    rerun_path.chmod(0o755)
    _update_conversations_manifest(skill_dir)
    return conv_dir


def record_conversation(run, skill_dir, task_id=None, conversation_id="", start_line=None, role=None):
    """Archive reference conversation thread and reproducer state into <skill_dir>/conversations/<task_id>/."""
    run = Path(run).resolve()
    cfg = load(run)
    tid = task_id or run.name
    return _write_conversation_bundle(
        skill_dir,
        task_id=tid,
        skill_name=cfg.get("name", tid),
        prompt_path=run / "prompt.md",
        base=cfg.get("base") or {"kind": "empty"},
        student=f"{cfg.get('adapter', '')}:{cfg.get('model', '')}",
        student_args=cfg.get("student_args", ""),
        env=cfg.get("env", {}),
        setup=cfg.get("setup", ""),
        timeout_min=cfg.get("timeout_min", 90),
        mode=cfg.get("mode", "live"),
        variant=cfg.get("variant", ""),
        role=role or cfg.get("role"),
        unit_tests=cfg.get("unit_tests", ""),
        extra_skills=cfg.get("extra_skills", []),
        depends_on=cfg.get("depends_on", []),
        reference_log=Path(cfg["reference_log"]) if cfg.get("reference_log") else None,
        reference_workspace=cfg.get("reference_workspace", ""),
        acceptance_path=run / "acceptance.md",
        acceptance_json_path=run / "acceptance.json",
        checks_path=run / "checks.sh",
        reference_md_path=run / "reference" / "reference.md",
        reference_json_path=run / "reference" / "reference.json",
        conversation_id=conversation_id or cfg.get("source_conversation_id", ""),
        start_line=start_line if start_line is not None else cfg.get("transcript_start_line"),
    )


def cmd_record(a):
    run = Path(a.run).resolve()
    dest = Path(a.dest) if a.dest else (run / "skill")
    conv_dir = record_conversation(run, dest, task_id=a.task_id, conversation_id=a.conversation_id or "",
                                   start_line=a.start_line, role=getattr(a, "role", None))
    print(f"recorded conversation & reproducer state -> {conv_dir}")


def cmd_add_conversation(a):
    """Add a new real-world OOD/regression conversation to an already-distilled skill."""
    skill_dir = Path(a.skill).resolve()
    if not (skill_dir / "SKILL.md").is_file():
        raise SystemExit(f"skill directory missing SKILL.md: {skill_dir}")
    if getattr(a, "from_run", None):
        conv_dir = record_conversation(
            Path(a.from_run),
            skill_dir,
            task_id=a.task_id,
            conversation_id=a.conversation_id or "",
            start_line=a.start_line,
            role=a.role or "ood",
        )
        print(f"added conversation from run -> {conv_dir}")
        return
    if not a.task_id or not a.prompt:
        raise SystemExit("add-conversation requires either --from-run <run> or (--task-id <id> and --prompt <file>)")
    if a.base == "empty":
        base = {"kind": "empty"}
    else:
        path, _, ref = a.base.partition("@")
        path = str(Path(path).resolve())
        ref = ref or sh(["git", "rev-parse", "HEAD"], cwd=path).stdout.strip()
        base = {"kind": "git", "path": path, "ref": ref}
    conv_dir = _write_conversation_bundle(
        skill_dir,
        task_id=a.task_id,
        skill_name=skill_dir.name,
        prompt_path=Path(a.prompt).resolve(),
        base=base,
        student=a.student or "",
        setup=a.setup or "",
        timeout_min=float(a.timeout_min),
        mode=a.mode,
        variant=a.variant or "",
        role=a.role or "ood",
        reference_log=Path(a.reference).resolve() if a.reference else None,
        reference_workspace=str(Path(a.reference_workspace).resolve()) if a.reference_workspace else "",
        acceptance_path=Path(a.acceptance).resolve() if a.acceptance else None,
        acceptance_json_path=Path(a.acceptance_json).resolve() if getattr(a, "acceptance_json", None) else None,
        checks_path=Path(a.checks).resolve() if a.checks else None,
        conversation_id=a.conversation_id or "",
        start_line=a.start_line,
    )
    print(f"added real-world conversation ({a.role or 'ood'}) -> {conv_dir}")


def cmd_list_conversations(a):
    """List all archived real-world conversations attached to a skill."""
    skill_dir = Path(a.skill).resolve()
    manifest = _update_conversations_manifest(skill_dir)
    if manifest is None:
        manifest = {"schema": "skill_distill_conversations_manifest_v1", "skill_dir": str(skill_dir), "count": 0, "conversations": []}
    if getattr(a, "json", False):
        print(json.dumps(manifest, indent=2))
        return
    convs = manifest["conversations"]
    if not convs:
        print(f"no conversations archived under {skill_dir / 'conversations'}")
        return
    print(f"{'task_id':28} {'role':10} {'mode':8} {'checks':6} {'trace':5} {'student'}")
    for c in convs:
        print(f"{c['task_id']:28} {c['role']:10} {c['mode']:8} {'yes' if c['has_checks'] else 'no':6} {'yes' if c['has_transcript'] else 'no':5} {c['student']}")


def cmd_conversations_suite(a):
    """Generate a runnable suite.json across all real-world conversations attached to a skill."""
    skill_dir = Path(a.skill).resolve()
    manifest = _update_conversations_manifest(skill_dir)
    if not manifest or not manifest["conversations"]:
        raise SystemExit(f"no archived conversations found in {skill_dir / 'conversations'}")
    out_path = Path(a.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    roles_filter = set(a.roles.split(",")) if getattr(a, "roles", None) else None

    cases = []
    for entry in manifest["conversations"]:
        if roles_filter and entry["role"] not in roles_filter:
            continue
        cdir = skill_dir / "conversations" / entry["task_id"]
        rep = json.loads((cdir / "reproducer.json").read_text())
        case = {
            "id": entry["task_id"],
            "name": skill_dir.name,
            "role": entry["role"],
            "mode": rep.get("mode", "live"),
            "variant": rep.get("variant", ""),
            "prompt": os.path.relpath(cdir / "prompt.md", out_path.parent),
            "base": rep.get("base_spec") or "empty",
            "seed_skill": os.path.relpath(skill_dir, out_path.parent),
            "setup": rep.get("setup", ""),
            "timeout_min": rep.get("timeout_min", 60),
        }
        if not a.student and not a.students and rep.get("student"):
            case["student"] = rep["student"]
        if (cdir / "transcript.jsonl").is_file():
            case["reference"] = os.path.relpath(cdir / "transcript.jsonl", out_path.parent)
        if rep.get("reference_workspace") and Path(rep["reference_workspace"]).is_dir():
            case["reference_workspace"] = rep["reference_workspace"]
        if (cdir / "checks.sh").is_file():
            case["checks"] = os.path.relpath(cdir / "checks.sh", out_path.parent)
        if (cdir / "acceptance.md").is_file():
            case["acceptance"] = os.path.relpath(cdir / "acceptance.md", out_path.parent)
        if (cdir / "acceptance.json").is_file():
            case["acceptance_json"] = os.path.relpath(cdir / "acceptance.json", out_path.parent)
        cases.append(case)

    suite_obj = {
        "schema": "skill_distill_suite_v2",
        "skill_dir": os.path.relpath(skill_dir, out_path.parent),
        "runs_dir": a.runs_dir or f"runs_{skill_dir.name}_conversations",
        "defaults": {
            "seed_skill": os.path.relpath(skill_dir, out_path.parent),
        },
        "cases": cases,
    }
    if a.student:
        suite_obj["defaults"]["student"] = a.student
    if a.students:
        suite_obj["students"] = list(a.students)
    out_path.write_text(json.dumps(suite_obj, indent=2) + "\n")
    print(f"wrote multi-conversation suite ({len(cases)} real-world trace(s)) -> {out_path}")


def cmd_export_harbor(a):
    """Export a run, archived conversation, or all conversations of a skill into Harbor task package(s)."""
    out_dir = Path(a.out).resolve()
    if getattr(a, "skill", None):
        res = harbor_export.export_skill_conversations_to_harbor(
            Path(a.skill).resolve(),
            out_dir,
            include_skill=bool(a.include_skill),
            base_image=a.base_image,
            copy_workspace=not bool(a.no_copy_workspace),
        )
    elif getattr(a, "source", None):
        res = harbor_export.export_task_to_harbor(
            Path(a.source).resolve(),
            out_dir,
            skill_dir=Path(a.skill_dir).resolve() if getattr(a, "skill_dir", None) else None,
            include_skill=bool(a.include_skill),
            base_image=a.base_image,
            copy_workspace=not bool(a.no_copy_workspace),
        )
    else:
        raise SystemExit("export-harbor requires either <source> (run or conversation dir) or --skill <skill_dir>")
    if getattr(a, "json", False):
        print(json.dumps(res, indent=2))
    else:
        if "tasks_count" in res:
            print(f"exported {res['tasks_count']} Harbor task(s) -> {out_dir}")
        else:
            print(f"exported Harbor task '{res['task_id']}' -> {out_dir}")


def cmd_accept(a):
    run = Path(a.run).resolve()
    ledger_add(run, {"kind": "decision", "iter": a.iter, "decision": a.decision, "note": a.note or ""})
    if a.decision == "pass":
        dest = run / "final" / load(run)["name"]
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(iter_dir(run, a.iter) / "skill", dest)
        conv_dir = record_conversation(run, dest)
        print(f"accepted; skill copied to {dest} (conversation archived in {conv_dir})")
    else:
        print("recorded fail; revise skill/ and start the next iteration")


_CHECKS_TMP_RE = re.compile(r"""(?<!\$)(?:>>?\s*|--out(?:put)?[=\s]+|open\(\s*["']|Path\(\s*["']|tee\s+(?:-a\s+)?)["']?/tmp/[A-Za-z0-9_./-]+""")


def _lint_checks_script(checks_p: Path) -> list[str]:
    """Flag hardcoded /tmp/ write paths in checks.sh that can collide across parallel evidence runs."""
    if not checks_p.is_file():
        return []
    issues = []
    for lineno, raw in enumerate(checks_p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if _CHECKS_TMP_RE.search(s):
            issues.append(f"L{lineno}: hardcoded /tmp/ write ({s[:100]}); write to \"$OUT\" or \"${{TMPDIR}}\" instead")
    return issues


def _run_status_detail(dep_run: Path) -> dict:
    """Inspect a run's pass/pilot/running/unjudged status and cost summary."""
    if not (dep_run / "run.json").exists():
        return {"ok": False, "confirmed": False, "gate": "UNINIT", "detail": "missing run.json", "running": 0, "unjudged": None}
    rs = rows(dep_run)
    iters = all_iters(dep_run)
    running_cnt = 0
    latest_iter = max(iters) if iters else None
    latest_unjudged = None
    if latest_iter is not None:
        ts = trial_dirs(dep_run, latest_iter)
        running_cnt = sum(1 for t in ts if state(t) in ("running", "pending"))
        if ts and any(not (t / "verdict.json").is_file() for t in ts):
            latest_unjudged = latest_iter

    for r in reversed(rs):
        if r.get("kind") == "decision":
            passed = (r.get("decision") == "pass")
            return {
                "ok": passed,
                "confirmed": passed,
                "gate": "PASS" if passed else "OPEN",
                "detail": f"decision={r.get('decision')} (iter {r.get('iter')})",
                "running": running_cnt,
                "unjudged": latest_unjudged,
            }
    verdicts = [r for r in rs if r.get("kind") == "verdict" and r.get("arm", "candidate") != "baseline"]
    if not verdicts:
        gate = "RUNNING" if running_cnt else "OPEN"
        det = f"iter {latest_iter}: {running_cnt} active" if running_cnt else (f"unjudged iter {latest_unjudged}" if latest_unjudged is not None else "no verdicts recorded yet")
        return {"ok": False, "confirmed": False, "gate": gate, "detail": det, "running": running_cnt, "unjudged": latest_unjudged}
    last_i = max(int(r["iter"]) for r in verdicts)
    cur = [r for r in verdicts if int(r["iter"]) == last_i]
    matches = sum(1 for r in cur if r.get("verdict") == "match")
    ok = bool(cur) and matches == len(cur)
    confirmed = ok and len(cur) >= 3
    extra = []
    if running_cnt:
        extra.append(f"running={running_cnt} on i{latest_iter:02d}")
    elif latest_unjudged is not None and latest_unjudged > last_i:
        extra.append(f"unjudged i{latest_unjudged:02d}")
    detail = f"iter {last_i}: {matches}/{len(cur)} match" + (f" ({', '.join(extra)})" if extra else "")
    gate = "PASS" if confirmed else ("PILOT" if ok else ("RUNNING" if running_cnt else "OPEN"))
    return {"ok": ok, "confirmed": confirmed, "gate": gate, "detail": detail, "running": running_cnt, "unjudged": latest_unjudged}


def _run_has_pass(dep_run: Path) -> tuple[bool, str]:
    """Return whether a prerequisite run has an accepted pass or all-match latest iteration."""
    info = _run_status_detail(dep_run)
    return bool(info["ok"]), str(info["detail"])


def cmd_check_unit(a):
    """Run local deterministic unit tests, prerequisite subskill gates, nop base check, and optional reference checks."""
    run = Path(a.run).resolve()
    cfg = load(run)
    failed = False

    deps = [Path(d) for d in (cfg.get("depends_on") or [])]
    if deps:
        print(f"Checking {len(deps)} prerequisite subskill gate(s):")
        for dep in deps:
            ok, detail = _run_has_pass(dep)
            status = "PASS" if ok else "BLOCKED"
            print(f"  [{status}] {dep.name}: {detail}")
            if not ok and not getattr(a, "ignore_deps", False):
                failed = True

    unit_cmd = getattr(a, "unit_cmd", None) or cfg.get("unit_tests") or ""
    if unit_cmd:
        cwd = cfg["base"]["path"] if (cfg.get("base") or {}).get("kind") == "git" else str(run)
        print(f"Running unit tests: {unit_cmd}")
        env = {**os.environ, **{k: str(v) for k, v in (cfg.get("env") or {}).items()}}
        r = subprocess.run(unit_cmd, shell=True, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            failed = True
            print(f"  [FAIL] exit={r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        else:
            tail = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["ok"])[-1]
            print(f"  [PASS] {tail}")
    else:
        print("No unit_tests command configured on this run.")

    checks_p = run / "checks.sh"
    if checks_p.exists() and not getattr(a, "allow_checks_tmp", False):
        tmp_issues = _lint_checks_script(checks_p)
        if tmp_issues:
            print(f"  [WARN] checks.sh writes to hardcoded /tmp/ ({len(tmp_issues)} site(s)):")
            for iss in tmp_issues[:5]:
                print(f"    - {iss}")
            if getattr(a, "strict_checks_tmp", False):
                failed = True

    if getattr(a, "check_nop", False):
        if not checks_p.exists():
            print("  [FAIL] nop check requested but checks.sh does not exist")
            failed = True
        else:
            tmp_nop = Path(tempfile.mkdtemp(prefix="distill_nop_"))
            try:
                nop_ws = tmp_nop / "workspace"
                nop_out = tmp_nop / "out"
                nop_out.mkdir(parents=True, exist_ok=True)
                make_workspace(cfg, nop_ws)
                env = {
                    **os.environ,
                    **{str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
                    "WORKSPACE": str(nop_ws),
                    "OUT": str(nop_out),
                    "TMPDIR": str(nop_out),
                }
                r_nop = subprocess.run(["bash", str(checks_p)], cwd=nop_ws, env=env, capture_output=True, text=True, timeout=600)
                if r_nop.returncode == 0:
                    print("  [FAIL] nop checks.sh unexpectedly passed (exit=0) on untouched base state")
                    failed = True
                else:
                    print(f"  [PASS] nop checks.sh failed as expected on base state (exit={r_nop.returncode})")
            finally:
                shutil.rmtree(tmp_nop, ignore_errors=True)

    if getattr(a, "check_reference", False) and (run / "checks.sh").exists() and cfg.get("reference_workspace"):
        rc = collect(
            Path(cfg["reference_workspace"]),
            run / "reference" / "evidence",
            run / "checks.sh",
            trace=Path(cfg["reference_log"]) if cfg.get("reference_log") else None,
            arm="reference",
            extra_env=cfg.get("env"),
            script_edit_dirs=cfg.get("script_edit_dirs"),
            mask_dirs=cfg.get("mask_dirs"),
        )
        print(f"  [{'PASS' if rc == 0 else 'FAIL'}] reference checks.sh exit={rc}")
        if rc != 0:
            failed = True

    if getattr(a, "validate_skill", False) and (run / "skill" / "SKILL.md").is_file():
        val_mod = _load_mini_skill("validate_skill", VALIDATE_SKILL_SCRIPT)
        repo_root = Path(cfg["base"]["path"]).resolve() if (cfg.get("base") or {}).get("kind") == "git" else (run / "skill")
        vres = val_mod.validate_skill(
            run / "skill",
            repo_root=repo_root,
            expected_name=cfg.get("name"),
            forbid_patterns=list(cfg.get("forbid_patterns") or []),
            python_exe=sys.executable,
        )
        print(f"  [{'PASS' if vres['ok'] else 'FAIL'}] validate-skill ({len(vres['errors'])} error(s))")
        if not vres["ok"]:
            for err in vres["errors"]:
                print(f"    - {err}")
            failed = True

    needs_analysis = bool(cfg.get("reference_log")) and cfg.get("role", "primary") == "primary" and not cfg.get("seeded")
    if (needs_analysis or getattr(a, "check_analysis", False)) and not getattr(a, "skip_analysis_gate", False):
        wa_path = run / "reference" / "workflow_analysis.md"
        wa_ok, wa_errs = validate_workflow_analysis(wa_path)
        print(f"  [{'PASS' if wa_ok else 'FAIL'}] workflow_analysis.md ({len(wa_errs)} error(s))")
        if not wa_ok:
            for err in wa_errs:
                print(f"    - {err}")
            failed = True

    if failed:
        raise SystemExit(1)
    print(f"check-unit PASS: {run.name}")


def _student_slug(student_spec: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "_", student_spec.lower()).strip("_") or "student"


def _expand_suite_entries(spec: dict) -> list[dict]:
    """Expand suite cases across optional `students: [...]` matrix while keeping single-student suites unchanged."""
    cases = spec.get("cases") or []
    defaults = spec.get("defaults") or {}
    suite_students = spec.get("students") or []
    expanded = []
    for c in cases:
        merged = {**defaults, **c}
        students = c.get("students") or suite_students
        if students:
            for st in students:
                run_id = f"{c['id']}__{_student_slug(st)}"
                item = {**merged, "id": run_id, "case_id": c["id"], "student": st, "_matrix": True}
                expanded.append(item)
        else:
            item = {**merged, "id": c["id"], "case_id": c["id"], "_matrix": False}
            expanded.append(item)
    return expanded


def _build_suite_report(spec: dict, root: Path, selected: set[str] | None) -> dict:
    entries = _expand_suite_entries(spec)
    rows_out = []
    by_student: dict[str, list[dict]] = {}

    for item in entries:
        rid = item["id"]
        cid = item["case_id"]
        if selected and rid not in selected and cid not in selected:
            continue
        rdir = root / rid
        student = item.get("student") or ""
        role = item.get("role") or "primary"
        if not (rdir / "run.json").is_file():
            row = {
                "run_id": rid,
                "case_id": cid,
                "student": student,
                "role": role,
                "mode": item.get("mode", "live"),
                "variant": item.get("variant", ""),
                "status": "UNINIT",
                "pass_rate": None,
                "pass_pow_k": None,
                "mean_score": None,
                "p50_cost_usd": None,
                "p50_tokens": None,
                "p50_wall_s": None,
                "lift_pass_rate": None,
            }
        else:
            rcfg = load(rdir)
            student = f"{rcfg.get('adapter', '')}:{rcfg.get('model', '')}"
            ok, detail = _run_has_pass(rdir)
            iter_stats_rows, lift = _collect_iter_stats(rdir)
            cand_rows = [(i, st) for i, st in iter_stats_rows if st.get("arm") != "baseline"]
            latest_st = cand_rows[-1][1] if cand_rows else (iter_stats_rows[-1][1] if iter_stats_rows else {})
            row = {
                "run_id": rid,
                "case_id": cid,
                "student": student,
                "role": rcfg.get("role") or role,
                "mode": rcfg.get("mode", "live"),
                "variant": rcfg.get("variant", ""),
                "status": "PASS" if ok else "OPEN",
                "detail": detail,
                "pass_rate": latest_st.get("pass_rate"),
                "pass_pow_k": latest_st.get("pass_pow_k"),
                "mean_score": latest_st.get("mean_score"),
                "p50_cost_usd": latest_st.get("p50_cost_usd"),
                "p50_tokens": latest_st.get("p50_tokens"),
                "p50_wall_s": latest_st.get("p50_wall_s"),
                "lift_pass_rate": lift.get("delta_pass_rate") if lift else None,
            }
        rows_out.append(row)
        by_student.setdefault(student or "unknown", []).append(row)

    student_summaries = []
    for st_name, srows in by_student.items():
        prs = [r["pass_rate"] for r in srows if r["pass_rate"] is not None]
        pks = [r["pass_pow_k"] for r in srows if r["pass_pow_k"] is not None]
        scs = [r["mean_score"] for r in srows if r["mean_score"] is not None]
        costs = [r["p50_cost_usd"] for r in srows if r["p50_cost_usd"] is not None]
        toks = [r["p50_tokens"] for r in srows if r["p50_tokens"] is not None]
        walls = [r["p50_wall_s"] for r in srows if r["p50_wall_s"] is not None]
        student_summaries.append(
            {
                "student": st_name,
                "cases_total": len(srows),
                "cases_passed": sum(1 for r in srows if r["status"] == "PASS"),
                "pass_rate": round(sum(prs) / len(prs), 4) if prs else None,
                "mean_pass_pow_k": round(sum(pks) / len(pks), 4) if pks else None,
                "mean_score": round(sum(scs) / len(scs), 2) if scs else None,
                "mean_cost_usd": round(sum(costs) / len(costs), 6) if costs else None,
                "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
                "mean_wall_s": round(sum(walls) / len(walls), 2) if walls else None,
            }
        )
    pareto = bench_stats.compute_pareto_frontier(student_summaries)
    return {"schema": "skill_distill_suite_report_v1", "rows": rows_out, "students": pareto}


def _render_suite_report_markdown(rep: dict, *, pareto_only: bool = False) -> str:
    lines = ["# Suite Matrix & Cost-Quality Pareto Report", ""]
    if not pareto_only:
        lines.extend(
            [
                "## Case × Student Matrix",
                "",
                "| Case | Student | Role | Status | Pass Rate | pass^k | Score | p50 Cost | p50 Tokens | Lift Δ |",
                "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rep["rows"]:
            lines.append(
                f"| `{r['case_id']}` | `{r['student']}` | `{r['role']}` | {r['status']} | "
                f"{bench_stats._fmt_pct(r['pass_rate'])} | {bench_stats._fmt_pct(r['pass_pow_k'])} | "
                f"{bench_stats._fmt_num(r['mean_score'], 2)} | {bench_stats._fmt_num(r['p50_cost_usd'], 4, prefix='$')} | "
                f"{bench_stats._fmt_num(r['p50_tokens'], 0)} | {bench_stats._fmt_signed_pct(r['lift_pass_rate'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Cost-Quality Pareto Frontier (By Student)",
            "",
            "| Pareto | Student | Cases Passed | Mean Pass Rate | Mean pass^k | Mean Score | Mean Cost (USD) | Mean Tokens | Mean Wall |",
            "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in rep["students"]:
        mark = "★" if s.get("pareto_optimal") else ""
        lines.append(
            f"| {mark} | `{s['student']}` | {s['cases_passed']}/{s['cases_total']} | "
            f"{bench_stats._fmt_pct(s['pass_rate'])} | {bench_stats._fmt_pct(s['mean_pass_pow_k'])} | "
            f"{bench_stats._fmt_num(s['mean_score'], 2)} | {bench_stats._fmt_num(s['mean_cost_usd'], 4, prefix='$')} | "
            f"{bench_stats._fmt_num(s['mean_tokens'], 0)} | {bench_stats._fmt_num(s['mean_wall_s'], 1, suffix='s')} |"
        )
    return "\n".join(lines) + "\n"


def _build_suite_compare(spec: dict, root: Path, selected: set[str] | None) -> dict:
    """Compare models/students across paired suite cases (R&D total spend + latest pass cost/tokens)."""
    entries = _expand_suite_entries(spec)
    rows_out = []
    by_student: dict[str, dict] = {}
    for item in entries:
        rid = item["id"]
        cid = item["case_id"]
        if selected and rid not in selected and cid not in selected:
            continue
        rdir = root / rid
        if not (rdir / "run.json").is_file():
            continue
        rcfg = load(rdir)
        student = f"{rcfg.get('adapter', '')}:{rcfg.get('model', '')}"
        st_info = _run_status_detail(rdir)
        iter_stats_rows, _ = _collect_iter_stats(rdir)
        cand_rows = [(i, st) for i, st in iter_stats_rows if st.get("arm") != "baseline"]
        latest_st = cand_rows[-1][1] if cand_rows else {}
        # Sum total R&D spend across all iterations/trials of this run
        tot_cost = 0.0
        saw_cost = False
        tot_tokens = 0
        trials_total = 0
        for n in all_iters(rdir):
            for t in trial_dirs(rdir, n):
                trials_total += 1
                uj = t / "evidence" / "usage.json"
                if uj.is_file():
                    try:
                        u = json.loads(uj.read_text())
                        if u.get("cost_usd") is not None:
                            tot_cost += float(u["cost_usd"])
                            saw_cost = True
                        tot_tokens += int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)
                    except Exception:
                        pass
        # Group key normalizes e.g. `ds-s1-live` and `s1-live` onto `s1-live` for paired comparisons
        base_case = re.sub(r"^(?:ds|codex|claude|omp|qwen|glm)-", "", cid)
        row = {
            "base_case": base_case,
            "run_id": rid,
            "student": student,
            "mode": rcfg.get("mode", "live"),
            "gate": st_info["gate"],
            "detail": st_info["detail"],
            "trials_total": trials_total,
            "total_cost_usd": round(tot_cost, 4) if saw_cost else None,
            "total_tokens": tot_tokens if tot_tokens else None,
            "latest_p50_cost_usd": latest_st.get("p50_cost_usd"),
            "latest_p50_tokens": latest_st.get("p50_tokens"),
            "latest_p50_wall_s": latest_st.get("p50_wall_s"),
        }
        rows_out.append(row)
        acc = by_student.setdefault(student, {"cases": 0, "pass": 0, "pilot": 0, "open": 0, "total_cost_usd": 0.0, "total_tokens": 0})
        acc["cases"] += 1
        if st_info["gate"] == "PASS":
            acc["pass"] += 1
        elif st_info["gate"] == "PILOT":
            acc["pilot"] += 1
        else:
            acc["open"] += 1
        if saw_cost:
            acc["total_cost_usd"] = round(acc["total_cost_usd"] + tot_cost, 4)
        acc["total_tokens"] += tot_tokens
    return {"schema": "skill_distill_suite_compare_v1", "rows": rows_out, "by_student": by_student}


def _render_suite_compare_markdown(comp: dict) -> str:
    lines = [
        "# Cross-Model Suite Comparison",
        "",
        "## Per-Run Breakdown",
        "",
        "| Group | Run ID | Student | Gate | Detail | Trials | Total Cost | Latest p50 Cost | Latest p50 Tokens | Latest p50 Wall |",
        "| :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(comp["rows"], key=lambda x: (x["base_case"], x["student"], x["run_id"])):
        lines.append(
            f"| `{r['base_case']}` | `{r['run_id']}` | `{r['student']}` | **{r['gate']}** | {r['detail']} | "
            f"{r['trials_total']} | {bench_stats._fmt_num(r['total_cost_usd'], 4, prefix='$')} | "
            f"{bench_stats._fmt_num(r['latest_p50_cost_usd'], 4, prefix='$')} | "
            f"{bench_stats._fmt_num(r['latest_p50_tokens'], 0)} | {bench_stats._fmt_num(r['latest_p50_wall_s'], 1, suffix='s')} |"
        )
    lines.extend(["", "## Totals by Student", "", "| Student | Cases | PASS (k>=3) | PILOT (k<3) | OPEN | Total R&D Cost | Total Tokens |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for st, s in sorted(comp["by_student"].items()):
        lines.append(f"| `{st}` | {s['cases']} | {s['pass']} | {s['pilot']} | {s['open']} | ${s['total_cost_usd']:.4f} | {s['total_tokens']:,} |")
    return "\n".join(lines) + "\n"


def cmd_suite(a):
    """Manage a JSON suite of modular subskill/variant/student-matrix distillation runs."""
    suite_path = Path(a.suite).resolve()
    spec = json.loads(suite_path.read_text())
    entries = _expand_suite_entries(spec)
    defaults = spec.get("defaults") or {}
    root = (suite_path.parent / spec.get("runs_dir", "runs")).resolve()
    selected = set(a.only.split(",")) if getattr(a, "only", None) else None
    any_fail = False

    if a.action in ("report", "pareto"):
        rep = _build_suite_report(spec, root, selected)
        rendered = (json.dumps(rep, indent=2) + "\n") if getattr(a, "json", False) else _render_suite_report_markdown(rep, pareto_only=(a.action == "pareto"))
        if getattr(a, "out", None):
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(rendered)
        else:
            sys.stdout.write(rendered)
        return

    if a.action == "compare":
        comp = _build_suite_compare(spec, root, selected)
        rendered = (json.dumps(comp, indent=2) + "\n") if getattr(a, "json", False) else _render_suite_compare_markdown(comp)
        if getattr(a, "out", None):
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(rendered)
        else:
            sys.stdout.write(rendered)
        return

    if a.action == "status":
        rows_status = []
        if not getattr(a, "json", False):
            print(f"{'run_id':30} {'model':26} {'mode':6} {'gate':8} {'p50$':>8}  {'detail'}")
        for c in entries:
            rid = c["id"]
            if selected and rid not in selected and c["case_id"] not in selected:
                continue
            rdir = root / rid
            if not (rdir / "run.json").exists():
                rows_status.append({"run_id": rid, "gate": "UNINIT", "detail": "not initialized"})
                if not getattr(a, "json", False):
                    print(f"{rid:30} {'-':26} {c.get('mode', 'live'):6} {'UNINIT':8} {'-':>8}  not initialized")
                continue
            info = _run_status_detail(rdir)
            rcfg = load(rdir)
            iter_stats_rows, _ = _collect_iter_stats(rdir)
            cand_rows = [(i, st) for i, st in iter_stats_rows if st.get("arm") != "baseline"]
            p50_c = cand_rows[-1][1].get("p50_cost_usd") if cand_rows else None
            p50_s = f"${p50_c:.3f}" if isinstance(p50_c, (int, float)) else "-"
            model_s = str(rcfg.get("model") or rcfg.get("adapter") or "-")[:26]
            rows_status.append({"run_id": rid, "model": rcfg.get("model"), "mode": rcfg.get("mode", "live"), "p50_cost_usd": p50_c, **info})
            if not getattr(a, "json", False):
                print(f"{rid:30} {model_s:26} {rcfg.get('mode', 'live'):6} {info['gate']:8} {p50_s:>8}  {info['detail']}")
        if getattr(a, "json", False):
            print(json.dumps(rows_status, indent=2))
        return

    if a.action == "ps":
        stall_min = float(getattr(a, "stall_min", 8.0) or 8.0)
        active_rows = []
        for c in entries:
            rid = c["id"]
            if selected and rid not in selected and c["case_id"] not in selected:
                continue
            rdir = root / rid
            if not (rdir / "run.json").is_file():
                continue
            n = last_iter(rdir)
            if n is None:
                continue
            for t in trial_dirs(rdir, n):
                inf = _trial_live_info(t, stall_min=stall_min)
                if inf["state"] in ("running", "pending", "dead/orphan") or not (t / "verdict.json").is_file():
                    active_rows.append({"run_id": rid, "iter": n, **inf})
        if getattr(a, "json", False):
            print(json.dumps(active_rows, indent=2))
            return
        running_n = sum(1 for r in active_rows if r["state"] == "running")
        pending_n = sum(1 for r in active_rows if r["state"] == "pending")
        print(f"Suite active/unjudged trials: running={running_n} pending={pending_n} total_shown={len(active_rows)}")
        for r in active_rows:
            flags = []
            if r["thinking_stall"]:
                flags.append("THINKING_STALL")
            if r["isolation_mode"]:
                flags.append(f"iso={r['isolation_mode']}")
            fstr = f" [{' '.join(flags)}]" if flags else ""
            print(
                f"  {r['run_id']:28} i{r['iter']:02d}/{r['trial']:3} {r['state']:18} "
                f"t={_fmt_duration(r['elapsed_s']):>7} trace={r['trace_kb']:.0f}KB{fstr}  {r['tail'][:80]}"
            )
        return

    if a.action == "sync":
        for c in entries:
            rid = c["id"]
            if selected and rid not in selected and c["case_id"] not in selected:
                continue
            rdir = root / rid
            if not (rdir / "run.json").is_file():
                continue
            res = _sync_one_run(
                rdir,
                ref=getattr(a, "ref", None),
                sync_skill=bool(getattr(a, "sync_skills", False)),
                timeout_min=getattr(a, "timeout_min", None),
                max_parallel=getattr(a, "max_parallel", None),
            )
            print(f"synced {res['run']}: {', '.join(res['changes']) or 'no changes'}")
        return

    if a.action == "stop":
        for c in entries:
            rid = c["id"]
            if selected and rid not in selected and c["case_id"] not in selected:
                continue
            rdir = root / rid
            if not (rdir / "run.json").is_file():
                continue
            n = last_iter(rdir)
            if n is None:
                continue
            rcfg = load(rdir)
            for t in trial_dirs(rdir, n):
                if state(t) in ("running", "pending"):
                    res = _stop_trial_dir(t, session=rcfg.get("tmux"), cleanup=bool(getattr(a, "cleanup", False)))
                    print(f"{rid}/i{n:02d}/{t.name}: {res}")
        return

    if a.action == "run":
        global_cap = max(1, int(getattr(a, "max_parallel", None) or 2))
        k_trials = int(getattr(a, "k", 1) or 1)
        arm = "baseline" if getattr(a, "no_skill", False) else "candidate"
        queue_runs = []
        for c in entries:
            rid = c["id"]
            if selected and rid not in selected and c["case_id"] not in selected:
                continue
            rdir = root / rid
            if (rdir / "run.json").is_file():
                queue_runs.append((rid, rdir))
        if not queue_runs:
            print("no initialized runs matched")
            return
        # Allocate disjoint CPU slices and cap total concurrent workers at global_cap
        launched = []
        used_slots = 0
        for rid, rdir in queue_runs:
            if used_slots >= global_cap:
                print(f"deferred {rid} (global --max-parallel={global_cap} reached; re-run with --only {rid} after slots free)")
                continue
            per_run_mp = max(1, min(k_trials, global_cap - used_slots))
            cmd_trial(
                argparse.Namespace(
                    run=str(rdir),
                    iter=None,
                    k=k_trials,
                    arm=arm,
                    no_skill=(arm == "baseline"),
                    serial=(per_run_mp == 1),
                    max_parallel=per_run_mp,
                    cpu_offset=used_slots,
                    cpu_total_slots=global_cap,
                    sync_skill=bool(getattr(a, "sync_skills", False)),
                    skip_analysis_gate=bool(getattr(a, "skip_analysis_gate", False)),
                )
            )
            used_slots += per_run_mp
            launched.append(rid)
        print(f"suite run launched {len(launched)}/{len(queue_runs)} run(s) using {used_slots}/{global_cap} concurrent worker slots")
        return

    known_matrix_ids = {item["id"] for item in entries}
    for c in entries:
        rid = c["id"]
        if selected and rid not in selected and c["case_id"] not in selected:
            continue
        rdir = root / rid
        if a.action == "init":
            env_map = {**(defaults.get("env") or {}), **(c.get("env") or {})}
            budgets = {**(defaults.get("budgets") or {}), **(c.get("budgets") or {})}
            dep_ids = []
            for d in (c.get("depends_on") or []):
                cand_m = f"{d}__{_student_slug(c['student'])}" if c.get("_matrix") else d
                dep_id = cand_m if (c.get("_matrix") and (cand_m in known_matrix_ids or (root / cand_m).exists())) else d
                dep_ids.append(str((root / dep_id).resolve()))
            ns = argparse.Namespace(
                run=str(rdir),
                prompt=str((suite_path.parent / c["prompt"]).resolve()),
                student=c["student"],
                base=c["base"],
                reference=str((suite_path.parent / c["reference"]).resolve()) if c.get("reference") else None,
                reference_workspace=str((suite_path.parent / c["reference_workspace"]).resolve()) if c.get("reference_workspace") else None,
                name=c.get("name") or c["case_id"],
                mode=c.get("mode", "live"),
                variant=c.get("variant", ""),
                role=c.get("role", "primary"),
                max_tokens=budgets.get("max_tokens", c.get("max_tokens")),
                max_cost_usd=budgets.get("max_cost_usd", c.get("max_cost_usd")),
                max_wall_s=budgets.get("max_wall_s", c.get("max_wall_s")),
                seed_skill=str((suite_path.parent / c["seed_skill"]).resolve()) if c.get("seed_skill") else None,
                extra_skill=[str((suite_path.parent / p).resolve()) for p in (c.get("extra_skills") or [])],
                depends_on=dep_ids,
                unit_tests=c.get("unit_tests", ""),
                student_args=c.get("student_args", ""),
                env=[f"{k}={v}" for k, v in env_map.items()],
                setup=c.get("setup", ""),
                tmux=c.get("tmux") or f"distill-{rid}",
                timeout_min=float(c.get("timeout_min", 35)),
                serial=bool(c.get("serial", False)),
                max_parallel=c.get("max_parallel"),
                max_wait_credit_s=float(c.get("max_wait_credit_s", 1200.0)),
                mask_dir=list(c.get("mask_dirs") or []),
                script_edit_dir=list(c.get("script_edit_dirs") or []),
                forbid=list(c.get("forbid_patterns") or []),
                force=bool(a.force),
            )
            cmd_init(ns)
            for fname, src_key in (("acceptance.md", "acceptance"), ("acceptance.json", "acceptance_json"), ("checks.sh", "checks")):
                if c.get(src_key):
                    src_f = (suite_path.parent / c[src_key]).resolve()
                    shutil.copy2(src_f, rdir / fname)
                    if fname == "checks.sh":
                        (rdir / fname).chmod(0o755)
        elif a.action == "check-unit":
            try:
                cmd_check_unit(argparse.Namespace(
                    run=str(rdir),
                    unit_cmd=None,
                    check_nop=bool(getattr(a, "check_nop", False)),
                    check_reference=bool(a.check_reference),
                    validate_skill=bool(getattr(a, "validate_skill", False)),
                    check_analysis=bool(getattr(a, "check_analysis", False)),
                    skip_analysis_gate=bool(getattr(a, "skip_analysis_gate", False)),
                    ignore_deps=bool(a.ignore_deps),
                ))
            except SystemExit:
                any_fail = True
    if any_fail:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("run"); p.add_argument("--prompt", required=True)
    p.add_argument("--student", required=True, help="adapter:model, e.g. command-code:deepseek/deepseek-v4.1-flash or omp:local/deepseek-v4.1-flash")
    p.add_argument("--base", required=True, help="'empty' or /path/to/git/repo[@ref] (the state the reference started from)")
    p.add_argument("--reference", help="reference session log")
    p.add_argument("--reference-workspace", help="where the reference's result lives (for evidence)")
    p.add_argument("--name"); p.add_argument("--student-args"); p.add_argument("--env", action="append")
    p.add_argument("--mode", choices=["unit", "mock", "live", "e2e"], default="live",
                   help="distillation test tier: unit, mock (HW mocker), live (targeted real HW), or e2e")
    p.add_argument("--variant", default="", help="fixture variant tag, e.g. full, missing_keys, partial_80, mock_hw")
    p.add_argument("--role", choices=["primary", "ood", "regression"], default="primary",
                   help="conversation role in a multi-trace skill suite")
    p.add_argument("--max-tokens", type=int, default=None, help="optional efficiency budget cap on total tokens")
    p.add_argument("--max-cost-usd", type=float, default=None, help="optional efficiency budget cap on API cost USD")
    p.add_argument("--max-wall-s", type=float, default=None, help="optional efficiency budget cap on wall-clock seconds")
    p.add_argument("--seed-skill", help="optional existing skill directory to copy into <run>/skill/")
    p.add_argument("--extra-skill", action="append", help="additional sibling skill dirs mounted into .skill/ for orchestration/e2e")
    p.add_argument("--depends-on", action="append", help="prerequisite subskill run dirs that must pass before promotion")
    p.add_argument("--unit-tests", default="", help="local deterministic unit-test command checked by `distill.py check-unit`")
    p.add_argument("--setup", help="shell command run in every fresh workspace before the student starts")
    p.add_argument("--tmux"); p.add_argument("--timeout-min", type=float, default=90)
    p.add_argument("--serial", action="store_true", help="run trials sequentially instead of in parallel")
    p.add_argument("--max-parallel", type=int, default=None, help="max concurrent agent workers (shared hardware stays exclusive via resource_lock)")
    p.add_argument("--max-wait-credit-s", type=float, default=1200.0, help="max timeout credit (seconds) for exclusive-resource lock wait")
    p.add_argument("--mask-dir", action="append", default=[], help="host repo subdir(s) to mask inside isolated trial namespaces")
    p.add_argument("--script-edit-dir", action="append", default=[], help="repo script dir(s) guarded by the mandatory script-edit review gate")
    p.add_argument("--forbid", action="append", default=[], help="forbidden domain/overfitting token(s) enforced by validate-skill")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("check-unit")
    p.add_argument("run")
    p.add_argument("--unit-cmd", help="override unit_tests command from run.json")
    p.add_argument("--check-nop", action="store_true", help="verify checks.sh fails on untouched base workspace (Harbor nop sanity check)")
    p.add_argument("--check-reference", action="store_true", help="also run checks.sh against reference_workspace")
    p.add_argument("--validate-skill", action="store_true", help="also run session-skill-eval validate_skill.py on <run>/skill")
    p.add_argument("--check-analysis", action="store_true", help="explicitly enforce reference/workflow_analysis.md even without reference_log")
    p.add_argument("--skip-analysis-gate", action="store_true", help="bypass the fail-closed workflow_analysis.md completeness gate")
    p.add_argument("--ignore-deps", action="store_true", help="do not fail on unpassed prerequisite subskills")
    p.add_argument("--strict-checks-tmp", action="store_true", help="fail check-unit if checks.sh writes hardcoded /tmp/ paths")
    p.add_argument("--allow-checks-tmp", action="store_true", help="suppress hardcoded /tmp/ lint warning on checks.sh")
    p = sub.add_parser("check-analysis")
    p.add_argument("target", help="distill run directory or direct path to workflow_analysis.md")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("suite")
    p.add_argument("suite", help="path to suite.json describing subskills/variants/students")
    p.add_argument("--action", choices=["init", "check-unit", "status", "compare", "sync", "ps", "run", "stop", "report", "pareto"], default="status")
    p.add_argument("--only", help="comma-separated case or run IDs to filter")
    p.add_argument("--check-nop", action="store_true")
    p.add_argument("--check-reference", action="store_true")
    p.add_argument("--validate-skill", action="store_true")
    p.add_argument("--check-analysis", action="store_true")
    p.add_argument("--skip-analysis-gate", action="store_true")
    p.add_argument("--ignore-deps", action="store_true")
    p.add_argument("--ref", help="git ref (or HEAD) for --action sync")
    p.add_argument("--sync-skills", action="store_true", help="re-copy seeded SKILL.md into runs for sync/run")
    p.add_argument("--timeout-min", type=float, default=None, help="update timeout_min across runs in --action sync")
    p.add_argument("--max-parallel", type=int, default=None, help="global concurrency cap for --action run or per-run value for --action sync")
    p.add_argument("-k", type=int, default=1, help="trials per run for --action run")
    p.add_argument("--no-skill", action="store_true", help="run baseline no-skill arm in --action run")
    p.add_argument("--stall-min", type=float, default=8.0, help="idle stdout minutes before flagging THINKING_STALL in --action ps")
    p.add_argument("--cleanup", action="store_true", help="delete stopped trial dirs in --action stop")
    p.add_argument("--json", action="store_true", help="emit structured JSON")
    p.add_argument("--out", help="write report/pareto/compare output to file")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("trial"); p.add_argument("run"); p.add_argument("--iter", type=int); p.add_argument("-k", type=int, default=3)
    p.add_argument("--arm", choices=["candidate", "baseline"], default="candidate", help="candidate (with skill) or baseline (no skill)")
    p.add_argument("--no-skill", action="store_true", help="alias for --arm baseline (runs student without skill or SKILL_POINTER)")
    p.add_argument("--serial", action="store_true", help="run trials sequentially instead of in parallel")
    p.add_argument("--max-parallel", type=int, default=None, help="max concurrent agent workers")
    p.add_argument("--cpu-offset", type=int, default=0, help="starting CPU slot offset for multi-run taskset slicing")
    p.add_argument("--cpu-total-slots", type=int, default=0, help="total global CPU slots across concurrent runs")
    p.add_argument("--sync-skill", action="store_true", help="re-copy seed_skill_src into <run>/skill before freezing iteration")
    p.add_argument("--skip-analysis-gate", action="store_true", help="bypass the fail-closed workflow_analysis.md completeness gate")
    p = sub.add_parser("status"); p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--watch", action="store_true", help="poll until all trials finish")
    p.add_argument("--interval", type=int, default=15, help="seconds between --watch polls")
    p.add_argument("--stall-min", type=float, default=8.0, help="idle stdout minutes before flagging THINKING_STALL")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("stop"); p.add_argument("run"); p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--cleanup", action="store_true", help="remove stopped trial directory instead of marking exit 143")
    p = sub.add_parser("sync"); p.add_argument("run")
    p.add_argument("--ref", help="update run.json base.ref (supports HEAD)")
    p.add_argument("--sync-skill", nargs="?", const=True, default=None, help="re-copy skill from seed_skill_src or explicit path")
    p.add_argument("--checks", help="copy updated checks.sh into run")
    p.add_argument("--timeout-min", type=float, default=None)
    p.add_argument("--max-parallel", type=int, default=None)
    p = sub.add_parser("diagnose"); p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--all-trials", action="store_true", help="include passing trials in diagnosis output")
    p.add_argument("--json", action="store_true")
    for c in ("evidence", "report"):
        p = sub.add_parser(c); p.add_argument("run"); p.add_argument("--iter", type=int)
        if c == "evidence":
            p.add_argument("--reference", nargs="?", const=True, default=False,
                           help="collect evidence for the reference workspace instead")
    p = sub.add_parser("wait"); p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--timeout", type=int, default=540)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("verdict"); p.add_argument("run"); p.add_argument("--iter", type=int, required=True)
    p.add_argument("--trial", type=int, default=None)
    p.add_argument("--trials", default=None, help="comma-separated trial numbers for batch verdict (e.g. 1,2,3)")
    p.add_argument("--verdict", required=True, choices=["match", "close", "miss", "broken"])
    p.add_argument("--score", type=float, default=None, help="0-10 against the reference (optional when --criteria is given)")
    p.add_argument("--criteria", help="JSON string or file path mapping criterion IDs to pass/fail judgements")
    p.add_argument("--judge", default="teacher", help="judge identifier (e.g. teacher, blind-judge)")
    p.add_argument("--arm", choices=["candidate", "baseline"], default=None)
    p.add_argument("--divergence"); p.add_argument("--note"); p.add_argument("--fix")
    p.add_argument("--script-fix-eval", choices=["upstream", "redesign", "reject", "no_change"], default=None,
                   help="mandatory teacher evaluation when student modified repo/skill scripts in the trial workspace")
    p.add_argument("--script-fix-note", default="", help="rationale for --script-fix-eval decision")
    p = sub.add_parser("blind-pack")
    p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--against", choices=["reference", "prev"], default="reference", help="compare trials blindly against reference or previous iteration")
    p.add_argument("--seed", type=int, default=42, help="deterministic seed for A/B slot shuffling")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("blind-resolve")
    p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--judgements", required=True, help="path to JSON judgements produced by independent blind judge")
    p.add_argument("--judge", default="blind-judge")
    p.add_argument("--record", action="store_true", help="write unblinded verdicts into verdict.json and ledger.jsonl")
    p.add_argument("--script-fix-eval", choices=["upstream", "redesign", "reject", "no_change"], default=None)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("eval-triggers")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --skill mode)")
    p.add_argument("--iter", type=int)
    p.add_argument("--skill", help="standalone skill directory to evaluate")
    p.add_argument("--cases", required=True, help="JSON/JSONL trigger test cases")
    p.add_argument("--skills-dir", help="directory containing sibling skills for multi-skill routing")
    p.add_argument("--sibling", action="append", default=[], help="additional sibling skill dir (repeatable)")
    p.add_argument("--mode", choices=["lexical", "runner"], default="lexical")
    p.add_argument("--threshold", type=float, default=0.28)
    p.add_argument("--runner-cmd", default=None)
    p.add_argument("--min-f1", type=float, default=None)
    p.add_argument("--max-fpr", type=float, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("audit-tokens")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --trace mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference session log instead of trials")
    p.add_argument("--trace", help="standalone session.jsonl path when run is omitted")
    p.add_argument("--session-log", help="alias for --trace")
    p.add_argument("--usage", help="optional standalone usage.json path")
    p.add_argument("--refresh", action="store_true", help="recompute token_audit.json from session.jsonl")
    p.add_argument("--for-agent", action="store_true", help="include clipped evidence snippets and teacher-agent routing directive")
    p.add_argument("--json", action="store_true", help="emit structured token_audit_v2 JSON")
    p = sub.add_parser("audit-scripts")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --session-log mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference session log instead of trials")
    p.add_argument("--session-log", help="standalone session.jsonl path when run is omitted")
    p.add_argument("--trace", help="alias for --session-log")
    p.add_argument("--skill", help="target skill directory to measure script coverage against")
    p.add_argument("--refresh", action="store_true", help="recompute script_audit.json from session.jsonl")
    p.add_argument("--for-agent", action="store_true", help="accepted for flag parity across audit-* commands")
    p.add_argument("--json", action="store_true", help="emit structured session_skill_audit_v1 JSON")
    p = sub.add_parser("audit-kb")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --repo mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference workspace/log instead of trials")
    p.add_argument("--repo", help="standalone repository root when run is omitted")
    p.add_argument("--session-log", help="optional standalone session.jsonl for live DB bypass / greenfield signals")
    p.add_argument("--trace", help="alias for --session-log")
    p.add_argument("--config", help="optional declarative audit_config.json path")
    p.add_argument("--refresh", action="store_true", help="recompute memory_kb_audit.json")
    p.add_argument("--for-agent", action="store_true", help="append teacher-agent next-action routing")
    p.add_argument("--json", action="store_true", help="emit structured memory_kb_audit_v2 JSON")
    p.add_argument("--fail-on-error", action="store_true", help="exit 1 if any ERROR finding is present")
    p = sub.add_parser("validate-skill")
    p.add_argument("run", nargs="?", default=None, help="distill run directory or standalone skill directory")
    p.add_argument("--iter", type=int, help="validate frozen skill from iteration N instead of <run>/skill")
    p.add_argument("--skill", help="standalone skill directory to validate")
    p.add_argument("--expected-name", help="override expected frontmatter skill name")
    p.add_argument("--repo-root", help="repository root for resolving repo scripts in SKILL.md")
    p.add_argument("--max-lines", type=int, default=220, help="maximum SKILL.md line count (default: 220)")
    p.add_argument("--forbid", action="append", default=[], help="forbidden substring/leak token (repeatable)")
    p.add_argument("--forbid-file", help="path to newline-separated forbidden domain/overfitting tokens file")
    p.add_argument("--no-default-leaks", action="store_true", help="disable default home-path/API-key leak checks")
    p.add_argument("--skip-cli-help", action="store_true", help="skip invoking --help on documented scripts")
    p.add_argument("--json", action="store_true", help="emit structured JSON")
    p = sub.add_parser("audit-all")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --repo/--session-log mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference workspace and session log")
    p.add_argument("--repo", help="standalone repository root when run is omitted")
    p.add_argument("--session-log", help="standalone session.jsonl path when run is omitted")
    p.add_argument("--trace", help="alias for --session-log")
    p.add_argument("--skill", help="optional target skill directory for script-coverage analysis")
    p.add_argument("--config", help="optional declarative audit_config.json path")
    p.add_argument("--refresh", action="store_true", help="recompute cached audit artifacts")
    p.add_argument("--for-agent", action="store_true", help="include teacher-agent routing directives")
    p.add_argument("--json", action="store_true", help="emit combined JSON bundle")
    p.add_argument("--fail-on-error", action="store_true", help="exit 1 if memory-kb audit reports ERRORs")
    p = sub.add_parser("ledger"); p.add_argument("run")
    p = sub.add_parser("record")
    p.add_argument("run")
    p.add_argument("--dest", help="target skill directory (default: <run>/skill)")
    p.add_argument("--task-id", help="conversation subfolder name (default: run directory name)")
    p.add_argument("--conversation-id", help="source conversation ID for traceability")
    p.add_argument("--start-line", type=int, help="starting transcript line number")
    p.add_argument("--role", choices=["primary", "ood", "regression"], default=None)
    p = sub.add_parser("add-conversation")
    p.add_argument("--skill", required=True, help="already-distilled skill directory to attach this real-world trace to")
    p.add_argument("--from-run", help="import conversation directly from an existing distill run directory")
    p.add_argument("--task-id", help="unique subfolder name under <skill>/conversations/")
    p.add_argument("--prompt", help="verbatim user prompt file for this real-world trace")
    p.add_argument("--base", default="empty", help="'empty' or /path/to/git/repo[@ref]")
    p.add_argument("--reference", help="real-world session log (JSONL or ATIF JSON)")
    p.add_argument("--reference-workspace", help="reference workspace directory")
    p.add_argument("--checks", help="verification checks.sh for this real-world trace")
    p.add_argument("--acceptance", help="acceptance.md for this real-world trace")
    p.add_argument("--acceptance-json", help="optional structured acceptance.json")
    p.add_argument("--student", default="", help="default student adapter:model")
    p.add_argument("--setup", default="")
    p.add_argument("--mode", choices=["unit", "mock", "live", "e2e"], default="live")
    p.add_argument("--variant", default="")
    p.add_argument("--role", choices=["primary", "ood", "regression"], default="ood")
    p.add_argument("--timeout-min", type=float, default=60)
    p.add_argument("--conversation-id", default="")
    p.add_argument("--start-line", type=int, default=None)
    p = sub.add_parser("list-conversations")
    p.add_argument("skill", help="skill directory to inspect archived conversations")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("conversations-suite")
    p.add_argument("skill", help="already-distilled skill directory with archived conversations/")
    p.add_argument("--out", required=True, help="output suite.json path")
    p.add_argument("--student", help="override single student adapter:model for all cases")
    p.add_argument("--students", action="append", default=[], help="repeatable student adapter:model list for cross-model matrix")
    p.add_argument("--roles", help="comma-separated roles to include (e.g. primary,ood,regression)")
    p.add_argument("--runs-dir", help="relative runs output directory inside suite.json")
    p = sub.add_parser("export-harbor")
    p.add_argument("source", nargs="?", default=None, help="distill run dir or archived conversation dir (omit when using --skill)")
    p.add_argument("--skill", help="batch-export all archived conversations under <skill>/conversations/")
    p.add_argument("--skill-dir", help="explicit skill dir to embed when --include-skill is set on a single source")
    p.add_argument("--out", required=True, help="output Harbor task or dataset directory")
    p.add_argument("--include-skill", action="store_true", help="embed .skill/<name>/ and SKILL_POINTER into the Harbor task")
    p.add_argument("--base-image", default="python:3.12-slim")
    p.add_argument("--no-copy-workspace", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("accept"); p.add_argument("run"); p.add_argument("--iter", type=int, required=True)
    p.add_argument("--decision", required=True, choices=["pass", "fail"]); p.add_argument("--note")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
