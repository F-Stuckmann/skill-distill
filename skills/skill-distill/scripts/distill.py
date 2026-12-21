#!/usr/bin/env python3
"""skill-distill run manager: the deterministic half of the teacher/student loop.

The teacher (the agent following SKILL.md) decides what goes in the skill and judges results.
This script does the bookkeeping that must not drift between iterations:

  init        create a run: reference summary, frozen prompt, starting state, student skill (optional --mode/--variant/--seed-skill)
  check-unit  verify local unit tests, prerequisite subskill gates, and optional reference checks before running trials
  suite       manage a multi-subskill/variant distillation suite JSON (init, check-unit, status)
  trial       freeze the current skill as iteration N and start K student sessions in tmux
  status    show which trials are still running
  wait      block until an iteration's trials exit (or timeout)
  evidence        collect what each trial produced: trace summary, token/script/KB audits, files, diff, checks.sh output
  audit-tokens    run token-audit mini-skill (trial or standalone --trace) for token waste & tool-friction routing
  audit-scripts   run session-skill-eval mini-skill (trial or standalone --session-log) for script coverage & bypasses
  audit-kb        run memory-kb-audit mini-skill (trial or standalone --repo) for DB health or greenfield schema eval
  audit-all       run all three analysis mini-skills (tokens + scripts + memory-kb) in one command
  validate-skill  run session-skill-eval contract validator (frontmatter, links, CLI flags, leak hygiene) on a skill
  verdict   record the teacher's judgement of one trial in the ledger
  ledger    print the ledger
  report    write report.html: reference vs trials, side by side, for the user's pass/fail call
  accept    record the user's decision and copy the accepted skill to final/

Run layout (RUN is any directory, e.g. runs/<task>):
  run.json          settings          prompt.md        the original task prompt, verbatim
  reference/        reference.md, reference.json, evidence/
  skill/            the student skill being edited (SKILL.md + scripts/ ...)
  checks.sh         optional task checks; gets WORKSPACE, OUT; exit 0 = pass
  iters/NN/skill/   frozen copy of the skill used for iteration NN
  iters/NN/tK/      workspace/, trace/, prompt.md, run.sh, exit_code, evidence/, verdict.json
  ledger.jsonl      one line per verdict, and the user's final decision
"""
import argparse, datetime as dt, html, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import session_costs  # noqa: E402

TOKEN_AUDIT_SCRIPT = SKILLS_ROOT / "token-audit" / "scripts" / "token_audit.py"
SESSION_AUDIT_SCRIPT = SKILLS_ROOT / "session-skill-eval" / "scripts" / "audit_session.py"
VALIDATE_SKILL_SCRIPT = SKILLS_ROOT / "session-skill-eval" / "scripts" / "validate_skill.py"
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


def last_iter(run):
    d = Path(run) / "iters"
    ns = [int(p.name) for p in d.iterdir() if p.name.isdigit()] if d.exists() else []
    return max(ns) if ns else 0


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
    if cfg.get("setup"):
        r = sh(cfg["setup"], cwd=dest, timeout=1800)
        if r.returncode:
            raise SystemExit(f"setup failed in {dest}:\n{r.stdout}\n{r.stderr}")


def cmd_init(a):
    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "run.json").exists() and not a.force:
        raise SystemExit(f"{run}/run.json exists (use --force)")
    adapter, _, model = a.student.partition(":")
    if not (ADAPTERS / f"{adapter}.sh").exists():
        raise SystemExit(f"no adapter {adapter}.sh in {ADAPTERS}")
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
    cfg = {"created": now(), "name": name, "adapter": adapter, "model": model,
           "mode": getattr(a, "mode", "live") or "live",
           "variant": getattr(a, "variant", "") or "",
           "student_args": a.student_args or "", "env": dict(kv.split("=", 1) for kv in a.env or []),
           "base": base, "setup": a.setup or "", "tmux": a.tmux or f"distill-{run.name}",
           "timeout_min": a.timeout_min, "serial": bool(getattr(a, "serial", False)),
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
                "--json", str(run / "reference/reference.json")])
        print(r.stdout.strip() or r.stderr.strip())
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
    n = a.iter or last_iter(run) + 1
    it = iter_dir(run, n)
    if it.exists():
        raise SystemExit(f"{it} exists; use a new --iter")
    shutil.copytree(run / "skill", it / "skill", ignore=shutil.ignore_patterns("conversations"))
    session = cfg["tmux"]
    if sh(["tmux", "has-session", "-t", session], timeout=10).returncode:
        sh(["tmux", "new-session", "-d", "-s", session, "-n", "ledger", f"tail -F {run}/ledger.jsonl"], timeout=10)
    prompt = (run / "prompt.md").read_text().rstrip() + SKILL_POINTER.format(name=cfg["name"])
    serial = bool(getattr(a, "serial", False) or cfg.get("serial", False))
    trial_scripts = []
    for k in range(1, a.k + 1):
        t = it / f"t{k}"
        make_workspace(cfg, t / "workspace")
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
        (t / "trace").mkdir()
        (t / "prompt.md").write_text(prompt)
        env = {"WORKSPACE": t / "workspace", "PROMPT_FILE": t / "prompt.md", "MODEL": cfg["model"],
               "TRACE_DIR": t / "trace", "STUDENT_ARGS": cfg["student_args"], "TRACK_EXEMPT": "1", **cfg["env"]}
        exports = "\n".join(f"export {k}={json.dumps(str(v))}" for k, v in env.items())
        secs = int(cfg["timeout_min"] * 60)
        (t / "run.sh").write_text(f"""#!/usr/bin/env bash
{exports}
date -Iseconds > {t}/started_at
python3 -c '
import os, signal, subprocess, sys
secs = int(sys.argv[1])
proc = subprocess.Popen(sys.argv[2:], start_new_session=True)
def kill_pg():
    try: os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError: pass
def on_sig(signum, _):
    kill_pg()
    sys.exit(128 + signum)
signal.signal(signal.SIGTERM, on_sig)
signal.signal(signal.SIGINT, on_sig)
try:
    sys.exit(proc.wait(timeout=secs))
except subprocess.TimeoutExpired:
    kill_pg()
    try: proc.wait(timeout=5)
    except Exception: pass
    sys.exit(124)
' {secs} bash {ADAPTERS}/{cfg['adapter']}.sh 2>&1 | tee {t}/stdout.log
echo ${{PIPESTATUS[0]}} > {t}/exit_code
date -Iseconds > {t}/ended_at
echo "== trial done (exit $(cat {t}/exit_code)) =="
""")
        trial_scripts.append((k, t))
        if not serial:
            win = f"i{n:02d}-t{k}"
            r = sh(["tmux", "new-window", "-d", "-t", session, "-n", win, f"bash {t}/run.sh; sleep 86400"], timeout=10)
            if r.returncode:
                raise SystemExit(f"tmux failed: {r.stderr}")
            print(f"started {session}:{win}  ->  {t}")
    if serial and trial_scripts:
        win = f"i{n:02d}-serial"
        chain = "; ".join(f"bash {t}/run.sh" for _, t in trial_scripts)
        r = sh(["tmux", "new-window", "-d", "-t", session, "-n", win, f"{chain}; sleep 86400"], timeout=10)
        if r.returncode:
            raise SystemExit(f"tmux failed: {r.stderr}")
        for _, t in trial_scripts:
            print(f"queued {session}:{win}  ->  {t}")
    print(f"watch: tmux attach -t {session}")


def trial_dirs(run, n):
    return sorted(p for p in iter_dir(run, n).glob("t*") if p.is_dir())


def state(t):
    if (t / "exit_code").exists():
        return f"exit {(t / 'exit_code').read_text().strip()}"
    return "running" if (t / "started_at").exists() else "pending"


def cmd_status(a):
    run = Path(a.run).resolve()
    n = a.iter or last_iter(run)
    for t in trial_dirs(run, n):
        log = t / "stdout.log"
        tail = log.read_text(errors="replace").strip().splitlines()[-1:] if log.exists() else []
        print(f"i{n:02d}/{t.name}: {state(t):10} {tail[0][:120] if tail else ''}")


def cmd_wait(a):
    run = Path(a.run).resolve()
    n = a.iter or last_iter(run)
    deadline = time.time() + a.timeout
    while True:
        ts = trial_dirs(run, n)
        if ts and all((t / "exit_code").exists() for t in ts):
            cmd_status(a)
            return
        if time.time() > deadline:
            cmd_status(a)
            raise SystemExit(2)
        time.sleep(15)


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


def collect(ws, out, checks, trace=None, adapter=None, skill_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    files = sh("git ls-files --others --cached --exclude-standard | grep -v '^.skill/' | head -400", cwd=ws).stdout
    (out / "files.txt").write_text(files)
    (out / "diffstat.txt").write_text(sh("git add -A -n . >/dev/null; git diff --stat HEAD; git status --short | head -200",
                                         cwd=ws).stdout)
    if trace and trace.exists() and trace.stat().st_size:
        r = sh([sys.executable, str(EXTRACT), str(trace), "-o", str(out / "trace.md"),
                "--json", str(out / "trace.json")])
        if r.returncode:
            (out / "trace.md").write_text(f"could not parse trace: {r.stderr}")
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
        env = {**os.environ, "WORKSPACE": str(ws), "OUT": str(out)}
        try:
            r = subprocess.run(["bash", str(checks)], cwd=ws, env=env, capture_output=True, text=True, timeout=1800)
            (out / "checks.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            result = r.returncode
        except subprocess.TimeoutExpired:
            (out / "checks.log").write_text("checks.sh timed out after 1800 s")
            result = 124
    cov_scripts = ((sa.get("skill_coverage") or {}).get("scripts") or []) if not sa.get("skipped") else []
    (out / "summary.json").write_text(
        json.dumps(
            {
                "files": len(files.splitlines()),
                "checks_exit": result,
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
        rc = collect(ws, run / "reference" / "evidence", checks, trace=ref_log, skill_dir=skill_d)
        ev = run / "reference" / "evidence"
        u = json.loads((ev / "usage.json").read_text()) if (ev / "usage.json").exists() else {}
        kb = json.loads((ev / "memory_kb_audit.json").read_text()) if (ev / "memory_kb_audit.json").exists() else {}
        kb_s = f"  {kb_mod.format_audit_one_liner(kb)}" if kb else ""
        print(f"reference: checks exit {rc}  cost {session_costs.format_cost_cell(u)}{kb_s}  ->  {ev}")
        return
    n = a.iter or last_iter(run)
    it_skill = iter_dir(run, n) / "skill"
    for t in trial_dirs(run, n):
        rc = collect(
            t / "workspace",
            t / "evidence",
            checks,
            t / "trace" / "session.jsonl",
            adapter=cfg.get("adapter"),
            skill_dir=it_skill if (it_skill / "SKILL.md").is_file() else None,
        )
        ev = t / "evidence"
        tj = ev / "trace.json"
        s = json.loads(tj.read_text()) if tj.exists() else {}
        u = json.loads((ev / "usage.json").read_text()) if (ev / "usage.json").exists() else {}
        ta = json.loads((ev / "token_audit.json").read_text()) if (ev / "token_audit.json").exists() else {}
        sa = json.loads((ev / "script_audit.json").read_text()) if (ev / "script_audit.json").exists() else {}
        kb = json.loads((ev / "memory_kb_audit.json").read_text()) if (ev / "memory_kb_audit.json").exists() else {}
        ta_str = f"  {token_audit.format_audit_one_liner(ta)}" if ta else ""
        sa_str = f"  [{sa_mod.format_audit_one_liner(sa)}]" if (sa and not sa.get("skipped")) else ""
        kb_str = f"  {kb_mod.format_audit_one_liner(kb)}" if kb else ""
        print(f"i{n:02d}/{t.name}: {state(t)}  checks exit {rc}  tool calls {s.get('tool_calls', '?')}  "
              f"errors {s.get('tool_errors', '?')}  cost {session_costs.format_cost_cell(u)}{ta_str}{sa_str}{kb_str}  ->  {ev}")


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
    n = getattr(a, "iter", None) or last_iter(run)
    if not n:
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
    if getattr(a, "skill", None):
        skill_dir = Path(a.skill).resolve()
        repo_root = Path(a.repo_root).resolve() if getattr(a, "repo_root", None) else None
    elif getattr(a, "run", None):
        run = Path(a.run).resolve()
        cfg = load(run)
        skill_dir = (iter_dir(run, a.iter) / "skill") if getattr(a, "iter", None) else (run / "skill")
        if getattr(a, "repo_root", None):
            repo_root = Path(a.repo_root).resolve()
        elif (cfg.get("base") or {}).get("kind") == "git":
            repo_root = Path(cfg["base"]["path"]).resolve()
        else:
            repo_root = skill_dir
    else:
        raise SystemExit("validate-skill requires either <run> or --skill <dir>")
    res = val_mod.validate_skill(
        skill_dir,
        repo_root=repo_root,
        max_lines=int(getattr(a, "max_lines", 220)),
        forbid_patterns=list(getattr(a, "forbid", None) or []),
        python_exe=sys.executable,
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
    bundle = []
    any_kb_error = False
    for lbl, ws, trace, skill, ev, adapter in targets:
        u = session_costs.summarize_usage(trace, adapter=adapter, workspace=ws)
        ta = token_audit.audit_session(trace, usage=u, label=lbl)
        sa = _run_script_audit(trace, skill_dir=skill)
        kb = _run_kb_audit(ws, trace=trace, config_path=getattr(a, "config", None)) if (ws and ws.is_dir()) else None
        if ev is not None:
            ev.mkdir(parents=True, exist_ok=True)
            (ev / "token_audit.json").write_text(json.dumps(ta, indent=2) + "\n")
            (ev / "token_audit.md").write_text(token_audit.render_audit_markdown(ta, for_agent=True))
            (ev / "script_audit.json").write_text(json.dumps(sa, indent=2) + "\n")
            if not sa.get("skipped"):
                (ev / "script_audit.md").write_text(sa_mod.render_markdown(sa))
            if kb is not None:
                (ev / "memory_kb_audit.json").write_text(json.dumps(kb, indent=2) + "\n")
                (ev / "memory_kb_audit.md").write_text(kb_mod.render_markdown(kb, for_agent=True))
        if kb is not None and not kb.get("ok"):
            any_kb_error = True
        bundle.append({"label": lbl, "token_audit": ta, "script_audit": sa, "memory_kb_audit": kb})
        if not getattr(a, "json", False):
            print(f"# Unified Analysis Rollup: `{lbl}`\n")
            print(f"- **Tokens:** `{token_audit.format_audit_one_liner(ta)}`")
            if not sa.get("skipped"):
                print(f"- **Scripts:** `{sa_mod.format_audit_one_liner(sa)}`")
            else:
                print(f"- **Scripts:** skipped ({sa.get('reason')})")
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


def cmd_verdict(a):
    run = Path(a.run).resolve()
    t = iter_dir(run, a.iter) / f"t{a.trial}"
    row = {"kind": "verdict", "iter": a.iter, "trial": a.trial, "verdict": a.verdict, "score": a.score,
           "first_divergence": a.divergence or "", "note": a.note or "", "fix": a.fix or ""}
    (t / "verdict.json").write_text(json.dumps(row, indent=2))
    ledger_add(run, row)
    print(f"recorded i{a.iter:02d}/t{a.trial}: {a.verdict} {a.score}")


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
    iters_dir = run / "iters"
    if iters_dir.exists():
        for it_p in sorted(p for p in iters_dir.iterdir() if p.is_dir() and p.name.isdigit()):
            for t in sorted(p for p in it_p.glob("t*") if p.is_dir()):
                uj = t / "evidence" / "usage.json"
                if uj.exists():
                    u = json.loads(uj.read_text())
                else:
                    u = session_costs.summarize_usage(t / "trace" / "session.jsonl", adapter=cfg.get("adapter"), workspace=t / "workspace")
                entries.append((f"i{int(it_p.name):02d}/{t.name}", u))
    return entries


def cmd_ledger(a):
    print(f"{'iter':>4} {'trial':>5} {'verdict':8} {'score':>5}  first divergence / note")
    for r in rows(a.run):
        if r["kind"] == "verdict":
            print(f"{r['iter']:>4} {r['trial']:>5} {r['verdict']:8} {r['score']:>5}  {r['first_divergence'] or r['note']}"[:200])
        else:
            print(f"user decision on iter {r.get('iter')}: {r.get('decision')}  {r.get('note', '')}")
    entries = _collect_run_usages(a.run)
    if entries:
        print("\nTokens & Cost (API pricing):")
        print(session_costs.render_usage_markdown(entries))


def imgs(d):
    return sorted([*Path(d).glob("*.png"), *Path(d).glob("*.jpg")]) if Path(d).exists() else []


def cmd_report(a):
    run = Path(a.run).resolve()
    cfg = load(run)
    n = a.iter or last_iter(run)
    e = html.escape
    ref_ev = run / "reference" / "evidence"

    def panel(title, ev, extra=""):
        pics = "".join(f'<figure><img src="{e(os.path.relpath(p, run))}"><figcaption>{e(p.name)}</figcaption></figure>'
                       for p in imgs(ev))
        checks = (ev / "checks.log").read_text(errors="replace")[-3000:] if (ev / "checks.log").exists() else "(no checks.log)"
        files = (ev / "files.txt").read_text()[:3000] if (ev / "files.txt").exists() else ""
        return (f"<section><h3>{e(title)}</h3>{extra}<div class=pics>{pics or '<p>(no screenshots)</p>'}</div>"
                f"<details><summary>checks.log</summary><pre>{e(checks)}</pre></details>"
                f"<details><summary>files</summary><pre>{e(files)}</pre></details></section>")

    trials = []
    for t in trial_dirs(run, n):
        v = json.loads((t / "verdict.json").read_text()) if (t / "verdict.json").exists() else {}
        extra = (f"<p><b>{e(v.get('verdict', 'not judged'))}</b> {e(str(v.get('score', '')))} "
                 f"{e(v.get('note', ''))}</p><p>workspace: <code>{e(str(t / 'workspace'))}</code></p>")
        trials.append(panel(f"iteration {n}, {t.name} ({state(t)})", t / "evidence", extra))
    led = "".join(f"<tr><td>{r.get('iter')}</td><td>{r.get('trial', '')}</td><td>{e(str(r.get('verdict', r.get('decision'))))}</td>"
                  f"<td>{e(str(r.get('score', '')))}</td><td>{e(r.get('first_divergence', '') or r.get('note', ''))}</td></tr>"
                  for r in rows(run))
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
    kb_rows = []
    for t in trial_dirs(run, n):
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
    kb_section = (
        "<h2>Memory Databank &amp; Greenfield Schema Audit</h2><div class=tbl><table>"
        "<tr><th>trial</th><th>mode</th><th>status</th><th>E / W / I</th><th>summary / candidate schemas</th></tr>"
        f"{''.join(kb_rows)}</table></div>"
        if kb_rows else ""
    )
    skill = (iter_dir(run, n) / "skill" / "SKILL.md").read_text()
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
<p>student: <code>{e(cfg['adapter'])} / {e(cfg['model'])}</code> · mode: <code>{e(cfg.get('mode', 'live'))}{e('/' + cfg['variant'] if cfg.get('variant') else '')}</code> · iteration {n} · generated {now()}</p>
<p><b>Your call:</b> is the student's session as good as the reference? Record it with
<code>distill.py accept {e(str(run))} --iter {n} --decision pass|fail --note "..."</code></p>
<h2>Task</h2><pre>{e((run / 'prompt.md').read_text())}</pre>
<div class=cols>{panel('reference', ref_ev)}<div>{''.join(trials)}</div></div>
<h2>Ledger</h2><div class=tbl><table><tr><th>iter</th><th>trial</th><th>verdict</th><th>score</th><th>note</th></tr>{led}</table></div>
<h2>Tokens &amp; Cost</h2><div class=tbl><table><tr><th>session</th><th>harness / model</th><th>input</th><th>uncached</th><th>cached</th><th>output</th><th>reasoning</th><th>cost (API)</th></tr>{usage_rows}</table></div>
{ta_section}
{sa_section}
{kb_section}
<h2>Skill used in iteration {n}</h2><pre>{e(skill)}</pre>
"""
    out = run / "report.html"
    out.write_text(page)
    print(out)


def record_conversation(run, skill_dir, task_id=None, conversation_id="", start_line=None):
    """Archive reference conversation thread and reproducer state into <skill_dir>/conversations/<task_id>/."""
    run = Path(run).resolve()
    cfg = load(run)
    tid = task_id or run.name
    conv_dir = Path(skill_dir).resolve() / "conversations" / tid
    conv_dir.mkdir(parents=True, exist_ok=True)

    for rel, dst_name in (
        ("prompt.md", "prompt.md"),
        ("acceptance.md", "acceptance.md"),
        ("checks.sh", "checks.sh"),
        ("reference/reference.md", "reference.md"),
        ("reference/reference.json", "reference.json"),
    ):
        src = run / rel
        if src.exists():
            shutil.copy2(src, conv_dir / dst_name)

    ref_log = Path(cfg["reference_log"]) if cfg.get("reference_log") else None
    has_transcript = False
    if ref_log and ref_log.exists():
        shutil.copy2(ref_log, conv_dir / "transcript.jsonl")
        has_transcript = True

    base = cfg.get("base") or {}
    base_spec = "empty" if base.get("kind") == "empty" else f"{base.get('path', '.')}@{base.get('ref', 'HEAD')}"
    reproducer = {
        "recorded_at": now(),
        "task_id": tid,
        "skill_name": cfg.get("name"),
        "mode": cfg.get("mode", "live"),
        "variant": cfg.get("variant", ""),
        "unit_tests": cfg.get("unit_tests", ""),
        "extra_skills": cfg.get("extra_skills", []),
        "depends_on": cfg.get("depends_on", []),
        "source_conversation_id": conversation_id or cfg.get("source_conversation_id", ""),
        "transcript_start_line": start_line if start_line is not None else cfg.get("transcript_start_line"),
        "student": f"{cfg.get('adapter', '')}:{cfg.get('model', '')}",
        "student_args": cfg.get("student_args", ""),
        "env": cfg.get("env", {}),
        "base": base,
        "base_spec": base_spec,
        "setup": cfg.get("setup", ""),
        "timeout_min": cfg.get("timeout_min", 90),
        "has_transcript": has_transcript,
        "prompt": (run / "prompt.md").read_text() if (run / "prompt.md").exists() else "",
    }
    (conv_dir / "reproducer.json").write_text(json.dumps(reproducer, indent=2) + "\n")

    rerun = f"""#!/usr/bin/env bash
set -euo pipefail
# Rerun distillation from this archived conversation + reproducer bundle.
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_RUN="${{1:-runs/{tid}-rerun}}"
DISTILL_PY="${{DISTILL_PY:-{HERE / 'distill.py'}}}"
python3 "$DISTILL_PY" init "$OUT_RUN" \\
  --name {json.dumps(cfg.get('name', tid))} \\
  --prompt "$DIR/prompt.md" \\
  --student {json.dumps(reproducer['student'])} \\
  --base {json.dumps(base_spec)} \\
  --setup {json.dumps(cfg.get('setup', ''))} \\
  --reference "$DIR/transcript.jsonl" \\
  --timeout-min {cfg.get('timeout_min', 90)} \\
  --force
cp "$DIR/acceptance.md" "$OUT_RUN/acceptance.md" 2>/dev/null || true
cp "$DIR/checks.sh" "$OUT_RUN/checks.sh" 2>/dev/null || true
chmod +x "$OUT_RUN/checks.sh" 2>/dev/null || true
echo "Initialized rerun at $OUT_RUN"
"""
    rerun_path = conv_dir / "rerun.sh"
    rerun_path.write_text(rerun)
    rerun_path.chmod(0o755)
    return conv_dir


def cmd_record(a):
    run = Path(a.run).resolve()
    dest = Path(a.dest) if a.dest else (run / "skill")
    conv_dir = record_conversation(run, dest, task_id=a.task_id, conversation_id=a.conversation_id or "",
                                   start_line=a.start_line)
    print(f"recorded conversation & reproducer state -> {conv_dir}")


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


def _run_has_pass(dep_run: Path) -> tuple[bool, str]:
    """Return whether a prerequisite run has an accepted pass or all-match latest iteration."""
    if not (dep_run / "run.json").exists():
        return False, "missing run.json"
    rs = rows(dep_run)
    for r in reversed(rs):
        if r.get("kind") == "decision":
            return (r.get("decision") == "pass"), f"decision={r.get('decision')} (iter {r.get('iter')})"
    verdicts = [r for r in rs if r.get("kind") == "verdict"]
    if not verdicts:
        return False, "no verdicts recorded yet"
    last_i = max(int(r["iter"]) for r in verdicts)
    cur = [r for r in verdicts if int(r["iter"]) == last_i]
    ok = bool(cur) and all(r.get("verdict") == "match" for r in cur)
    matches = sum(1 for r in cur if r.get("verdict") == "match")
    return ok, f"iter {last_i}: {matches}/{len(cur)} match"


def cmd_check_unit(a):
    """Run local deterministic unit tests, prerequisite subskill gates, and optional reference checks."""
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

    if getattr(a, "check_reference", False) and (run / "checks.sh").exists() and cfg.get("reference_workspace"):
        rc = collect(Path(cfg["reference_workspace"]), run / "reference" / "evidence", run / "checks.sh",
                     trace=Path(cfg["reference_log"]) if cfg.get("reference_log") else None)
        print(f"  [{'PASS' if rc == 0 else 'FAIL'}] reference checks.sh exit={rc}")
        if rc != 0:
            failed = True

    if getattr(a, "validate_skill", False) and (run / "skill" / "SKILL.md").is_file():
        val_mod = _load_mini_skill("validate_skill", VALIDATE_SKILL_SCRIPT)
        repo_root = Path(cfg["base"]["path"]).resolve() if (cfg.get("base") or {}).get("kind") == "git" else (run / "skill")
        vres = val_mod.validate_skill(run / "skill", repo_root=repo_root, python_exe=sys.executable)
        print(f"  [{'PASS' if vres['ok'] else 'FAIL'}] validate-skill ({len(vres['errors'])} error(s))")
        if not vres["ok"]:
            for err in vres["errors"]:
                print(f"    - {err}")
            failed = True

    if failed:
        raise SystemExit(1)
    print(f"check-unit PASS: {run.name}")


def cmd_suite(a):
    """Manage a JSON suite of modular subskill/variant distillation runs."""
    suite_path = Path(a.suite).resolve()
    spec = json.loads(suite_path.read_text())
    cases = spec.get("cases") or []
    defaults = spec.get("defaults") or {}
    root = (suite_path.parent / spec.get("runs_dir", "runs")).resolve()
    selected = set(a.only.split(",")) if getattr(a, "only", None) else None
    any_fail = False

    if a.action == "status":
        print(f"{'case':28} {'mode':12} {'variant':14} {'gate':10} {'detail'}")
        for c in cases:
            cid = c["id"]
            if selected and cid not in selected:
                continue
            rdir = root / cid
            if not (rdir / "run.json").exists():
                print(f"{cid:28} {c.get('mode', 'live'):12} {c.get('variant', ''):14} {'UNINIT':10} not initialized")
                continue
            ok, detail = _run_has_pass(rdir)
            rcfg = load(rdir)
            print(f"{cid:28} {rcfg.get('mode', 'live'):12} {rcfg.get('variant', ''):14} {'PASS' if ok else 'OPEN':10} {detail}")
        return

    for c in cases:
        cid = c["id"]
        if selected and cid not in selected:
            continue
        rdir = root / cid
        if a.action == "init":
            merged = {**defaults, **c}
            env_map = {**(defaults.get("env") or {}), **(c.get("env") or {})}
            ns = argparse.Namespace(
                run=str(rdir),
                prompt=str((suite_path.parent / merged["prompt"]).resolve()),
                student=merged["student"],
                base=merged["base"],
                reference=str((suite_path.parent / merged["reference"]).resolve()) if merged.get("reference") else None,
                reference_workspace=str((suite_path.parent / merged["reference_workspace"]).resolve()) if merged.get("reference_workspace") else None,
                name=merged.get("name") or cid,
                mode=merged.get("mode", "live"),
                variant=merged.get("variant", ""),
                seed_skill=str((suite_path.parent / merged["seed_skill"]).resolve()) if merged.get("seed_skill") else None,
                extra_skill=[str((suite_path.parent / p).resolve()) for p in (merged.get("extra_skills") or [])],
                depends_on=[str((root / d).resolve()) for d in (merged.get("depends_on") or [])],
                unit_tests=merged.get("unit_tests", ""),
                student_args=merged.get("student_args", ""),
                env=[f"{k}={v}" for k, v in env_map.items()],
                setup=merged.get("setup", ""),
                tmux=merged.get("tmux") or f"distill-{cid}",
                timeout_min=float(merged.get("timeout_min", 35)),
                serial=bool(merged.get("serial", False)),
                force=bool(a.force),
            )
            cmd_init(ns)
            for fname in ("acceptance.md", "checks.sh"):
                src_key = fname.split(".")[0]
                if merged.get(src_key):
                    src_f = (suite_path.parent / merged[src_key]).resolve()
                    shutil.copy2(src_f, rdir / fname)
                    if fname == "checks.sh":
                        (rdir / fname).chmod(0o755)
        elif a.action == "check-unit":
            try:
                cmd_check_unit(argparse.Namespace(
                    run=str(rdir), unit_cmd=None, check_reference=bool(a.check_reference), ignore_deps=bool(a.ignore_deps)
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
    p.add_argument("--student", required=True, help="adapter:model, e.g. omp:local/deepseek-v4.1-flash")
    p.add_argument("--base", required=True, help="'empty' or /path/to/git/repo[@ref] (the state the reference started from)")
    p.add_argument("--reference", help="reference session log")
    p.add_argument("--reference-workspace", help="where the reference's result lives (for evidence)")
    p.add_argument("--name"); p.add_argument("--student-args"); p.add_argument("--env", action="append")
    p.add_argument("--mode", choices=["unit", "mock", "live", "e2e"], default="live",
                   help="distillation test tier: unit, mock (HW mocker), live (targeted real HW), or e2e")
    p.add_argument("--variant", default="", help="fixture variant tag, e.g. full, missing_keys, partial_80, mock_hw")
    p.add_argument("--seed-skill", help="optional existing skill directory to copy into <run>/skill/")
    p.add_argument("--extra-skill", action="append", help="additional sibling skill dirs mounted into .skill/ for orchestration/e2e")
    p.add_argument("--depends-on", action="append", help="prerequisite subskill run dirs that must pass before promotion")
    p.add_argument("--unit-tests", default="", help="local deterministic unit-test command checked by `distill.py check-unit`")
    p.add_argument("--setup", help="shell command run in every fresh workspace before the student starts")
    p.add_argument("--tmux"); p.add_argument("--timeout-min", type=float, default=90)
    p.add_argument("--serial", action="store_true", help="run trials sequentially instead of in parallel (e.g. for single-GPU benchmarks)")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("check-unit")
    p.add_argument("run")
    p.add_argument("--unit-cmd", help="override unit_tests command from run.json")
    p.add_argument("--check-reference", action="store_true", help="also run checks.sh against reference_workspace")
    p.add_argument("--validate-skill", action="store_true", help="also run session-skill-eval validate_skill.py on <run>/skill")
    p.add_argument("--ignore-deps", action="store_true", help="do not fail on unpassed prerequisite subskills")
    p = sub.add_parser("suite")
    p.add_argument("suite", help="path to suite.json describing subskills/variants")
    p.add_argument("--action", choices=["init", "check-unit", "status"], default="status")
    p.add_argument("--only", help="comma-separated case IDs to filter")
    p.add_argument("--check-reference", action="store_true")
    p.add_argument("--ignore-deps", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("trial"); p.add_argument("run"); p.add_argument("--iter", type=int); p.add_argument("-k", type=int, default=3)
    p.add_argument("--serial", action="store_true", help="run trials sequentially instead of in parallel")
    for c in ("status", "evidence", "report"):
        p = sub.add_parser(c); p.add_argument("run"); p.add_argument("--iter", type=int)
        if c == "evidence":
            p.add_argument("--reference", nargs="?", const=True, default=False,
                           help="collect evidence for the reference workspace instead")
    p = sub.add_parser("wait"); p.add_argument("run"); p.add_argument("--iter", type=int)
    p.add_argument("--timeout", type=int, default=540)
    p = sub.add_parser("verdict"); p.add_argument("run"); p.add_argument("--iter", type=int, required=True)
    p.add_argument("--trial", type=int, required=True)
    p.add_argument("--verdict", required=True, choices=["match", "close", "miss", "broken"])
    p.add_argument("--score", type=float, required=True, help="0-10 against the reference")
    p.add_argument("--divergence"); p.add_argument("--note"); p.add_argument("--fix")
    p = sub.add_parser("audit-tokens")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --trace mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference session log instead of trials")
    p.add_argument("--trace", help="standalone session.jsonl path when run is omitted")
    p.add_argument("--usage", help="optional standalone usage.json path")
    p.add_argument("--refresh", action="store_true", help="recompute token_audit.json from session.jsonl")
    p.add_argument("--for-agent", action="store_true", help="include clipped evidence snippets and teacher-agent routing directive")
    p.add_argument("--json", action="store_true", help="emit structured token_audit_v2 JSON")
    p = sub.add_parser("audit-scripts")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --session-log mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference session log instead of trials")
    p.add_argument("--session-log", help="standalone session.jsonl path when run is omitted")
    p.add_argument("--skill", help="target skill directory to measure script coverage against")
    p.add_argument("--refresh", action="store_true", help="recompute script_audit.json from session.jsonl")
    p.add_argument("--json", action="store_true", help="emit structured session_skill_audit_v1 JSON")
    p = sub.add_parser("audit-kb")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --repo mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference workspace/log instead of trials")
    p.add_argument("--repo", help="standalone repository root when run is omitted")
    p.add_argument("--session-log", help="optional standalone session.jsonl for live DB bypass / greenfield signals")
    p.add_argument("--config", help="optional declarative audit_config.json path")
    p.add_argument("--refresh", action="store_true", help="recompute memory_kb_audit.json")
    p.add_argument("--for-agent", action="store_true", help="append teacher-agent next-action routing")
    p.add_argument("--json", action="store_true", help="emit structured memory_kb_audit_v2 JSON")
    p.add_argument("--fail-on-error", action="store_true", help="exit 1 if any ERROR finding is present")
    p = sub.add_parser("validate-skill")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --skill mode)")
    p.add_argument("--iter", type=int, help="validate frozen skill from iteration N instead of <run>/skill")
    p.add_argument("--skill", help="standalone skill directory to validate")
    p.add_argument("--repo-root", help="repository root for resolving repo scripts in SKILL.md")
    p.add_argument("--max-lines", type=int, default=220, help="maximum SKILL.md line count (default: 220)")
    p.add_argument("--forbid", action="append", default=[], help="forbidden substring/leak token (repeatable)")
    p.add_argument("--json", action="store_true", help="emit structured JSON")
    p = sub.add_parser("audit-all")
    p.add_argument("run", nargs="?", default=None, help="distill run directory (omit for standalone --repo/--session-log mode)")
    p.add_argument("--iter", type=int); p.add_argument("--trial", type=int)
    p.add_argument("--reference", action="store_true", help="audit the reference workspace and session log")
    p.add_argument("--repo", help="standalone repository root when run is omitted")
    p.add_argument("--session-log", help="standalone session.jsonl path when run is omitted")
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
    p = sub.add_parser("accept"); p.add_argument("run"); p.add_argument("--iter", type=int, required=True)
    p.add_argument("--decision", required=True, choices=["pass", "fail"]); p.add_argument("--note")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
