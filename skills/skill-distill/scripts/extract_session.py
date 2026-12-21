#!/usr/bin/env python3
"""Turn a coding-agent session log into a compact, readable reference.

Supported logs (auto-detected):
  claude        Claude Code transcript   ~/.claude/projects/<slug>/<session>.jsonl
  codex         Codex rollout            ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl
  codex-exec    `codex exec --json` stdout
  command-code  Command Code JSON log    `command-code -p --output-format json`
  omp           oh-my-pi / pi session    ~/.omp/agent/sessions/<slug>/*.jsonl
  antigravity   Antigravity transcript   ~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript.jsonl
  opencode      OpenCode JSON log        `opencode run --format json`
  atif          ATIF canonical JSON      Harbor / SkillsBench Agent Trajectory Interchange Format

Usage:
  extract_session.py LOG [-o reference.md] [--json reference.json] [--atif trace.atif.json]
  extract_session.py --current claude|codex|omp --cwd DIR [-o ...]   # newest session for DIR

System, developer and harness-injected text (AGENTS.md, CLAUDE.md, <system-reminder>, environment
context) is dropped: it is private to the machine and is not part of what the agent did.
Long tool outputs are clipped in the summary only; the original log is never modified.
"""
import argparse, glob, json, os, re, sys
from pathlib import Path

CLIP_CMD = 600      # chars of a command / tool input shown per step
CLIP_OUT = 400      # chars of a tool output shown per step
INJECTED = re.compile(r"<(system-reminder|environment_context|user_instructions|permissions instructions|"
                      r"collaboration_mode|skill|turn_aborted)[^>]*>.*?</\1>", re.S)
INJECTED_PREFIX = ("# AGENTS.md instructions", "<environment_context>", "<user_instructions>", "<INSTRUCTIONS>",
                   "Caveat: The messages below", "<command-name>", "<local-command-stdout>")


def clip(s, n):
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    s = s.strip()
    return s if len(s) <= n else s[:n] + f" …[+{len(s) - n} chars]"


def clean_user(text):
    text = INJECTED.sub("", text or "").strip()
    return "" if text.startswith(INJECTED_PREFIX) else text


def read_jsonl(path):
    raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    # Support single-document JSON (e.g. ATIF trajectory.json) as well as JSONL
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and (
                str(obj.get("schema_version") or "").startswith("ATIF") or isinstance(obj.get("steps"), list)
            ):
                return [obj]
        except json.JSONDecodeError:
            pass
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                pass
    return out


_CC_EVENT_TYPES = {
    "run_start", "turn_start", "message_start", "model_request_start",
    "model_request_end", "message_end", "tool_queued", "tool_running",
    "tool_completed", "tool_failed", "tool_error", "turn_end", "run_end",
}
_EXIT_CODE_ERR_RE = re.compile(r"^Exit code:\s*([1-9]\d*)\s*$", re.MULTILINE)


def _cc_result_is_error(text, obj=None):
    if isinstance(obj, dict) and (obj.get("is_error") or obj.get("isError") or obj.get("error")):
        return True
    return bool(_EXIT_CODE_ERR_RE.search(text or ""))


def detect(rows):
    for o in rows[:50]:
        if str(o.get("schema_version") or "").startswith("ATIF") and isinstance(o.get("steps"), list):
            return "atif"
        t = o.get("type")
        if t == "event" and isinstance(o.get("event"), dict) and o["event"].get("type") in _CC_EVENT_TYPES:
            return "command-code"
        if t == "result" and "sessionId" in o and ("finalText" in o or "usage" in o):
            return "command-code"
        if t in ("session_meta", "response_item", "turn_context"):
            return "codex"
        if t in ("thread.started", "item.completed", "item.started", "turn.started"):
            return "codex-exec"
        if t == "session" and "version" in o or t == "model_change":
            return "omp"
        if t in ("user", "assistant") and "message" in o:
            return "claude"
        if t in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC") and "step_index" in o:
            return "antigravity"
        if t in ("text", "tool_use", "step_start", "step_finish") and isinstance(o.get("part"), dict):
            return "opencode"
    raise SystemExit("unknown session format")


def text_of(content):
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if isinstance(b, dict):
            if b.get("type") in ("text", "input_text", "output_text"):
                parts.append(b.get("text", ""))
        elif isinstance(b, str):
            parts.append(b)
    return "\n".join(parts)


# Each parser yields events: ("user", text) ("assistant", text) ("tool", name, input) ("result", output, is_error)

def parse_claude(rows):
    for o in rows:
        if o.get("isMeta") or o.get("isSidechain"):
            continue
        m = o.get("message") or {}
        c = m.get("content")
        if o.get("type") == "user":
            if isinstance(c, str):
                t = clean_user(c)
                if t:
                    yield ("user", t)
                continue
            for b in c or []:
                if b.get("type") == "tool_result":
                    yield ("result", text_of(b.get("content")), bool(b.get("is_error")))
                elif b.get("type") == "text":
                    t = clean_user(b.get("text"))
                    if t:
                        yield ("user", t)
        elif o.get("type") == "assistant":
            for b in c or []:
                if b.get("type") == "text" and b.get("text", "").strip():
                    yield ("assistant", b["text"])
                elif b.get("type") == "tool_use":
                    yield ("tool", b.get("name"), b.get("input"))


def parse_codex(rows):
    for o in rows:
        if o.get("type") != "response_item":
            continue
        p = o.get("payload") or {}
        t = p.get("type")
        if t == "message":
            role = p.get("role")
            txt = text_of(p.get("content"))
            if role == "user":
                txt = clean_user(txt)
                if txt:
                    yield ("user", txt)
            elif role == "assistant" and txt.strip():
                yield ("assistant", txt)
        elif t in ("function_call", "custom_tool_call", "local_shell_call"):
            args = p.get("arguments") or p.get("input") or p.get("action")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            yield ("tool", p.get("name") or t, args)
        elif t in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            out = p.get("output")
            yield ("result", text_of(out) if isinstance(out, list) else out, False)


def parse_codex_exec(rows):
    for o in rows:
        if o.get("type") != "item.completed":
            continue
        it = o.get("item") or {}
        t = it.get("type")
        if t == "agent_message":
            yield ("assistant", it.get("text", ""))
        elif t == "command_execution":
            yield ("tool", "shell", {"command": it.get("command")})
            yield ("result", it.get("aggregated_output", ""), it.get("exit_code") not in (0, None))
        elif t == "file_change":
            yield ("tool", "file_change", {"changes": it.get("changes")})
            yield ("result", it.get("status", ""), it.get("status") == "failed")
        elif t in ("mcp_tool_call", "web_search", "todo_list"):
            yield ("tool", t, {k: v for k, v in it.items() if k not in ("id", "type")})


def parse_omp(rows):
    for o in rows:
        if o.get("type") != "message":
            continue
        m = o.get("message") or {}
        role = m.get("role")
        if role == "user":
            t = clean_user(text_of(m.get("content")))
            if t:
                yield ("user", t)
        elif role == "assistant":
            for b in m.get("content") or []:
                if b.get("type") == "text" and b.get("text", "").strip():
                    yield ("assistant", b["text"])
                elif b.get("type") == "toolCall":
                    yield ("tool", b.get("name"), b.get("arguments"))
        elif role == "toolResult":
            yield ("result", text_of(m.get("content")), bool(m.get("isError")))


def parse_antigravity(rows):
    for o in rows:
        t = o.get("type")
        if t == "USER_INPUT":
            txt = str(o.get("content", ""))
            m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", txt, re.S)
            txt = clean_user(m.group(1) if m else txt)
            if txt:
                yield ("user", txt)
        elif t == "PLANNER_RESPONSE":
            txt = str(o.get("content", "")).strip()
            if txt:
                yield ("assistant", txt)
            for tc in o.get("tool_calls") or []:
                args = tc.get("args")
                if isinstance(args, dict):
                    cleaned = {}
                    for k, v in args.items():
                        if isinstance(v, str) and len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                            try:
                                v = json.loads(v)
                            except json.JSONDecodeError:
                                pass
                        cleaned[k] = v
                    args = cleaned
                yield ("tool", tc.get("name"), args)
        elif t == "GENERIC":
            is_err = o.get("exit_code") not in (0, None) or o.get("status") == "ERROR"
            yield ("result", str(o.get("content", "")), is_err)


def parse_opencode(rows):
    for o in rows:
        t = o.get("type")
        part = o.get("part") if isinstance(o.get("part"), dict) else {}
        if t == "text":
            txt = str(part.get("text") or o.get("text") or "").strip()
            if txt:
                yield ("assistant", txt)
        elif t == "user":
            txt = clean_user(str(part.get("text") or o.get("text") or ""))
            if txt:
                yield ("user", txt)
        elif t == "tool_use":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            tname = str(part.get("tool") or part.get("name") or "tool")
            inp = state.get("input") if "input" in state else part.get("input")
            yield ("tool", tname, inp)
            out = state.get("output") if "output" in state else state.get("error")
            status = str(state.get("status") or "")
            is_err = status in ("error", "failed") or bool(state.get("error"))
            if out is not None or is_err:
                yield ("result", str(out or ""), is_err)


def parse_atif(rows):
    for o in rows:
        for step in o.get("steps") or []:
            if not isinstance(step, dict):
                continue
            src = str(step.get("source") or "")
            msg = str(step.get("message") or "").strip()
            if src == "user":
                cleaned = clean_user(msg)
                if cleaned:
                    yield ("user", cleaned)
            elif src == "agent" and msg:
                yield ("assistant", msg)
            obs_results = {}
            obs = step.get("observation")
            if isinstance(obs, dict):
                for r in obs.get("results") or []:
                    if isinstance(r, dict):
                        cid = str(r.get("source_call_id") or "")
                        obs_results.setdefault(cid, []).append(r)
            matched_ids = set()
            for tc in step.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                cid = str(tc.get("tool_call_id") or "")
                fname = str(tc.get("function_name") or tc.get("name") or "tool")
                args = tc.get("arguments")
                yield ("tool", fname, args)
                if cid and cid in obs_results:
                    matched_ids.add(cid)
                    for r in obs_results[cid]:
                        ec = r.get("exit_code")
                        is_err = bool(r.get("is_error")) or (ec not in (0, None))
                        yield ("result", str(r.get("content") or ""), is_err)
            if isinstance(obs, dict):
                for r in obs.get("results") or []:
                    if not isinstance(r, dict):
                        continue
                    cid = str(r.get("source_call_id") or "")
                    if cid and cid in matched_ids:
                        continue
                    ec = r.get("exit_code")
                    is_err = bool(r.get("is_error")) or (ec not in (0, None))
                    yield ("result", str(r.get("content") or ""), is_err)


def parse_command_code(rows):
    # Prefer the complete ordered message list from run_end.result.nextState.messages when available
    # because it includes the initial user prompt alongside all tool calls and results.
    next_msgs = None
    for o in reversed(rows):
        if o.get("type") == "event" and isinstance(o.get("event"), dict):
            ev = o["event"]
            if ev.get("type") == "run_end":
                res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
                ns = res.get("nextState") if isinstance(res.get("nextState"), dict) else {}
                if isinstance(ns.get("messages"), list) and ns["messages"]:
                    next_msgs = ns["messages"]
                    break
    if next_msgs is not None:
        for m in next_msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role == "user":
                if isinstance(content, str):
                    txt = clean_user(content)
                    if txt:
                        yield ("user", txt)
                    continue
                for b in content or []:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "tool_result":
                        txt = text_of(b.get("content"))
                        yield ("result", txt, _cc_result_is_error(txt, b))
                    elif bt == "text":
                        txt = clean_user(b.get("text"))
                        if txt:
                            yield ("user", txt)
            elif role == "assistant":
                for b in content or []:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text" and b.get("text", "").strip():
                        yield ("assistant", b["text"])
                    elif bt == "tool_use":
                        yield ("tool", b.get("name"), b.get("input"))
        return

    # Fallback for truncated/timed-out streams without run_end: parse streaming events directly.
    for o in rows:
        if o.get("type") != "event" or not isinstance(o.get("event"), dict):
            continue
        ev = o["event"]
        et = ev.get("type")
        if et == "message_end":
            for b in ev.get("content") or []:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text" and b.get("text", "").strip():
                    yield ("assistant", b["text"])
                elif bt == "tool_use":
                    yield ("tool", b.get("name"), b.get("input"))
        elif et in ("tool_completed", "tool_failed", "tool_error"):
            res = ev.get("result") if ev.get("result") is not None else ev.get("error")
            txt = text_of(res)
            is_err = et != "tool_completed" or _cc_result_is_error(txt, ev)
            yield ("result", txt, is_err)


PARSERS = {
    "claude": parse_claude,
    "codex": parse_codex,
    "codex-exec": parse_codex_exec,
    "command-code": parse_command_code,
    "omp": parse_omp,
    "antigravity": parse_antigravity,
    "opencode": parse_opencode,
    "atif": parse_atif,
}

PATH_KEYS = ("file_path", "path", "filePath", "notebook_path", "Path")


def files_from(name, args):
    files = set()
    if isinstance(args, dict):
        for k in PATH_KEYS:
            if isinstance(args.get(k), str) and name and re.search(r"write|edit|patch|create|notebook", name, re.I):
                files.add(args[k])
        for ch in args.get("changes") or []:
            if isinstance(ch, dict) and ch.get("path"):
                files.add(ch["path"])
    blob = args if isinstance(args, str) else json.dumps(args) if args else ""
    for m in re.finditer(r"\*\*\* (?:Add|Update) File: (\S+)", blob):
        files.add(m.group(1))
    return files


def summarize(path, fmt=None):
    rows = read_jsonl(path)
    fmt = fmt or detect(rows)
    events = list(PARSERS[fmt](rows))
    task = next((e[1] for e in events if e[0] == "user"), "")
    finals = [e[1] for e in events if e[0] == "assistant"]
    steps, files, n_tools, n_err = [], set(), 0, 0
    for e in events:
        if e[0] == "user" and e[1] != task:
            steps.append(f"**user:** {clip(e[1], 1500)}")
        elif e[0] == "assistant":
            steps.append(f"**agent:** {clip(e[1], 1200)}")
        elif e[0] == "tool":
            n_tools += 1
            files |= files_from(e[1], e[2])
            arg = e[2]
            if isinstance(arg, dict) and ("command" in arg or "cmd" in arg or "CommandLine" in arg):
                arg = arg.get("command") or arg.get("cmd") or arg.get("CommandLine")
            steps.append(f"`{e[1]}` {clip(arg, CLIP_CMD)}")
        elif e[0] == "result":
            if e[2]:
                n_err += 1
            if steps:
                steps[-1] += f"\n    → {'ERROR ' if e[2] else ''}{clip(e[1] or '', CLIP_OUT)}"
    return {
        "source": str(path), "format": fmt, "task": task,
        "final": finals[-1] if finals else "",
        "user_turns": sum(1 for e in events if e[0] == "user"),
        "tool_calls": n_tools, "tool_errors": n_err,
        "files_written": sorted(files), "steps": steps,
    }


def to_markdown(s):
    out = [f"# Session reference ({s['format']})", "",
           f"tool calls: {s['tool_calls']} · tool errors: {s['tool_errors']} · user turns: {s['user_turns']}", "",
           "## Task (first user message)", "", s["task"], "",
           "## Final answer", "", s["final"], "",
           "## Files written", ""] + [f"- {f}" for f in s["files_written"]] + ["", "## Steps", ""]
    out += [f"{i + 1}. {st}" for i, st in enumerate(s["steps"])]
    return "\n".join(out) + "\n"


def current(kind, cwd):
    cwd = os.path.realpath(cwd)
    home = Path.home()
    if kind == "claude":
        slug = re.sub(r"[^A-Za-z0-9]", "-", cwd)
        cands = glob.glob(str(home / ".claude/projects" / slug / "*.jsonl"))
    elif kind == "omp":
        cands = glob.glob(str(home / ".omp/agent/sessions/*/*.jsonl"))
        cands = [c for c in cands if _first_cwd(c) == cwd]
    else:
        cands = sorted(glob.glob(str(home / ".codex/sessions/*/*/*/rollout-*.jsonl")), key=os.path.getmtime)[-200:]
        cands = [c for c in cands if _first_cwd(c) == cwd]
    if not cands:
        raise SystemExit(f"no {kind} session found for {cwd}")
    return max(cands, key=os.path.getmtime)


def _first_cwd(path):
    try:
        with open(path) as f:
            for _ in range(20):
                o = json.loads(f.readline() or "{}")
                c = (o.get("payload") or {}).get("cwd") or o.get("cwd")
                if c:
                    return os.path.realpath(c)
    except Exception:
        pass
    return None


def to_atif(path, fmt=None, usage=None, session_id=None, model_name=None):
    """Normalize any supported coding-agent session log into canonical ATIF v1.6 JSON."""
    rows = read_jsonl(path)
    fmt = fmt or detect(rows)
    if fmt == "atif" and rows:
        return rows[0]
    events = list(PARSERS[fmt](rows))
    steps = []
    step_id = 0
    call_seq = 0
    cur_agent_step = None
    pending_call_ids = []

    def _flush_agent():
        nonlocal cur_agent_step, pending_call_ids
        if cur_agent_step is not None:
            steps.append(cur_agent_step)
            cur_agent_step = None
            pending_call_ids = []

    for ev in events:
        kind = ev[0]
        if kind == "user":
            _flush_agent()
            step_id += 1
            steps.append({"step_id": step_id, "source": "user", "message": ev[1]})
        elif kind == "assistant":
            if cur_agent_step is not None and (cur_agent_step.get("tool_calls") or cur_agent_step.get("message")):
                _flush_agent()
            step_id += 1
            cur_agent_step = {"step_id": step_id, "source": "agent", "message": ev[1]}
        elif kind == "tool":
            if cur_agent_step is None:
                step_id += 1
                cur_agent_step = {"step_id": step_id, "source": "agent", "message": ""}
            call_seq += 1
            cid = f"call_{call_seq}"
            args = ev[2] if isinstance(ev[2], dict) else ({"raw": ev[2]} if ev[2] is not None else {})
            cur_agent_step.setdefault("tool_calls", []).append(
                {"tool_call_id": cid, "function_name": str(ev[1] or "tool"), "arguments": args}
            )
            pending_call_ids.append(cid)
        elif kind == "result":
            if cur_agent_step is None:
                step_id += 1
                cur_agent_step = {"step_id": step_id, "source": "agent", "message": ""}
            cid = pending_call_ids.pop(0) if pending_call_ids else ""
            res_obj = {"source_call_id": cid, "content": str(ev[1] or ""), "is_error": bool(ev[2])}
            cur_agent_step.setdefault("observation", {"results": []})["results"].append(res_obj)
    _flush_agent()

    u = usage if isinstance(usage, dict) else {}
    models = u.get("models") or []
    resolved_model = model_name or (models[-1] if models else None)
    final_metrics = {
        "total_prompt_tokens": u.get("input_tokens"),
        "total_cached_tokens": u.get("cached_input_tokens"),
        "total_completion_tokens": u.get("output_tokens"),
        "total_reasoning_tokens": u.get("reasoning_tokens"),
        "total_cost_usd": u.get("cost_usd"),
        "total_steps": len(steps),
    }
    return {
        "schema_version": "ATIF-v1.6",
        "session_id": session_id or Path(path).stem,
        "agent": {
            "name": fmt,
            "model_name": resolved_model,
            "extra": {"source_format": fmt, "source_path": str(path)},
        },
        "steps": steps,
        "final_metrics": final_metrics,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?")
    ap.add_argument("--current", choices=["claude", "codex", "omp"])
    ap.add_argument("--cwd", default=os.getcwd())
    ap.add_argument("--format", choices=list(PARSERS))
    ap.add_argument("-o", "--out")
    ap.add_argument("--json")
    ap.add_argument("--atif", help="Write canonical ATIF v1.6 trajectory JSON to this path")
    a = ap.parse_args()
    log = a.log or (current(a.current, a.cwd) if a.current else None)
    if not log:
        ap.error("give LOG or --current")
    s = summarize(log, a.format)
    md = to_markdown(s)
    if a.out:
        Path(a.out).write_text(md)
        print(f"wrote {a.out} ({s['tool_calls']} tool calls, {len(s['files_written'])} files) from {log}")
    elif not a.atif:
        sys.stdout.write(md)
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2, ensure_ascii=False))
    if a.atif:
        atif_doc = to_atif(log, fmt=a.format)
        Path(a.atif).write_text(json.dumps(atif_doc, indent=2, ensure_ascii=False) + "\n")
        if not a.out:
            print(f"wrote ATIF {a.atif} ({len(atif_doc['steps'])} steps) from {log}")


if __name__ == "__main__":
    main()
