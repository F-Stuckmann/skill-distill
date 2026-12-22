#!/usr/bin/env python3
"""Generalized, domain-agnostic single-session token-spend & tool-friction auditor.

Works across ANY repository, language, CLI, or MCP tool (and across `codex-exec`, `codex`,
`claude`, `omp`, and `antigravity` transcripts) without hardcoding domain-specific scripts.

Detects universal agent token-waste mechanisms:
  1. TOOL_SOURCE_READ_BEFORE_USE — agent read a tool's own source code before calling it
     (structural proof that tool docs/flags/output schema were unclear).
  2. TOOL_USAGE_UNCLEAR          — agent ran `--help` lookups or hit usage/arg/schema errors
     and retried the same tool.
  3. TOOL_OUTPUT_TOO_VERBOSE     — a tool dumped large output into context early in the run,
     causing quadratic cached-input re-read amplification across remaining turns.
  4. OUTPUT_REPARSED_BY_AGENT    — agent wrote ad-hoc python/jq/awk/sed post-processing right
     after a tool call because the tool's output format wasn't agent-ready.
  5. EARLY_CONTEXT_BLOAT         — >=45% of all session tool output entered in the first 5 steps.
  6. UNBATCHED_READ_STREAK       — >=4 consecutive small read-only exploration turns.
  7. REDUNDANT_CALL              — identical successful read/inspection command repeated.
  8. ERROR_STREAK / HIGH_ERROR_RATE — consecutive failures or elevated error rate.

Emits both structured JSON (`token_audit.json`) and a compact, teacher-agent-ready diagnostic
report (`token_audit.md`) with exact ROI (`est_wasted_tokens`, `est_wasted_usd`), clipped
evidence snippets for fast token-waste triage, and fix
routing (`script_cli` | `skill_doc` | `harness_env`).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


_USAGE_ERR_RE = re.compile(
    r"(?:usage:|unrecognized arguments|invalid choice|required:|missing required|"
    r"unknown option|unknown flag|no such option|KeyError|ValidationError|"
    r"JSONDecodeError|TypeError|ArgumentError|expected .* argument|bad option)",
    re.I,
)
_HELP_FLAG_RE = re.compile(r"(?:\s--help\b|\s-h\b|\bman\s+\S+|\shelp\b)")
_READ_ONLY_SHELL_RE = re.compile(
    r"^\s*(?:ls|cat|head|tail|sed\s+-n|rg|grep|find|wc|file|stat|pwd|which|command\s+-v|git\s+(?:status|diff|log|show|ls-files))\b"
)
_POST_PARSE_RE = re.compile(r"\b(?:jq|awk|python3?\s+-c|python3?\s+-\s*<<|sed\s+-n|cut\s+-|grep\s+)\b")
_FILE_TOKEN_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|sh|js|ts|mjs|cjs|rb|go|rs|cpp|cc|c|h|hpp|mm|json|yaml|yml|toml|md|comp|metal|cu|hip))\b")
_EXEC_SCRIPT_RE = re.compile(
    r"\b(?:python3?(?:\.\d+)?|bash|sh|node|tsx|ruby|perl|uv\s+run)\s+(?:-[uBOsE]+\s+)*([A-Za-z0-9_./-]+\.(?:py|sh|js|ts|mjs|cjs|rb|pl))\b"
)
_READ_FILE_CMD_RE = re.compile(r"\b(?:cat|sed|head|tail|rg|grep|less|more)\b([^\n;|&>]*)")
_WRITE_CMD_RE = re.compile(r"(?:(?:cat|printf|echo)\s*>>?|\btee\b|write_text|json\.dump|<<['\"]?[A-Za-z0-9_]+['\"]?)")
_HEREDOC_START_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")

_WRAPPER_BINS = {"/bin/bash", "bash", "sh", "env", "time", "timeout", "sudo", "uv", "npx", "pnpm", "yarn"}
_INTERPRETERS = {"python", "python3", "node", "ruby", "perl", "go", "cargo"}
_BUILTIN_TOOLS = {
    "read_file", "view_file", "edit_file", "write_file", "read", "edit", "write",
    "grep", "rg", "cat", "ls", "find", "mkdir", "sed", "head", "tail", "wc",
    "shell:read_batch", "shell", "python:inline", "python3:inline", "for", "echo",
}


def _unquote_ag_arg(val: Any) -> Any:
    """Decode Antigravity double-JSON-encoded string tool arguments."""
    if isinstance(val, str) and len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            decoded = json.loads(val)
            if isinstance(decoded, str):
                return decoded
        except Exception:
            pass
    return val


def _strip_heredoc_bodies(inner: str) -> str:
    """Remove heredoc body lines so embedded code/filenames never pollute shell tool-name or path parsing."""
    lines = inner.splitlines()
    out: list[str] = []
    delim: str | None = None
    for ln in lines:
        if delim is not None:
            if ln.strip() == delim:
                delim = None
            continue
        out.append(ln)
        m = _HEREDOC_START_RE.search(ln)
        if m:
            delim = m.group(1)
    return "\n".join(out)


def _strip_shell_wrapper(cmd: str) -> str:
    s = str(_unquote_ag_arg(cmd)).strip()
    m = re.match(r"^(?:/bin/)?(?:ba)?sh\s+-l?c\s+(['\"])(.*)\1\s*$", s, re.S)
    return m.group(2).strip() if m else s


_READ_BINS = {"cat", "head", "tail", "sed", "rg", "grep", "ls", "find", "wc", "file", "stat", "pwd", "which", "git status", "git diff", "git log"}
_NOT_FOUND_ERR_RE = re.compile(r"(?:No such file or directory|cannot access|not found)", re.I)
_TMP_FILE_RE = re.compile(r"(/tmp/[A-Za-z0-9_./-]+|scratch/[A-Za-z0-9_./-]+)")


def _split_subcommands(inner: str) -> list[str]:
    clean = _strip_heredoc_bodies(inner)
    parts: list[str] = []
    for raw_ln in clean.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        for seg in re.split(r"\s*(?:&&|\|\||;)\s*", ln):
            s = seg.strip()
            if s:
                parts.append(s)
    return parts


def _infer_shell_tool_name(raw_cmd: str) -> str:
    """Infer a concise, domain-agnostic tool identifier from a shell command line."""
    inner = _strip_shell_wrapper(raw_cmd)
    clean_inner = _strip_heredoc_bodies(inner)
    subcmds = _split_subcommands(clean_inner)
    # 1. Prefer an explicitly EXECUTED script in any subcommand (not an argument to cat/sed/rg)
    for seg in subcmds:
        m_exec = _EXEC_SCRIPT_RE.match(re.sub(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"[^\"]*\"|\S+)\s+)+", "", seg))
        if m_exec:
            return Path(m_exec.group(1).strip("\"'")).name
    # 2. If multiple read-only subcommands were batched, label honestly as shell:read_batch
    if len(subcmds) >= 2 and _is_read_only_shell(clean_inner):
        return "shell:read_batch"
    first_line = subcmds[0] if subcmds else clean_inner
    # Strip leading env var assignments like FOO=1 BAR=2
    first_line = re.sub(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"[^\"]*\"|\S+)\s+)+", "", first_line)
    # Strip heredoc redirection suffixes before tokenization so `python3 <<'PY'` parses cleanly
    has_heredoc = bool(_HEREDOC_START_RE.search(first_line))
    first_line_no_hd = _HEREDOC_START_RE.sub("", first_line).strip()
    try:
        toks = shlex.split(first_line_no_hd, posix=True)
    except ValueError:
        toks = first_line_no_hd.split()
    if not toks:
        return "shell"
    idx = 0
    while idx < len(toks) and Path(toks[idx].strip("\"'")).name in _WRAPPER_BINS:
        idx += 1
        while idx < len(toks) and toks[idx].startswith("-"):
            idx += 1
    if idx >= len(toks):
        return Path(toks[0].strip("\"';|&")).name
    bin_name = Path(toks[idx].strip("\"';|&")).name
    if bin_name in _INTERPRETERS:
        j = idx + 1
        while j < len(toks) and toks[j] in ("-u", "-B", "-O", "-s", "-E"):
            j += 1
        if j >= len(toks):
            return f"{bin_name}:inline" if has_heredoc else bin_name
        nxt = toks[j].strip("\"';|&")
        if nxt == "-m" and j + 1 < len(toks):
            return f"{bin_name}:{toks[j + 1].strip('\"\' ;|&')}"
        if nxt in ("-c", "-") or nxt.startswith("<<"):
            return f"{bin_name}:inline"
        if not nxt.startswith("-"):
            return Path(nxt).name
    if bin_name in ("git", "npm", "pytest", "unittest", "docker", "kubectl", "make") and idx + 1 < len(toks) and not toks[idx + 1].startswith("-"):
        return f"{bin_name} {toks[idx + 1].strip('\"\' ;|&')}"
    return bin_name


def _extract_read_paths(raw_cmd: str) -> set[str]:
    inner = _strip_heredoc_bodies(_strip_shell_wrapper(raw_cmd))
    paths: set[str] = set()
    for seg in _split_subcommands(inner):
        if _WRITE_CMD_RE.search(seg) or ">" in seg:
            continue
        for m in _READ_FILE_CMD_RE.finditer(seg):
            for fm in _FILE_TOKEN_RE.finditer(m.group(1)):
                paths.add(Path(fm.group(1)).name)
    return paths


def _extract_exec_scripts(raw_cmd: str) -> set[str]:
    inner = _strip_heredoc_bodies(_strip_shell_wrapper(raw_cmd))
    out = {Path(m.group(1)).name for m in _EXEC_SCRIPT_RE.finditer(inner)}
    # Also catch direct `./foo.sh` or `path/to/tool` invocations
    for m in re.finditer(r"(?:^|[;&|\n]\s*)(?:\./|[A-Za-z0-9_./-]+/)([A-Za-z0-9_.-]+\.(?:py|sh|js|ts|exe))\b", inner):
        out.add(Path(m.group(1)).name)
    return out


def _is_read_only_shell(raw_cmd: str) -> bool:
    inner = _strip_shell_wrapper(raw_cmd)
    if _WRITE_CMD_RE.search(inner):
        return False
    clean = _strip_heredoc_bodies(inner)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return False
    return all(bool(_READ_ONLY_SHELL_RE.match(ln)) for ln in lines)


def _clip(text: str, head: int = 160, tail: int = 120) -> tuple[str, str]:
    flat = " ".join(text.split())
    if len(flat) <= head + tail + 10:
        return flat[:head], ""
    return flat[:head], flat[-tail:]


def _extract_events(trace_path: Path | None) -> list[dict[str, Any]]:
    """Normalize tool calls from codex-exec, codex, claude, command-code, omp, antigravity, opencode, or ATIF trajectories."""
    if trace_path is None or not trace_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    pending_claude: dict[str, tuple[str, str, dict[str, Any]]] = {}
    pending_agy: list[tuple[str, str, str | None]] = []
    pending_cc: dict[str, tuple[str, str, dict[str, Any]]] = {}
    saw_cc_stream_results = False
    fallback_cc_messages: list[dict[str, Any]] | None = None
    cc_exit_re = re.compile(r"^Exit code:\s*([1-9]\d*)\s*$", re.MULTILINE)

    raw_text = trace_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        return []

    # 0. Canonical ATIF JSON document (Harbor / SkillsBench / extract_session --atif)
    if raw_text.startswith("{"):
        try:
            doc = json.loads(raw_text)
        except Exception:
            doc = None
        if isinstance(doc, dict) and str(doc.get("schema_version") or "").startswith("ATIF") and isinstance(doc.get("steps"), list):
            for step in doc["steps"]:
                if not isinstance(step, dict):
                    continue
                obs_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
                obs = step.get("observation")
                if isinstance(obs, dict):
                    for r in obs.get("results") or []:
                        if isinstance(r, dict):
                            obs_map[str(r.get("source_call_id") or "")].append(r)
                for tc in step.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("tool_call_id") or "")
                    name = str(tc.get("function_name") or tc.get("name") or "tool")
                    args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {"raw": tc.get("arguments")}
                    cmd_s = str(args.get("command") or args.get("CommandLine") or args.get("file_path") or args.get("path") or args.get("Path") or json.dumps(args))
                    res_list = obs_map.get(cid) or (obs_map.get("")[:1] if obs_map.get("") else [])
                    out_s = "\n".join(str(r.get("content") or "") for r in res_list)
                    ec = res_list[0].get("exit_code") if res_list else None
                    is_err = any(bool(r.get("is_error")) or (r.get("exit_code") not in (0, None)) for r in res_list)
                    is_shell = name.lower() in ("bash", "shell", "exec", "run_command", "local_shell_call", "shell_command")
                    fpath = args.get("file_path") or args.get("path") or args.get("Path")
                    read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and "read" in name.lower() else set())
                    exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
                    head, tail = _clip(out_s)
                    events.append(
                        {
                            "tool_kind": "shell" if is_shell else ("file_read" if "read" in name.lower() else "tool"),
                            "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else name,
                            "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{name}({cmd_s[:120]})",
                            "in_bytes": len(cmd_s),
                            "out_bytes": len(out_s),
                            "exit_code": ec if ec is not None else (1 if is_err else 0),
                            "is_error": is_err,
                            "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (name.lower() in ("read", "read_file", "view_file", "grep", "glob", "search", "ls")),
                            "read_paths": read_paths,
                            "exec_scripts": exec_scripts,
                            "out_head": head,
                            "out_tail": tail,
                        }
                    )
            return events

    for raw_line in raw_text.splitlines():
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        # 1. codex exec --json
        it = obj.get("item")
        if isinstance(it, dict) and it.get("type") == "command_execution" and it.get("status") in ("completed", "failed"):
            cmd = str(it.get("command") or "")
            out = str(it.get("aggregated_output") or "")
            ec = it.get("exit_code")
            head, tail = _clip(out)
            events.append(
                {
                    "tool_kind": "shell",
                    "tool_name": _infer_shell_tool_name(cmd),
                    "cmd": _strip_shell_wrapper(cmd),
                    "in_bytes": len(cmd),
                    "out_bytes": len(out),
                    "exit_code": ec,
                    "is_error": ec not in (0, None),
                    "is_read_only": _is_read_only_shell(cmd),
                    "read_paths": _extract_read_paths(cmd),
                    "exec_scripts": _extract_exec_scripts(cmd),
                    "out_head": head,
                    "out_tail": tail,
                }
            )
            continue

        # 1b. codex rollout JSONL (response_item function_call / custom_tool_call / local_shell_call)
        if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
            pl = obj["payload"]
            pt = pl.get("type")
            if pt in ("function_call", "custom_tool_call", "local_shell_call"):
                cid = str(pl.get("call_id") or pl.get("id") or "")
                tname = str(pl.get("name") or pt)
                raw_args = pl.get("arguments") or pl.get("input") or pl.get("action")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                cmd_s = str(parsed_args.get("command") or parsed_args.get("cmd") or parsed_args.get("file_path") or parsed_args.get("path") or json.dumps(parsed_args))
                pending_claude[cid] = (tname, cmd_s, parsed_args)
                continue
            if pt in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
                cid = str(pl.get("call_id") or pl.get("id") or "")
                tname, cmd_s, inp = pending_claude.pop(cid, ("tool", "", {}))
                out_raw = pl.get("output")
                out_s = out_raw if isinstance(out_raw, str) else json.dumps(out_raw or "")
                m_ec = cc_exit_re.search(out_s)
                is_err = bool(m_ec)
                ec = int(m_ec.group(1)) if m_ec else 0
                is_shell = tname.lower() in ("bash", "shell", "exec", "exec_command", "run_command", "local_shell_call", "shell_command")
                fpath = inp.get("file_path") or inp.get("path")
                is_fread = tname.lower() in ("read", "read_file", "view_file")
                read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and is_fread else set())
                exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
                head, tail = _clip(out_s)
                events.append(
                    {
                        "tool_kind": "shell" if is_shell else ("file_read" if is_fread else "tool"),
                        "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else tname,
                        "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{tname}({cmd_s[:120]})",
                        "in_bytes": len(cmd_s),
                        "out_bytes": len(out_s),
                        "exit_code": ec,
                        "is_error": is_err,
                        "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (tname.lower() in ("read", "read_file", "view_file", "grep", "glob", "search", "ls")),
                        "read_paths": read_paths,
                        "exec_scripts": exec_scripts,
                        "out_head": head,
                        "out_tail": tail,
                    }
                )
                continue

        # 1c. opencode JSON log (type == "tool_use" with part.state)
        if obj.get("type") == "tool_use" and isinstance(obj.get("part"), dict):
            part = obj["part"]
            state_d = part.get("state") if isinstance(part.get("state"), dict) else {}
            tname = str(part.get("tool") or part.get("name") or "tool")
            inp = state_d.get("input") if isinstance(state_d.get("input"), dict) else (part.get("input") if isinstance(part.get("input"), dict) else {})
            cmd_s = str(inp.get("command") or inp.get("file_path") or inp.get("path") or json.dumps(inp))
            out_s = str(state_d.get("output") if "output" in state_d else (state_d.get("error") or ""))
            is_err = str(state_d.get("status") or "") in ("error", "failed") or bool(state_d.get("error"))
            is_shell = tname.lower() in ("bash", "shell", "exec", "run_command", "shell_command")
            fpath = inp.get("file_path") or inp.get("path")
            is_fread = tname.lower() in ("read", "read_file", "view_file")
            head, tail = _clip(out_s)
            events.append(
                {
                    "tool_kind": "shell" if is_shell else ("file_read" if is_fread else "tool"),
                    "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else tname,
                    "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{tname}({cmd_s[:120]})",
                    "in_bytes": len(cmd_s),
                    "out_bytes": len(out_s),
                    "exit_code": 1 if is_err else 0,
                    "is_error": is_err,
                    "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (tname.lower() in ("read", "read_file", "view_file", "grep", "glob", "search", "ls")),
                    "read_paths": _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and is_fread else set()),
                    "exec_scripts": _extract_exec_scripts(cmd_s) if is_shell else set(),
                    "out_head": head,
                    "out_tail": tail,
                }
            )
            continue

        # 2. antigravity transcript (PLANNER_RESPONSE tool_calls paired with GENERIC results)
        if obj.get("type") == "PLANNER_RESPONSE" and isinstance(obj.get("tool_calls"), list):
            for tc in obj["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name") or "tool")
                raw_targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                targs = {k: _unquote_ag_arg(v) for k, v in raw_targs.items()}
                cmd_val = (
                    targs.get("CommandLine")
                    or targs.get("Path")
                    or targs.get("AbsolutePath")
                    or targs.get("TargetFile")
                    or targs.get("SearchPath")
                    or targs.get("DirectoryPath")
                )
                cmd_s = str(cmd_val) if cmd_val is not None else json.dumps(targs)
                tpath_raw = targs.get("Path") or targs.get("AbsolutePath") or targs.get("TargetFile")
                tpath = str(tpath_raw).strip('"') if tpath_raw else None
                pending_agy.append((tname, cmd_s, tpath))
            continue
        if obj.get("type") == "GENERIC" and "content" in obj:
            if not pending_agy:
                continue
            tname, cmd_s, tpath = pending_agy.pop(0)
            out = str(obj.get("content") or "")
            ec = obj.get("exit_code")
            is_err = (ec not in (0, None)) or (str(obj.get("status") or "").upper() == "ERROR")
            head, tail = _clip(out)
            is_shell = tname in ("run_command", "bash", "shell", "shell_command")
            is_fread = ("read" in tname.lower()) or (tname.lower() == "view_file")
            read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(tpath).name} if tpath and is_fread else set())
            exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
            events.append(
                {
                    "tool_kind": "shell" if is_shell else ("file_read" if is_fread else "tool"),
                    "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else tname,
                    "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{tname}({cmd_s[:120]})",
                    "in_bytes": len(cmd_s),
                    "out_bytes": len(out),
                    "exit_code": ec if ec is not None else (1 if is_err else 0),
                    "is_error": is_err,
                    "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (is_fread or "search" in tname.lower() or "list" in tname.lower() or "find" in tname.lower()),
                    "read_paths": read_paths,
                    "exec_scripts": exec_scripts,
                    "out_head": head,
                    "out_tail": tail,
                }
            )
            continue

        # 2b. command-code -p --output-format json NDJSON stream
        if obj.get("type") == "event" and isinstance(obj.get("event"), dict):
            ev = obj["event"]
            et = ev.get("type")
            if et == "message_end":
                for blk in ev.get("content") or []:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        tid = str(blk.get("id") or "")
                        name = str(blk.get("name") or "tool")
                        inp = blk.get("input") if isinstance(blk.get("input"), dict) else {"raw": blk.get("input")}
                        cmd_s = str(inp.get("command") or inp.get("file_path") or inp.get("path") or json.dumps(inp))
                        pending_cc[tid] = (name, cmd_s, inp)
            elif et in ("tool_completed", "tool_failed", "tool_error"):
                saw_cc_stream_results = True
                tid = str(ev.get("toolCallId") or "")
                name, cmd_s, inp = pending_cc.pop(tid, (str(ev.get("toolName") or "tool"), "", {}))
                res = ev.get("result") if ev.get("result") is not None else ev.get("error")
                if isinstance(res, list):
                    out_s = "\n".join(str(b.get("text") or "") for b in res if isinstance(b, dict))
                elif isinstance(res, str):
                    out_s = res
                else:
                    out_s = json.dumps(res or "")
                m_ec = cc_exit_re.search(out_s)
                is_err = et != "tool_completed" or bool(ev.get("isError") or ev.get("is_error") or ev.get("error") or m_ec)
                ec = int(m_ec.group(1)) if m_ec else (1 if is_err else 0)
                is_shell = name.lower() in ("bash", "shell", "exec", "run_command", "shell_command")
                fpath = inp.get("file_path") or inp.get("path")
                read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and name.lower() in ("read", "read_file", "view_file") else set())
                exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
                head, tail = _clip(out_s)
                events.append(
                    {
                        "tool_kind": "shell" if is_shell else ("file_read" if name.lower() in ("read", "read_file", "view_file") else "tool"),
                        "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else name,
                        "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{name}({cmd_s[:120]})",
                        "in_bytes": len(cmd_s),
                        "out_bytes": len(out_s),
                        "exit_code": ec,
                        "is_error": is_err,
                        "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (name.lower() in ("read", "read_file", "grep", "glob", "search", "ls")),
                        "read_paths": read_paths,
                        "exec_scripts": exec_scripts,
                        "out_head": head,
                        "out_tail": tail,
                    }
                )
            elif et == "run_end":
                res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
                ns = res.get("nextState") if isinstance(res.get("nextState"), dict) else {}
                if isinstance(ns.get("messages"), list):
                    fallback_cc_messages = ns["messages"]
            continue

        # 3. claude / omp tool_use + tool_result / toolCall + toolResult blocks
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        if isinstance(msg, dict) and msg.get("role") == "toolResult":
            tid = str(msg.get("toolCallId") or msg.get("tool_use_id") or "")
            name, cmd_s, inp = pending_claude.pop(tid, (str(msg.get("toolName") or "tool"), "", {}))
            rc = msg.get("content")
            out_s = "\n".join(str(b.get("text") or "") for b in rc if isinstance(b, dict)) if isinstance(rc, list) else (rc if isinstance(rc, str) else json.dumps(rc or ""))
            is_err = bool(msg.get("isError") or msg.get("is_error"))
            is_shell = name.lower() in ("bash", "shell", "exec", "run_command", "shell_command")
            fpath = inp.get("file_path") or inp.get("path")
            is_fread = name.lower() in ("read", "read_file", "view_file")
            head, tail = _clip(out_s)
            events.append(
                {
                    "tool_kind": "shell" if is_shell else ("file_read" if is_fread else "tool"),
                    "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else name,
                    "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{name}({cmd_s[:120]})",
                    "in_bytes": len(cmd_s),
                    "out_bytes": len(out_s),
                    "exit_code": 1 if is_err else 0,
                    "is_error": is_err,
                    "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (name.lower() in ("read", "read_file", "view_file", "grep", "glob", "search", "ls")),
                    "read_paths": _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and is_fread else set()),
                    "exec_scripts": _extract_exec_scripts(cmd_s) if is_shell else set(),
                    "out_head": head,
                    "out_tail": tail,
                }
            )
            continue
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype in ("tool_use", "toolCall"):
                    tid = str(blk.get("id") or "")
                    name = str(blk.get("name") or "tool")
                    raw_inp = blk.get("input") if btype == "tool_use" else blk.get("arguments")
                    inp = raw_inp if isinstance(raw_inp, dict) else {"raw": raw_inp}
                    cmd_s = str(inp.get("command") or inp.get("file_path") or inp.get("path") or json.dumps(inp))
                    pending_claude[tid] = (name, cmd_s, inp)
                elif btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    name, cmd_s, inp = pending_claude.pop(tid, ("tool", "", {}))
                    rc = blk.get("content")
                    out_s = rc if isinstance(rc, str) else json.dumps(rc or "")
                    is_err = bool(blk.get("is_error"))
                    is_shell = name.lower() in ("bash", "shell", "exec", "run_command", "shell_command")
                    fpath = inp.get("file_path") or inp.get("path")
                    read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and name.lower() in ("read", "read_file", "view_file") else set())
                    exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
                    head, tail = _clip(out_s)
                    events.append(
                        {
                            "tool_kind": "shell" if is_shell else ("file_read" if name.lower() in ("read", "read_file", "view_file") else "tool"),
                            "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else name,
                            "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{name}({cmd_s[:120]})",
                            "in_bytes": len(cmd_s),
                            "out_bytes": len(out_s),
                            "exit_code": 1 if is_err else 0,
                            "is_error": is_err,
                            "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (name.lower() in ("read", "read_file", "grep", "glob", "search", "ls")),
                            "read_paths": read_paths,
                            "exec_scripts": exec_scripts,
                            "out_head": head,
                            "out_tail": tail,
                        }
                    )
    if not saw_cc_stream_results and fallback_cc_messages:
        fb_pending: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for m in fallback_cc_messages:
            if not isinstance(m, dict):
                continue
            for blk in m.get("content") or []:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "tool_use":
                    tid = str(blk.get("id") or "")
                    name = str(blk.get("name") or "tool")
                    inp = blk.get("input") if isinstance(blk.get("input"), dict) else {"raw": blk.get("input")}
                    cmd_s = str(inp.get("command") or inp.get("file_path") or inp.get("path") or json.dumps(inp))
                    fb_pending[tid] = (name, cmd_s, inp)
                elif bt == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    name, cmd_s, inp = fb_pending.pop(tid, ("tool", "", {}))
                    rc = blk.get("content")
                    out_s = "\n".join(str(b.get("text") or "") for b in rc if isinstance(b, dict)) if isinstance(rc, list) else (rc if isinstance(rc, str) else json.dumps(rc or ""))
                    m_ec = cc_exit_re.search(out_s)
                    is_err = bool(blk.get("is_error") or blk.get("isError") or m_ec)
                    ec = int(m_ec.group(1)) if m_ec else (1 if is_err else 0)
                    is_shell = name.lower() in ("bash", "shell", "exec", "run_command", "shell_command")
                    fpath = inp.get("file_path") or inp.get("path")
                    read_paths = _extract_read_paths(cmd_s) if is_shell else ({Path(str(fpath)).name} if fpath and name.lower() in ("read", "read_file", "view_file") else set())
                    exec_scripts = _extract_exec_scripts(cmd_s) if is_shell else set()
                    head, tail = _clip(out_s)
                    events.append(
                        {
                            "tool_kind": "shell" if is_shell else ("file_read" if name.lower() in ("read", "read_file", "view_file") else "tool"),
                            "tool_name": _infer_shell_tool_name(cmd_s) if is_shell else name,
                            "cmd": _strip_shell_wrapper(cmd_s) if is_shell else f"{name}({cmd_s[:120]})",
                            "in_bytes": len(cmd_s),
                            "out_bytes": len(out_s),
                            "exit_code": ec,
                            "is_error": is_err,
                            "is_read_only": _is_read_only_shell(cmd_s) if is_shell else (name.lower() in ("read", "read_file", "grep", "glob", "search", "ls")),
                            "read_paths": read_paths,
                            "exec_scripts": exec_scripts,
                            "out_head": head,
                            "out_tail": tail,
                        }
                    )
    return events


def audit_session(
    trace_path: Path | None,
    *,
    usage: Mapping[str, Any] | None = None,
    label: str = "session",
) -> dict[str, Any]:
    """Run domain-agnostic single-session token-spend & tool-friction analysis."""
    events = _extract_events(trace_path)
    n_steps = len(events)
    u = dict(usage or {})
    in_tok = u.get("input_tokens")
    unc_tok = u.get("uncached_input_tokens")
    cac_tok = u.get("cached_input_tokens")
    out_tok = u.get("output_tokens")
    cost_usd = u.get("cost_usd")
    pricing = u.get("pricing") if isinstance(u.get("pricing"), Mapping) else {}
    if pricing.get("cached_input_per_mtok") is not None:
        cached_rate_per_tok = float(pricing["cached_input_per_mtok"]) / 1e6
    elif isinstance(cost_usd, (int, float)) and isinstance(in_tok, (int, float)) and in_tok > 0:
        cached_rate_per_tok = float(cost_usd) / float(in_tok)
    else:
        cached_rate_per_tok = 0.25 / 1e6

    in_per_cmd = round(float(in_tok) / n_steps, 1) if (isinstance(in_tok, (int, float)) and n_steps > 0) else None
    cached_pct = (
        round(100.0 * float(cac_tok) / float(in_tok), 1)
        if (isinstance(cac_tok, (int, float)) and isinstance(in_tok, (int, float)) and in_tok > 0)
        else None
    )

    by_tool: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "usage_errors": 0, "help_calls": 0, "out_bytes": 0, "est_reread_tokens": 0.0}
    )
    hotspots: list[dict[str, Any]] = []
    raw_out_bytes = 0
    first_5_out_bytes = 0
    errors = 0

    # Structural cross-step trackers (zero domain hardcoding)
    read_history: dict[str, list[dict[str, Any]]] = defaultdict(list)  # filename -> prior read steps
    source_read_before_use: dict[str, list[dict[str, Any]]] = defaultdict(list)
    usage_confusion_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reparsed_outputs: list[dict[str, Any]] = []
    verbose_calls: list[dict[str, Any]] = []
    seen_ok_cmds: dict[str, list[int]] = defaultdict(list)
    read_streaks: list[tuple[int, int]] = []
    error_streaks: list[tuple[int, int]] = []

    cur_read_start: int | None = None
    cur_err_start: int | None = None

    for idx, ev in enumerate(events):
        step = idx + 1
        rem = max(1, n_steps - idx)
        tname = ev["tool_name"]
        cmd = ev["cmd"]
        ob = int(ev["out_bytes"])
        ib = int(ev["in_bytes"])
        is_err = bool(ev["is_error"])
        reread_tok = ((ib + ob) / 4.0) * rem

        raw_out_bytes += ob
        if idx < 5:
            first_5_out_bytes += ob
        if is_err:
            errors += 1

        # Track read-only streaks & error streaks
        if ev["is_read_only"] and ob < 3000:
            if cur_read_start is None:
                cur_read_start = step
        else:
            if cur_read_start is not None and (step - cur_read_start) >= 4:
                read_streaks.append((cur_read_start, step - 1))
            cur_read_start = None

        if is_err:
            if cur_err_start is None:
                cur_err_start = step
        else:
            if cur_err_start is not None and (step - cur_err_start) >= 2:
                error_streaks.append((cur_err_start, step - 1))
            cur_err_start = None

        # Track identical successful read-only commands
        norm_cmd = " ".join(cmd.split())
        if not is_err and ev["is_read_only"] and len(norm_cmd) >= 8:
            seen_ok_cmds[norm_cmd].append(step)

        # Record reads of files/scripts
        for rp in ev["read_paths"]:
            read_history[rp].append({"step": step, "out_bytes": ob, "reread_tok": round(reread_tok), "cmd": cmd.replace("\n", " ")[:120]})

        # Structural detector 1: executed script whose source was read earlier in the same session!
        for es in ev["exec_scripts"]:
            if es in read_history:
                for prev in read_history[es]:
                    if prev["step"] < step:
                        source_read_before_use[es].append(
                            {"read_step": prev["step"], "exec_step": step, "read_bytes": prev["out_bytes"], "est_reread_tokens": prev["reread_tok"], "cmd": prev["cmd"]}
                        )

        # Structural detector 2: usage confusion (--help lookup OR usage/arg/schema error)
        is_help = bool(_HELP_FLAG_RE.search(cmd))
        err_text = f"{ev['out_head']} {ev['out_tail']}"
        is_missing_file_err = bool(_NOT_FOUND_ERR_RE.search(err_text)) and not bool(_USAGE_ERR_RE.search(err_text))
        is_usage_err = (
            is_err
            and tname not in _READ_BINS
            and tname != "shell:read_batch"
            and not is_missing_file_err
            and (ev["exit_code"] == 2 or bool(_USAGE_ERR_RE.search(err_text)))
        )
        if (is_help and tname not in _READ_BINS and tname != "shell:read_batch") or is_usage_err:
            usage_confusion_by_tool[tname].append(
                {
                    "step": step,
                    "kind": "help_lookup" if is_help else "usage_error",
                    "exit_code": ev["exit_code"],
                    "est_reread_tokens": round(reread_tok),
                    "cmd": cmd.replace("\n", " ")[:120],
                    "snippet": (ev["out_tail"] or ev["out_head"])[:140],
                }
            )

        # Structural detector 3: verbose tool output early in the session
        if ob >= 8_000 and rem >= 3:
            verbose_calls.append(
                {
                    "step": step,
                    "tool": tname,
                    "out_bytes": ob,
                    "remaining_turns": rem,
                    "est_reread_tokens": round(reread_tok),
                    "cmd": cmd.replace("\n", " ")[:120],
                    "out_head": ev["out_head"][:140],
                }
            )

        # Structural detector 4: ad-hoc reparsing right after a NON-read-only tool execution
        if idx > 0 and _POST_PARSE_RE.search(cmd) and not ev["exec_scripts"] and not ev["read_paths"] - {Path(p).name for p in _TMP_FILE_RE.findall(cmd)}:
            prev = events[idx - 1]
            prev_is_exec = (not prev["is_read_only"]) and prev["tool_name"] not in _READ_BINS and prev["tool_name"] != "shell:read_batch"
            shared_tmp = bool(set(_TMP_FILE_RE.findall(prev["cmd"])) & set(_TMP_FILE_RE.findall(cmd)))
            if prev_is_exec and (prev["out_bytes"] >= 4_000 or shared_tmp or "--out" in prev["cmd"]):
                reparsed_outputs.append(
                    {
                        "source_step": step - 1,
                        "source_tool": prev["tool_name"],
                        "reparse_step": step,
                        "est_reread_tokens": round(reread_tok),
                        "cmd": cmd.replace("\n", " ")[:120],
                    }
                )

        bt = by_tool[tname]
        bt["calls"] += 1
        bt["errors"] += int(is_err)
        bt["usage_errors"] += int(is_usage_err)
        bt["help_calls"] += int(is_help)
        bt["out_bytes"] += ob
        bt["est_reread_tokens"] += reread_tok

        hotspots.append(
            {
                "step": step,
                "remaining_turns": rem,
                "tool": tname,
                "tool_kind": ev["tool_kind"],
                "out_bytes": ob,
                "exit_code": ev["exit_code"],
                "est_reread_tokens": round(reread_tok),
                "cmd": cmd.replace("\n", " ")[:140],
                "out_head": ev["out_head"][:120],
            }
        )

    if cur_read_start is not None and (n_steps - cur_read_start + 1) >= 4:
        read_streaks.append((cur_read_start, n_steps))
    if cur_err_start is not None and (n_steps - cur_err_start + 1) >= 2:
        error_streaks.append((cur_err_start, n_steps))

    tot_reread = sum(v["est_reread_tokens"] for v in by_tool.values()) or 0.0
    tools_out: dict[str, dict[str, Any]] = {}
    for k, v in sorted(by_tool.items(), key=lambda kv: kv[1]["est_reread_tokens"], reverse=True):
        tools_out[k] = {
            "calls": v["calls"],
            "errors": v["errors"],
            "usage_errors": v["usage_errors"],
            "help_calls": v["help_calls"],
            "out_bytes": v["out_bytes"],
            "est_reread_tokens": round(v["est_reread_tokens"]),
            "share_pct": round(100.0 * v["est_reread_tokens"] / tot_reread, 1) if tot_reread > 0 else 0.0,
        }

    first_5_pct = round(100.0 * first_5_out_bytes / raw_out_bytes, 1) if raw_out_bytes > 0 else None
    err_rate_pct = round(100.0 * errors / n_steps, 1) if n_steps > 0 else None

    # Build prioritized, agent-ready findings with fix routing (`script_cli` | `skill_doc` | `harness_env`)
    findings: list[dict[str, Any]] = []

    def _add_finding(code: str, tool: str, wasted_tok: float, route: str, metric: str, fix: str, evidence: list[Any]) -> None:
        raw_usd = wasted_tok * cached_rate_per_tok
        if isinstance(cost_usd, (int, float)) and cost_usd >= 0:
            raw_usd = min(raw_usd, float(cost_usd))
        findings.append(
            {
                "code": code,
                "tool": tool,
                "route": route,
                "est_wasted_tokens": round(wasted_tok),
                "est_wasted_usd": round(raw_usd, 4),
                "metric": metric,
                "fix": fix,
                "evidence": evidence[:3],
            }
        )

    for script_name, items in sorted(source_read_before_use.items(), key=lambda kv: sum(x["est_reread_tokens"] for x in kv[1]), reverse=True):
        w = sum(x["est_reread_tokens"] for x in items)
        _add_finding(
            "TOOL_SOURCE_READ_BEFORE_USE",
            script_name,
            w,
            "skill_doc+script_cli",
            f"read {script_name} source ({items[0]['read_bytes']/1024:.1f} KB) at step {items[0]['read_step']} before executing at step {items[0]['exec_step']}",
            f"Document exact CLI flags, input schema, and output fields of `{script_name}` in SKILL.md (or add `--print-schema` / compact summary flag) so the agent never reads its source.",
            items,
        )

    for tname, items in sorted(usage_confusion_by_tool.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(items) >= 2 or any(i["kind"] == "usage_error" for i in items):
            w = sum(i["est_reread_tokens"] for i in items) + (in_per_cmd or 20_000) * len(items)
            is_builtin = tname in _BUILTIN_TOOLS
            route = "skill_doc" if is_builtin else "skill_doc+script_cli"
            fix_msg = (
                f"Document the exact command/argument syntax in SKILL.md so the agent does not misuse `{tname}`."
                if is_builtin
                else f"Add a copy-pasteable canonical invocation + minimal schema example for `{tname}` in SKILL.md and improve `{tname}` error messages."
            )
            _add_finding(
                "TOOL_USAGE_UNCLEAR",
                tname,
                w,
                route,
                f"{len(items)} help/usage-error step(s) on `{tname}`",
                fix_msg,
                items,
            )

    if verbose_calls:
        verbose_calls.sort(key=lambda x: x["est_reread_tokens"], reverse=True)
        top_v = verbose_calls[0]
        total_v_tok = sum(x["est_reread_tokens"] for x in verbose_calls)
        is_builtin_v = top_v["tool"] in _BUILTIN_TOOLS
        v_route = "skill_doc" if is_builtin_v else "script_cli"
        v_fix = (
            f"Use targeted offset/limit reads, compact `sed -n` slices, or a dedicated summary CLI instead of dumping large outputs with `{top_v['tool']}`."
            if is_builtin_v
            else f"Add `--out <file>` (writing full payload to /tmp) and print only a compact <=30-line summary table from `{top_v['tool']}`, or add a compact auditor CLI for raw data files."
        )
        _add_finding(
            "TOOL_OUTPUT_TOO_VERBOSE",
            top_v["tool"],
            total_v_tok,
            v_route,
            f"{len(verbose_calls)} early call(s) >= 8 KB (worst: `{top_v['tool']}` step {top_v['step']} = {top_v['out_bytes']/1024:.1f} KB x {top_v['remaining_turns']} rem turns)",
            v_fix,
            verbose_calls,
        )

    if first_5_pct is not None and first_5_pct >= 45.0 and raw_out_bytes >= 30_000:
        _add_finding(
            "EARLY_CONTEXT_BLOAT",
            "startup",
            (first_5_out_bytes / 4.0) * max(1, n_steps - 3),
            "skill_doc+script_cli",
            f"{first_5_pct:.1f}% of {raw_out_bytes/1024:.1f} KB total stdout entered in first 5 steps",
            "Replace multi-file startup dumps with one compact status/audit command in Step 1 of SKILL.md.",
            hotspots[:3],
        )

    if len(reparsed_outputs) >= 2:
        w = sum(x["est_reread_tokens"] for x in reparsed_outputs) + (in_per_cmd or 20_000) * len(reparsed_outputs)
        _add_finding(
            "OUTPUT_REPARSED_BY_AGENT",
            reparsed_outputs[0]["source_tool"],
            w,
            "script_cli",
            f"{len(reparsed_outputs)} ad-hoc post-processing step(s) (python/jq/awk/sed) immediately after tool output",
            "Emit the fields the agent keeps extracting directly in the tool's default compact summary (or add a `--summary` / `--fields` flag).",
            reparsed_outputs,
        )

    dup_cmds = [(c, steps) for c, steps in seen_ok_cmds.items() if len(steps) >= 2]
    if dup_cmds:
        w = (in_per_cmd or 20_000) * sum(len(s) - 1 for _, s in dup_cmds)
        _add_finding(
            "REDUNDANT_CALL",
            "workflow",
            w,
            "skill_doc",
            f"{len(dup_cmds)} identical read-only command(s) repeated across steps",
            "Instruct the agent to save key tool outputs to /tmp once or batch checks so it never re-runs identical reads.",
            [{"cmd": c[:120], "steps": s} for c, s in dup_cmds[:3]],
        )

    if read_streaks:
        extra_turns = sum((b - a) for a, b in read_streaks)
        _add_finding(
            "UNBATCHED_READ_STREAK",
            "workflow",
            (in_per_cmd or 20_000) * extra_turns,
            "skill_doc",
            f"{len(read_streaks)} streak(s) of >=4 tiny sequential read-only turns ({read_streaks})",
            "Provide a single startup audit command or instruct batching independent read checks into one turn.",
            [{"start_step": a, "end_step": b} for a, b in read_streaks],
        )

    if error_streaks or (errors >= 3) or (err_rate_pct is not None and err_rate_pct >= 15.0 and errors >= 2):
        _add_finding(
            "HIGH_ERROR_RATE",
            "workflow",
            (in_per_cmd or 20_000) * errors,
            "script_cli+harness_env",
            f"{errors}/{n_steps} failed steps ({err_rate_pct}%), consecutive streaks={error_streaks}",
            "Fix the failing CLI flags, schema docs, or workspace setup before scaling from -k 1 to -k 3.",
            [{"step": i + 1, "tool": e["tool_name"], "ec": e["exit_code"], "tail": e["out_tail"] or e["out_head"]} for i, e in enumerate(events) if e["is_error"]][:3],
        )

    if in_per_cmd is not None and in_per_cmd >= 35_000:
        _add_finding(
            "HIGH_CONTEXT_PER_CMD",
            "context",
            max(0.0, (in_per_cmd - 20_000) * n_steps),
            "script_cli+skill_doc",
            f"{in_per_cmd:,.0f} avg input tokens/step (cached={cached_pct}%)",
            "Eliminate the top verbose/early tool outputs above to drop context size below ~20k tokens/step.",
            [],
        )

    findings.sort(key=lambda f: f["est_wasted_tokens"], reverse=True)
    hotspots.sort(key=lambda h: h["est_reread_tokens"], reverse=True)

    return {
        "schema": "token_audit_v2",
        "label": label,
        "commands": n_steps,
        "errors": errors,
        "error_rate_pct": err_rate_pct,
        "raw_output_bytes": raw_out_bytes,
        "first_5_output_pct": first_5_pct,
        "input_tokens": in_tok,
        "uncached_input_tokens": unc_tok,
        "cached_input_tokens": cac_tok,
        "output_tokens": out_tok,
        "cost_usd": cost_usd,
        "input_tokens_per_cmd": in_per_cmd,
        "cached_share_pct": cached_pct,
        "by_tool": tools_out,
        "top_hotspots": hotspots[:6],
        "findings": findings,
        # Backward-compatible alias for code reading `flags`
        "flags": [{"flag": f["code"], "metric": f["metric"], "fix": f["fix"]} for f in findings],
    }


def format_audit_one_liner(audit: Mapping[str, Any]) -> str:
    ipc = audit.get("input_tokens_per_cmd")
    ipc_s = f"{ipc:,.0f}" if isinstance(ipc, (int, float)) else "n/a"
    f5 = audit.get("first_5_output_pct")
    f5_s = f"{f5:.0f}%" if isinstance(f5, (int, float)) else "n/a"
    fl = ",".join(f["code"] for f in (audit.get("findings") or [])[:4]) or "CLEAN"
    return f"in/cmd={ipc_s} first5={f5_s} findings=[{fl}]"


def render_audit_markdown(audit: Mapping[str, Any], *, for_agent: bool = False) -> str:
    lines = [
        f"## Token & Tool-Friction Audit: `{audit.get('label')}`",
        f"- **Steps:** `{audit.get('commands')}` (`errors={audit.get('errors')}`, `err_rate={audit.get('error_rate_pct')}%`) | "
        f"**Raw stdout:** `{(audit.get('raw_output_bytes') or 0)/1024:.1f} KB` (`first 5 steps={audit.get('first_5_output_pct')}%`)",
        f"- **Spend:** `in={audit.get('input_tokens')}` (`cached={audit.get('cached_share_pct')}%`), "
        f"`in/step={audit.get('input_tokens_per_cmd')}`, `out={audit.get('output_tokens')}`, `cost=${audit.get('cost_usd')}`",
    ]
    findings = audit.get("findings") or []
    if findings:
        lines.append("")
        lines.append("### Prioritized Findings (Ranked by Est. Wasted Tokens)")
        for idx, f in enumerate(findings, 1):
            lines.append(
                f"{idx}. **`{f['code']}`** on `{f['tool']}` [route: `{f['route']}`, est. waste: **~{f['est_wasted_tokens']:,} tok / ~${f['est_wasted_usd']:.4f}**] — {f['metric']}"
            )
            lines.append(f"   - **Fix:** {f['fix']}")
            if for_agent and f.get("evidence"):
                ev0 = f["evidence"][0]
                lines.append(f"   - **Evidence:** `{json.dumps(ev0)[:220]}`")
    else:
        lines.append("- **Findings:** `CLEAN` (no tool-usage confusion, verbose dumps, or bloat detected)")

    by_tool = audit.get("by_tool") or {}
    if by_tool:
        lines.append("")
        lines.append("### Per-Tool Token & Friction Rollup (Top 8)")
        lines.append("| Tool | Calls | Errs | Usage/Help | Raw Out (KB) | Est. Re-Read Tok | Share |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, v in list(by_tool.items())[:8]:
            uh = (v.get("usage_errors") or 0) + (v.get("help_calls") or 0)
            lines.append(
                f"| `{k}` | {v['calls']} | {v['errors']} | {uh} | {v['out_bytes']/1024:.1f} | {v['est_reread_tokens']:,} | {v['share_pct']:.1f}% |"
            )

    hotspots = audit.get("top_hotspots") or []
    if hotspots:
        lines.append("")
        lines.append("### Top 5 Most Expensive Single Tool Calls")
        for h in hotspots[:5]:
            lines.append(
                f"- step {h['step']} (`{h['tool']}`, `{h['out_bytes']:,} B × {h['remaining_turns']} rem turns ≈ "
                f"**{h['est_reread_tokens']:,} tok**`, ec=`{h['exit_code']}`): `{h['cmd']}`"
            )
    if for_agent:
        lines.append("")
        lines.append("### Teacher Agent Next Action")
        lines.append(
            "For pilot token-waste triage, fix the top 1-2 findings above in priority order "
            "(`script_cli` before `skill_doc` before prose) and re-run `-k 1` before `-k 3`. "
            "When distilling a reference session into a skill, ALWAYS also read the reference "
            "transcript (chunked via subagents if large) and scratch script contents so the full "
            "high-level workflow and domain reasoning are captured alongside these audit metrics."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path, help="Path to session.jsonl / transcript.jsonl")
    ap.add_argument("usage", nargs="?", type=Path, default=None, help="Optional usage.json")
    ap.add_argument("--for-agent", action="store_true", help="Include clipped evidence JSON and teacher-agent routing directive.")
    ap.add_argument("--json", action="store_true", help="Emit structured token_audit_v2 JSON.")
    args = ap.parse_args(argv)
    usage = json.loads(args.usage.read_text(encoding="utf-8")) if (args.usage and args.usage.is_file()) else {}
    rep = audit_session(args.trace, usage=usage, label=args.trace.parent.parent.name)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_audit_markdown(rep, for_agent=bool(args.for_agent)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
