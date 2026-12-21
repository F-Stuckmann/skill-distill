#!/usr/bin/env python3
"""Deterministic, multi-harness session-log auditor for skill & script improvement.

Parses JSONL coding-agent transcripts (Antigravity, Claude Code, Codex rollout,
Codex exec JSON, and omp/command-code), evaluates coverage of a target skill's
documented scripts, detects repeated ad-hoc/bypass work (inline `python -c`,
throwaway harnesses, high-churn files), clusters tool errors & retry streaks,
and reports honest token/cost accounting.

Honest telemetry invariant:
  - Missing or unmeasured metrics (e.g., tokens absent from log, error rate when
    tool_calls == 0, unpriced models) are emitted as `None` / `n/a`, never 0.
  - Malformed JSONL lines are counted and surfaced explicitly, never silently dropped.
  - Unknown formats or unreadable files fail clearly with non-zero exit status.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Transparent default API pricing ($ per 1M tokens).
# Override or extend via `--pricing <file.json>`.
DEFAULT_RATES_PER_M: dict[str, dict[str, float]] = {
    "claude-opus-4": {"input": 15.0, "cached": 1.50, "cache_write": 18.75, "output": 75.0},
    "claude-sonnet-4": {"input": 3.00, "cached": 0.30, "cache_write": 3.75, "output": 15.0},
    "claude-haiku-3.5": {"input": 0.80, "cached": 0.08, "cache_write": 1.00, "output": 4.0},
    "gpt-6": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "gpt-5": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "gemini-4": {"input": 2.50, "cached": 0.25, "cache_write": 2.50, "output": 10.00},
    "gemini-helium": {"input": 2.50, "cached": 0.25, "cache_write": 2.50, "output": 10.00},
    "gemini-2.5": {"input": 1.25, "cached": 0.31, "cache_write": 1.25, "output": 10.00},
    "codex": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "codex-exec": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "claude": {"input": 3.00, "cached": 0.30, "cache_write": 3.75, "output": 15.0},
    "antigravity": {"input": 2.50, "cached": 0.25, "cache_write": 2.50, "output": 10.00},
    "command-code": {"input": 2.00, "cached": 0.20, "cache_write": 2.00, "output": 8.00},
    "omp": {"input": 2.00, "cached": 0.20, "cache_write": 2.00, "output": 8.00},
}

INJECTED_RE = re.compile(
    r"<(system-reminder|environment_context|user_instructions|permissions instructions|"
    r"collaboration_mode|skill|turn_aborted)[^>]*>.*?</\1>",
    re.DOTALL,
)
INJECTED_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<user_instructions>",
    "<INSTRUCTIONS>",
    "Caveat: The messages below",
    "<command-name>",
    "<local-command-stdout>",
)
PATH_KEYS = ("file_path", "path", "filePath", "notebook_path", "Path")
SUPPORTED_FORMATS = ("antigravity", "claude", "codex", "codex-exec", "command-code", "omp", "opencode", "atif")
_CC_EVENT_TYPES = {
    "run_start", "turn_start", "message_start", "model_request_start",
    "model_request_end", "message_end", "tool_queued", "tool_running",
    "tool_completed", "tool_failed", "tool_error", "turn_end", "run_end",
}
_EXIT_CODE_ERR_RE = re.compile(r"^Exit code:\s*([1-9]\d*)\s*$", re.MULTILINE)

_INLINE_PY_RE = re.compile(
    r"(?:^|[;&|(\s])(?:[^\s;|&]*python(?:3(?:\.\d+)?)?)\s+(?:-[A-Za-z]+\s+)*-c\s+",
    re.IGNORECASE,
)
_BRAIN_ID_RE = re.compile(r"/brain/([0-9a-fA-F-]{8,64})/")


def default_checkpoint_path(start: Path | None = None) -> Path:
    """Return `<repo_root>/memory/session_eval_checkpoints.json` (gitignored local state)."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand / "memory" / "session_eval_checkpoints.json"
    return Path.cwd() / "memory" / "session_eval_checkpoints.json"


def session_key_for_log(log_path: Path) -> str:
    """Derive a portable session identifier (conversation UUID for brain logs, else repo-relative/basename)."""
    norm = str(log_path.resolve()).replace("\\", "/")
    m = _BRAIN_ID_RE.search(norm)
    if m:
        return m.group(1)
    cwd_norm = str(Path.cwd().resolve()).replace("\\", "/")
    if norm.startswith(cwd_norm + "/"):
        return norm[len(cwd_norm) + 1 :]
    return log_path.name


def load_checkpoints(path: Path) -> dict[str, Any]:
    """Load persisted audit checkpoints JSON (fails clear on corrupt JSON)."""
    if not path.is_file():
        return {"schema": "session_eval_checkpoints_v1", "sessions": {}}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), dict):
        raise ValueError(f"Invalid checkpoint file schema in {path}")
    return raw


def save_checkpoints(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def record_checkpoint(
    checkpoint_path: Path,
    *,
    session_id: str,
    log_name: str,
    fmt: str,
    start_line: int,
    end_line: int,
    last_step_index: int | None = None,
    last_timestamp: str | None = None,
    skill: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Persist/advance the analyzed line watermark and interval history for `session_id`."""
    data = load_checkpoints(checkpoint_path)
    sessions = data["sessions"]
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    prev = sessions.get(session_id) or {}
    history = list(prev.get("history") or [])
    entry = {
        "start_line": int(start_line),
        "end_line": int(end_line),
        "skill": skill,
        "audited_at": now_iso,
        "note": note,
    }
    history.append(entry)
    prev_last = prev.get("last_audited_line")
    new_last = max(int(prev_last), int(end_line)) if prev_last is not None else int(end_line)
    rec = {
        "session_id": session_id,
        "log_name": log_name,
        "format": fmt,
        "last_audited_line": new_last,
        "last_step_index": last_step_index if int(end_line) >= new_last else prev.get("last_step_index"),
        "last_timestamp": last_timestamp if int(end_line) >= new_last else prev.get("last_timestamp"),
        "skill": skill or prev.get("skill"),
        "updated_at": now_iso,
        "history": history,
    }
    sessions[session_id] = rec
    save_checkpoints(checkpoint_path, data)
    return rec


def render_checkpoints_markdown(data: dict[str, Any], path: Path) -> str:
    sessions = data.get("sessions") or {}
    lines = [f"# Session Audit Checkpoints (`{path}`)", ""]
    if not sessions:
        lines.append("- No transcripts recorded yet.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "| Session ID | Format | Analyzed Through Line | Last Step | Last Event Timestamp | Skill | Ranges Audited |",
            "| :--- | :---: | ---: | ---: | :--- | :--- | :--- |",
        ]
    )
    for sid, rec in sorted(sessions.items(), key=lambda kv: str(kv[1].get("updated_at") or ""), reverse=True):
        hist = rec.get("history") or []
        ranges_s = ", ".join(f"L{h['start_line']}..{h['end_line']}" for h in hist[-4:]) or "n/a"
        step_s = str(rec["last_step_index"]) if rec.get("last_step_index") is not None else "n/a"
        lines.append(
            f"| `{sid}` | `{rec.get('format') or 'n/a'}` | **{rec.get('last_audited_line')}** | "
            f"{step_s} | {rec.get('last_timestamp') or 'n/a'} | `{rec.get('skill') or 'n/a'}` | {ranges_s} |"
        )
    return "\n".join(lines) + "\n"
_PIPE_PY_RE = re.compile(r"\|\s*(?:[^\s;|&]*python(?:3(?:\.\d+)?)?)\b", re.IGNORECASE)
_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?")
_SCRIPT_PATH_RE = re.compile(r"(?:^|[\s'\"(=])((?:\./|\.\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|sh))\b")
_PY_MOD_RE = re.compile(r"\bpython(?:3(?:\.\d+)?)?\b[^\n;|&]*?\s-m\s+([A-Za-z_][A-Za-z0-9_.]*)")


def _clip(text: Any, limit: int = 240) -> str:
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= limit else s[:limit] + f" ...[+{len(s) - limit} chars]"


def _clean_user_text(text: str) -> str:
    cleaned = INJECTED_RE.sub("", text or "").strip()
    return "" if cleaned.startswith(INJECTED_PREFIXES) else cleaned


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, dict):
            if block.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(block.get("text") or ""))
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(parts)


def read_jsonl_slice(
    path: Path,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
) -> tuple[list[tuple[int, dict[str, Any]]], int, int]:
    """Read JSONL lines with 1-indexed line numbers, returning `(rows, total_lines, malformed_lines)`."""
    if not path.is_file():
        raise FileNotFoundError(f"Session log not found: {path}")
    if start_line is not None and start_line < 1:
        raise ValueError(f"--start-line must be >= 1, got {start_line}")
    if end_line is not None and start_line is not None and end_line < start_line:
        raise ValueError(f"--end-line ({end_line}) must be >= --start-line ({start_line})")

    rows: list[tuple[int, dict[str, Any]]] = []
    total_lines = 0
    malformed = 0
    raw_full = path.read_text(encoding="utf-8", errors="replace")
    stripped_full = raw_full.strip()
    if stripped_full.startswith("{") and start_line is None and end_line is None:
        try:
            doc = json.loads(stripped_full)
            if isinstance(doc, dict) and str(doc.get("schema_version") or "").startswith("ATIF") and isinstance(doc.get("steps"), list):
                return [(1, doc)], max(1, len(raw_full.splitlines())), 0
        except json.JSONDecodeError:
            pass
    for idx, raw in enumerate(raw_full.splitlines(), start=1):
        total_lines = idx
        if start_line is not None and idx < start_line:
            continue
        if end_line is not None and idx > end_line:
            break
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(obj, dict):
            malformed += 1
            continue
        rows.append((idx, obj))
    return rows, total_lines, malformed


def detect_format(rows: list[tuple[int, dict[str, Any]]]) -> str:
    for _, obj in rows[:100]:
        if str(obj.get("schema_version") or "").startswith("ATIF") and isinstance(obj.get("steps"), list):
            return "atif"
        t = obj.get("type")
        if t == "event" and isinstance(obj.get("event"), dict) and obj["event"].get("type") in _CC_EVENT_TYPES:
            return "command-code"
        if t == "result" and "sessionId" in obj and ("finalText" in obj or "usage" in obj):
            return "command-code"
        if t in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC") and "step_index" in obj:
            return "antigravity"
        if t in ("session_meta", "response_item", "turn_context"):
            return "codex"
        if t in ("thread.started", "item.completed", "item.started", "turn.started", "turn.completed"):
            return "codex-exec"
        if t in ("user", "assistant") and "message" in obj:
            return "claude"
        if t in ("text", "tool_use", "step_start", "step_finish") and isinstance(obj.get("part"), dict):
            return "opencode"
        if (t == "session" and "version" in obj) or t == "model_change":
            return "omp"
        if t == "message" and isinstance(obj.get("message"), dict):
            return "omp"
    raise ValueError(
        f"Unrecognized session log format (expected one of {', '.join(SUPPORTED_FORMATS)})."
    )


def _unquote_ag_arg(val: Any) -> Any:
    if isinstance(val, str) and len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _extract_events_antigravity(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        t = obj.get("type")
        if t == "USER_INPUT":
            raw = str(obj.get("content") or "")
            m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", raw, re.DOTALL)
            txt = _clean_user_text(m.group(1) if m else raw)
            if txt:
                events.append({"kind": "user", "line": line_no, "text": txt})
        elif t == "PLANNER_RESPONSE":
            txt = str(obj.get("content") or "").strip()
            if txt:
                events.append({"kind": "assistant", "line": line_no, "text": txt})
            for tc in obj.get("tool_calls") or []:
                args = tc.get("args")
                if isinstance(args, dict):
                    args = {k: _unquote_ag_arg(v) for k, v in args.items()}
                events.append(
                    {
                        "kind": "tool",
                        "line": line_no,
                        "name": str(tc.get("name") or "unknown"),
                        "args": args,
                    }
                )
        elif t == "GENERIC":
            is_err = obj.get("exit_code") not in (0, None) or obj.get("status") == "ERROR"
            events.append(
                {
                    "kind": "result",
                    "line": line_no,
                    "output": str(obj.get("content") or ""),
                    "is_error": is_err,
                    "exit_code": obj.get("exit_code"),
                }
            )
    return events


def _extract_events_claude(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        if obj.get("isMeta") or obj.get("isSidechain"):
            continue
        msg = obj.get("message") or {}
        content = msg.get("content")
        if obj.get("type") == "user":
            if isinstance(content, str):
                txt = _clean_user_text(content)
                if txt:
                    events.append({"kind": "user", "line": line_no, "text": txt})
                continue
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    events.append(
                        {
                            "kind": "result",
                            "line": line_no,
                            "output": _text_of(block.get("content")),
                            "is_error": bool(block.get("is_error")),
                        }
                    )
                elif block.get("type") == "text":
                    txt = _clean_user_text(str(block.get("text") or ""))
                    if txt:
                        events.append({"kind": "user", "line": line_no, "text": txt})
        elif obj.get("type") == "assistant":
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and str(block.get("text") or "").strip():
                    events.append({"kind": "assistant", "line": line_no, "text": str(block["text"])})
                elif block.get("type") == "tool_use":
                    events.append(
                        {
                            "kind": "tool",
                            "line": line_no,
                            "name": str(block.get("name") or "unknown"),
                            "args": block.get("input"),
                        }
                    )
    return events


def _extract_events_codex(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        if obj.get("type") != "response_item":
            continue
        payload = obj.get("payload") or {}
        pt = payload.get("type")
        if pt == "message":
            role = payload.get("role")
            txt = _text_of(payload.get("content"))
            if role == "user":
                txt = _clean_user_text(txt)
                if txt:
                    events.append({"kind": "user", "line": line_no, "text": txt})
            elif role == "assistant" and txt.strip():
                events.append({"kind": "assistant", "line": line_no, "text": txt})
        elif pt in ("function_call", "custom_tool_call", "local_shell_call"):
            args = payload.get("arguments") or payload.get("input") or payload.get("action")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            events.append(
                {
                    "kind": "tool",
                    "line": line_no,
                    "name": str(payload.get("name") or pt),
                    "args": args,
                }
            )
        elif pt in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            out = payload.get("output")
            out_s = _text_of(out) if isinstance(out, list) else str(out or "")
            is_err = bool(re.search(r"Process exited with code [1-9]\d*|exit code:?\s*[1-9]\d*", out_s, re.I))
            events.append({"kind": "result", "line": line_no, "output": out_s, "is_error": is_err})
    return events


def _extract_events_codex_exec(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        if obj.get("type") != "item.completed":
            continue
        item = obj.get("item") or {}
        it = item.get("type")
        if it == "agent_message":
            events.append({"kind": "assistant", "line": line_no, "text": str(item.get("text") or "")})
        elif it == "command_execution":
            events.append({"kind": "tool", "line": line_no, "name": "shell", "args": {"command": item.get("command")}})
            events.append(
                {
                    "kind": "result",
                    "line": line_no,
                    "output": str(item.get("aggregated_output") or ""),
                    "is_error": item.get("exit_code") not in (0, None),
                    "exit_code": item.get("exit_code"),
                }
            )
        elif it == "file_change":
            events.append({"kind": "tool", "line": line_no, "name": "file_change", "args": {"changes": item.get("changes")}})
            events.append(
                {
                    "kind": "result",
                    "line": line_no,
                    "output": str(item.get("status") or ""),
                    "is_error": item.get("status") == "failed",
                }
            )
        elif it in ("mcp_tool_call", "web_search", "todo_list"):
            events.append(
                {
                    "kind": "tool",
                    "line": line_no,
                    "name": it,
                    "args": {k: v for k, v in item.items() if k not in ("id", "type")},
                }
            )
    return events


def _extract_events_omp(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        if obj.get("type") != "message":
            continue
        msg = obj.get("message") or {}
        role = msg.get("role")
        if role == "user":
            txt = _clean_user_text(_text_of(msg.get("content")))
            if txt:
                events.append({"kind": "user", "line": line_no, "text": txt})
        elif role == "assistant":
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and str(block.get("text") or "").strip():
                    events.append({"kind": "assistant", "line": line_no, "text": str(block["text"])})
                elif block.get("type") == "toolCall":
                    events.append(
                        {
                            "kind": "tool",
                            "line": line_no,
                            "name": str(block.get("name") or "unknown"),
                            "args": block.get("arguments"),
                        }
                    )
        elif role == "toolResult":
            events.append(
                {
                    "kind": "result",
                    "line": line_no,
                    "output": _text_of(msg.get("content")),
                    "is_error": bool(msg.get("isError")),
                }
            )
    return events


def _extract_events_opencode(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        t = obj.get("type")
        part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
        if t == "text":
            txt = str(part.get("text") or obj.get("text") or "").strip()
            if txt:
                events.append({"kind": "assistant", "line": line_no, "text": txt})
        elif t == "user":
            txt = _clean_user_text(str(part.get("text") or obj.get("text") or ""))
            if txt:
                events.append({"kind": "user", "line": line_no, "text": txt})
        elif t == "tool_use":
            st = part.get("state") if isinstance(part.get("state"), dict) else {}
            tname = str(part.get("tool") or part.get("name") or "tool")
            inp = st.get("input") if "input" in st else part.get("input")
            events.append({"kind": "tool", "line": line_no, "name": tname, "args": inp})
            out = st.get("output") if "output" in st else st.get("error")
            is_err = str(st.get("status") or "") in ("error", "failed") or bool(st.get("error"))
            if out is not None or is_err:
                events.append({"kind": "result", "line": line_no, "output": str(out or ""), "is_error": is_err})
    return events


def _extract_events_atif(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, obj in rows:
        for step in obj.get("steps") or []:
            if not isinstance(step, dict):
                continue
            sid = int(step.get("step_id") or line_no)
            src = str(step.get("source") or "")
            msg = str(step.get("message") or "").strip()
            if src == "user":
                cleaned = _clean_user_text(msg)
                if cleaned:
                    events.append({"kind": "user", "line": sid, "text": cleaned})
            elif src == "agent" and msg:
                events.append({"kind": "assistant", "line": sid, "text": msg})
            obs_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            obs = step.get("observation")
            if isinstance(obs, dict):
                for r in obs.get("results") or []:
                    if isinstance(r, dict):
                        obs_map[str(r.get("source_call_id") or "")].append(r)
            matched: set[str] = set()
            for tc in step.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                cid = str(tc.get("tool_call_id") or "")
                fname = str(tc.get("function_name") or tc.get("name") or "tool")
                events.append({"kind": "tool", "line": sid, "name": fname, "args": tc.get("arguments")})
                if cid and cid in obs_map:
                    matched.add(cid)
                    for r in obs_map[cid]:
                        ec = r.get("exit_code")
                        events.append(
                            {
                                "kind": "result",
                                "line": sid,
                                "output": str(r.get("content") or ""),
                                "is_error": bool(r.get("is_error")) or (ec not in (0, None)),
                                "exit_code": ec,
                            }
                        )
            if isinstance(obs, dict):
                for r in obs.get("results") or []:
                    if not isinstance(r, dict):
                        continue
                    cid = str(r.get("source_call_id") or "")
                    if cid and cid in matched:
                        continue
                    ec = r.get("exit_code")
                    events.append(
                        {
                            "kind": "result",
                            "line": sid,
                            "output": str(r.get("content") or ""),
                            "is_error": bool(r.get("is_error")) or (ec not in (0, None)),
                            "exit_code": ec,
                        }
                    )
    return events


def _extract_events_command_code(rows: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    # Prefer run_end.result.nextState.messages when present for full user+assistant+tool history.
    run_end_line: int | None = None
    next_msgs: list[dict[str, Any]] | None = None
    for line_no, obj in reversed(rows):
        if obj.get("type") == "event" and isinstance(obj.get("event"), dict):
            ev = obj["event"]
            if ev.get("type") == "run_end":
                res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
                ns = res.get("nextState") if isinstance(res.get("nextState"), dict) else {}
                if isinstance(ns.get("messages"), list) and ns["messages"]:
                    run_end_line = line_no
                    next_msgs = ns["messages"]
                    break
    if next_msgs is not None:
        lno = run_end_line or 1
        for m in next_msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role == "user":
                if isinstance(content, str):
                    txt = _clean_user_text(content)
                    if txt:
                        events.append({"kind": "user", "line": lno, "text": txt})
                    continue
                for b in content or []:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "tool_result":
                        out = _text_of(b.get("content"))
                        m_ec = _EXIT_CODE_ERR_RE.search(out)
                        is_err = bool(b.get("is_error") or b.get("isError") or m_ec)
                        events.append({"kind": "result", "line": lno, "output": out, "is_error": is_err, "exit_code": int(m_ec.group(1)) if m_ec else (1 if is_err else 0)})
                    elif bt == "text":
                        txt = _clean_user_text(str(b.get("text") or ""))
                        if txt:
                            events.append({"kind": "user", "line": lno, "text": txt})
            elif role == "assistant":
                for b in content or []:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text" and str(b.get("text") or "").strip():
                        events.append({"kind": "assistant", "line": lno, "text": str(b["text"])})
                    elif bt == "tool_use":
                        events.append({"kind": "tool", "line": lno, "name": str(b.get("name") or "tool"), "args": b.get("input")})
        return events

    # Fallback for truncated streams without run_end
    for line_no, obj in rows:
        if obj.get("type") != "event" or not isinstance(obj.get("event"), dict):
            continue
        ev = obj["event"]
        et = ev.get("type")
        if et == "message_end":
            for b in ev.get("content") or []:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text" and str(b.get("text") or "").strip():
                    events.append({"kind": "assistant", "line": line_no, "text": str(b["text"])})
                elif bt == "tool_use":
                    events.append({"kind": "tool", "line": line_no, "name": str(b.get("name") or "tool"), "args": b.get("input")})
        elif et in ("tool_completed", "tool_failed", "tool_error"):
            res = ev.get("result") if ev.get("result") is not None else ev.get("error")
            out = _text_of(res)
            m_ec = _EXIT_CODE_ERR_RE.search(out)
            is_err = et != "tool_completed" or bool(ev.get("is_error") or ev.get("isError") or ev.get("error") or m_ec)
            events.append({"kind": "result", "line": line_no, "output": out, "is_error": is_err, "exit_code": int(m_ec.group(1)) if m_ec else (1 if is_err else 0)})
    return events


EVENT_EXTRACTORS = {
    "antigravity": _extract_events_antigravity,
    "claude": _extract_events_claude,
    "codex": _extract_events_codex,
    "codex-exec": _extract_events_codex_exec,
    "command-code": _extract_events_command_code,
    "omp": _extract_events_omp,
    "opencode": _extract_events_opencode,
    "atif": _extract_events_atif,
}


def _load_rates(pricing_path: Path | None = None) -> dict[str, dict[str, float]]:
    rates = dict(DEFAULT_RATES_PER_M)
    if pricing_path is not None:
        extra = json.loads(pricing_path.read_text(encoding="utf-8"))
        if not isinstance(extra, dict):
            raise ValueError(f"Pricing file must be a JSON object: {pricing_path}")
        rates.update(extra)
    return rates


def _estimate_cost(
    models: list[str],
    fmt: str,
    uncached: int,
    cached: int,
    cache_write: int,
    output: int,
    rates: dict[str, dict[str, float]],
) -> tuple[float | None, str]:
    model = models[-1] if models else ""
    ml = model.lower()
    key: str | None = None
    rate: dict[str, float] | None = None
    if ml:
        for prefix, r in rates.items():
            if prefix.lower() in ml:
                key, rate = prefix, r
                break
    if rate is None and fmt in rates:
        key, rate = fmt, rates[fmt]
    if rate is None:
        return None, "unpriced"
    usd = (
        uncached * rate.get("input", 0.0)
        + cached * rate.get("cached", 0.0)
        + cache_write * rate.get("cache_write", rate.get("input", 0.0))
        + output * rate.get("output", 0.0)
    ) / 1_000_000.0
    return round(usd, 6), f"api_pricing({key})"


def summarize_tokens(
    rows: list[tuple[int, dict[str, Any]]],
    fmt: str,
    *,
    pricing_path: Path | None = None,
) -> dict[str, Any]:
    rates = _load_rates(pricing_path)
    uncached = cached = cache_write = out_tok = turns = 0
    reasoning: int | None = None
    explicit_cost: float | None = None
    models: list[str] = []
    saw_usage = False

    if fmt == "antigravity":
        for _, obj in rows:
            if obj.get("type") != "PLANNER_RESPONSE":
                continue
            if obj.get("model"):
                models.append(str(obj["model"]))
            if any(k in obj for k in ("input_tokens", "cache_read_tokens", "output_tokens")):
                saw_usage = True
                turns += 1
                uncached += int(obj.get("input_tokens") or 0)
                cached += int(obj.get("cache_read_tokens") or 0)
                out_tok += int(obj.get("output_tokens") or 0)
                r_val = obj.get("reasoning_tokens") if obj.get("reasoning_tokens") is not None else obj.get("thinking_tokens")
                if r_val is not None:
                    reasoning = (reasoning or 0) + int(r_val)
    elif fmt == "claude":
        for _, obj in rows:
            if obj.get("costUSD") is not None:
                explicit_cost = (explicit_cost or 0.0) + float(obj["costUSD"])
            elif obj.get("total_cost_usd") is not None:
                explicit_cost = float(obj["total_cost_usd"])
            msg = obj.get("message") or {}
            u = msg.get("usage") or obj.get("usage")
            if isinstance(u, dict) and obj.get("type") == "assistant":
                saw_usage = True
                turns += 1
                if msg.get("model"):
                    models.append(str(msg["model"]))
                uncached += int(u.get("input_tokens") or 0)
                cached += int(u.get("cache_read_input_tokens") or 0)
                cache_write += int(u.get("cache_creation_input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
                if u.get("reasoning_tokens") is not None:
                    reasoning = (reasoning or 0) + int(u["reasoning_tokens"])
    elif fmt == "codex":
        last_tot: dict[str, Any] | None = None
        for _, obj in rows:
            t = obj.get("type")
            pl = obj.get("payload") or {}
            if t == "turn_context":
                turns += 1
                if pl.get("model"):
                    models.append(str(pl["model"]))
            elif t == "event_msg" and pl.get("type") == "token_count":
                tot = (pl.get("info") or {}).get("total_token_usage")
                if isinstance(tot, dict):
                    last_tot = tot
        if last_tot is not None:
            saw_usage = True
            total_in = int(last_tot.get("input_tokens") or 0)
            cached = int(last_tot.get("cached_input_tokens") or 0)
            uncached = max(0, total_in - cached)
            out_tok = int(last_tot.get("output_tokens") or 0)
            if last_tot.get("reasoning_output_tokens") is not None:
                reasoning = int(last_tot["reasoning_output_tokens"])
    elif fmt == "codex-exec":
        for _, obj in rows:
            u = obj.get("usage")
            if isinstance(u, dict):
                saw_usage = True
                turns += 1
                total_in = int(u.get("input_tokens") or 0)
                c = int(u.get("cached_input_tokens") or 0)
                cw = int(u.get("cache_write_input_tokens") or 0)
                cached += c
                cache_write += cw
                uncached += max(0, total_in - c - cw)
                out_tok += int(u.get("output_tokens") or 0)
                if u.get("reasoning_output_tokens") is not None:
                    reasoning = (reasoning or 0) + int(u["reasoning_output_tokens"])
    elif fmt == "atif":
        doc = rows[0][1] if rows else {}
        agent_info = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
        if agent_info.get("model_name"):
            models.append(str(agent_info["model_name"]))
        fm = doc.get("final_metrics") if isinstance(doc.get("final_metrics"), dict) else {}
        steps = doc.get("steps") if isinstance(doc.get("steps"), list) else []
        turns = sum(1 for s in steps if isinstance(s, dict) and s.get("source") == "agent")
        if fm.get("total_prompt_tokens") is not None or fm.get("total_completion_tokens") is not None:
            saw_usage = True
            tot_in = int(fm.get("total_prompt_tokens") or 0)
            cached = int(fm.get("total_cached_tokens") or 0)
            uncached = max(0, tot_in - cached)
            out_tok = int(fm.get("total_completion_tokens") or 0)
            if fm.get("total_reasoning_tokens") is not None:
                reasoning = int(fm["total_reasoning_tokens"])
            if fm.get("total_cost_usd") is not None:
                explicit_cost = float(fm["total_cost_usd"])
        else:
            for st in steps:
                if not isinstance(st, dict):
                    continue
                m = st.get("metrics")
                if isinstance(m, dict) and any(m.get(k) is not None for k in ("prompt_tokens", "completion_tokens", "cached_tokens")):
                    saw_usage = True
                    p_tok = int(m.get("prompt_tokens") or 0)
                    c_tok = int(m.get("cached_tokens") or 0)
                    cached += c_tok
                    uncached += max(0, p_tok - c_tok)
                    out_tok += int(m.get("completion_tokens") or 0)
                    if m.get("reasoning_tokens") is not None:
                        reasoning = (reasoning or 0) + int(m["reasoning_tokens"])
                    if m.get("cost_usd") is not None:
                        explicit_cost = (explicit_cost or 0.0) + float(m["cost_usd"])
    elif fmt == "opencode":
        for _, obj in rows:
            part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
            if part.get("model"):
                models.append(str(part["model"]))
            toks = part.get("tokens")
            if isinstance(toks, dict):
                saw_usage = True
                turns += 1
                uncached += int(toks.get("input") or 0)
                out_tok += int(toks.get("output") or 0)
                if toks.get("reasoning") is not None:
                    reasoning = (reasoning or 0) + int(toks["reasoning"])
                cache = toks.get("cache")
                if isinstance(cache, dict):
                    cached += int(cache.get("read") or 0)
                    cache_write += int(cache.get("write") or 0)
            if part.get("cost") is not None:
                explicit_cost = (explicit_cost or 0.0) + float(part["cost"])
    elif fmt == "command-code":
        agg_u: dict[str, Any] | None = None
        req_us: list[dict[str, Any]] = []
        turn_us: list[dict[str, Any]] = []
        run_tc = 0
        for _, obj in rows:
            t = obj.get("type")
            if t == "event" and isinstance(obj.get("event"), dict):
                ev = obj["event"]
                et = ev.get("type")
                if ev.get("model"):
                    models.append(str(ev["model"]))
                if et == "model_request_end" and isinstance(ev.get("usage"), dict):
                    req_us.append(ev["usage"])
                elif et == "turn_end" and isinstance(ev.get("usage"), dict):
                    turn_us.append(ev["usage"])
                elif et == "run_end" and isinstance(ev.get("result"), dict):
                    res = ev["result"]
                    if res.get("turnCount") is not None:
                        run_tc = int(res["turnCount"])
                    if isinstance(res.get("usage"), dict):
                        agg_u = res["usage"]
                    for ck in ("costUsd", "cost_usd", "total_cost_usd"):
                        if res.get(ck) is not None:
                            explicit_cost = float(res[ck])
            elif t == "result":
                if obj.get("model"):
                    models.append(str(obj["model"]))
                if isinstance(obj.get("usage"), dict):
                    agg_u = obj["usage"]
                for ck in ("costUsd", "cost_usd", "total_cost_usd"):
                    if obj.get(ck) is not None:
                        explicit_cost = float(obj[ck])
        turns = len(req_us) or len(turn_us) or run_tc or (1 if agg_u is not None else 0)
        if agg_u is not None:
            saw_usage = True
            tot_in = int(agg_u.get("inputTokens") or agg_u.get("input_tokens") or 0)
            cached = int(agg_u.get("cacheReadTokens") or agg_u.get("cached_input_tokens") or 0)
            cache_write = int(agg_u.get("cacheWriteTokens") or agg_u.get("cache_creation_input_tokens") or 0)
            uncached = max(0, tot_in - cached - cache_write)
            out_tok = int(agg_u.get("outputTokens") or agg_u.get("output_tokens") or 0)
            r_val = agg_u.get("reasoningTokens") if agg_u.get("reasoningTokens") is not None else agg_u.get("reasoning_tokens")
            if r_val is not None:
                reasoning = int(r_val)
        elif req_us or turn_us:
            saw_usage = True
            for u in (req_us or turn_us):
                tot_in = int(u.get("inputTokens") or u.get("input_tokens") or 0)
                c = int(u.get("cacheReadTokens") or u.get("cached_input_tokens") or 0)
                cw = int(u.get("cacheWriteTokens") or u.get("cache_creation_input_tokens") or 0)
                cached += c
                cache_write += cw
                uncached += max(0, tot_in - c - cw)
                out_tok += int(u.get("outputTokens") or u.get("output_tokens") or 0)
                r_val = u.get("reasoningTokens") if u.get("reasoningTokens") is not None else u.get("reasoning_tokens")
                if r_val is not None:
                    reasoning = (reasoning or 0) + int(r_val)
    elif fmt == "omp":
        for _, obj in rows:
            if obj.get("type") == "model_change" and obj.get("modelId"):
                models.append(str(obj["modelId"]))
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
            u = msg.get("usage")
            if isinstance(u, dict):
                saw_usage = True
                turns += 1
                if msg.get("model"):
                    models.append(str(msg["model"]))
                uncached += int(u.get("input") or u.get("input_tokens") or 0)
                cached += int(u.get("cacheRead") or u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
                cache_write += int(u.get("cacheWrite") or u.get("cache_creation_input_tokens") or 0)
                out_tok += int(u.get("output") or u.get("output_tokens") or 0)
                r_val = u.get("reasoning") if u.get("reasoning") is not None else u.get("reasoning_tokens")
                if r_val is not None:
                    reasoning = (reasoning or 0) + int(r_val)
                cost = u.get("cost")
                if isinstance(cost, dict) and cost.get("total") is not None:
                    explicit_cost = (explicit_cost or 0.0) + float(cost["total"])
                elif isinstance(cost, (int, float)):
                    explicit_cost = (explicit_cost or 0.0) + float(cost)
                elif u.get("cost_usd") is not None:
                    explicit_cost = (explicit_cost or 0.0) + float(u["cost_usd"])

    if not saw_usage:
        return {
            "measured": False,
            "reason": "no token usage records found in sliced log",
            "models": sorted(set(models)),
            "usage_turns": 0,
            "input_tokens": None,
            "uncached_input_tokens": None,
            "cached_input_tokens": None,
            "cache_write_input_tokens": None,
            "cache_hit_pct": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "cost_usd": None,
            "cost_basis": "unavailable",
        }

    total_in = uncached + cached + cache_write
    cache_hit_pct = round((cached / total_in) * 100.0, 2) if total_in > 0 else None
    if explicit_cost is not None:
        cost_usd, cost_basis = round(explicit_cost, 6), "harness_reported_usd"
    else:
        cost_usd, cost_basis = _estimate_cost(models, fmt, uncached, cached, cache_write, out_tok, rates)

    return {
        "measured": True,
        "reason": None,
        "models": sorted(set(models)),
        "usage_turns": turns,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": cache_write,
        "cache_hit_pct": cache_hit_pct,
        "cache_hit_formula": f"{cached} / {total_in} * 100" if total_in > 0 else None,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis,
    }


def extract_documented_scripts(skill_path: Path) -> list[str]:
    """Extract documented script paths & `-m` modules from a skill's SKILL.md and references/*.md."""
    skill_dir = skill_path.parent if skill_path.is_file() else skill_path
    skill_md = skill_path if skill_path.is_file() else (skill_dir / "SKILL.md")
    if not skill_md.is_file():
        raise FileNotFoundError(f"SKILL.md not found at {skill_md}")

    md_files = [skill_md]
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        md_files.extend(sorted(refs_dir.glob("*.md")))

    found: set[str] = set()
    for mf in md_files:
        text = mf.read_text(encoding="utf-8")
        # Scan bash/sh code blocks AND inline backtick commands
        chunks = re.findall(r"```(?:bash|sh|zsh|shell)?\n(.*?)```", text, flags=re.DOTALL)
        chunks.extend(re.findall(r"`([^`\n]+)`", text))
        for chunk in chunks:
            joined = re.sub(r"\\\n\s*", " ", chunk)
            for raw_line in joined.splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                for m in _SCRIPT_PATH_RE.finditer(line):
                    p = m.group(1).lstrip("./")
                    if p.startswith(("scripts/", ".agents/")) or p.endswith((".py", ".sh")):
                        # Only track executable-looking script paths (avoid prose refs like tests/foo.py unless invoked)
                        if "/" in p and not p.startswith(("tests/", "loop/", "kb/", "data/")):
                            found.add(p)
                for m in _PY_MOD_RE.finditer(line):
                    mod = m.group(1)
                    if mod not in ("unittest", "json.tool", "pip", "venv"):
                        found.add(f"-m {mod}")
    return sorted(found)


def _command_from_tool(name: str, args: Any) -> str | None:
    if isinstance(args, dict):
        for k in ("CommandLine", "command", "cmd"):
            v = args.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        if isinstance(args.get("cmd"), list):
            return " ".join(str(x) for x in args["cmd"])
    elif isinstance(args, str) and name.lower() in ("bash", "shell", "run_command", "local_shell_call", "shell_command"):
        return args.strip()
    return None


def _command_stem(cmd: str) -> str:
    """Normalize a shell command into a compact stem for clustering repeated work."""
    first = re.split(r"\s*(?:&&|\|\||;|\n)\s*", cmd.strip(), maxsplit=1)[0].strip()
    if _INLINE_PY_RE.search(first):
        return "python -c <inline>"
    m_mod = _PY_MOD_RE.search(first)
    if m_mod:
        return f"python -m {m_mod.group(1)}"
    m_sc = _SCRIPT_PATH_RE.search(first)
    if m_sc:
        return m_sc.group(1)
    tokens = first.split()
    if not tokens:
        return "<empty>"
    if tokens[0] in ("git", "python", "python3", "pytest", "npm", "cargo", "tmux", "curl") and len(tokens) >= 2:
        return f"{tokens[0]} {tokens[1]}"
    return tokens[0]


def _classify_error(tool_name: str, cmd: str | None, output: str) -> str:
    low = output.lower()
    if any(k in low for k in ("read-only file system", "sandbox", "permission denied", "failed to connect to localhost", "not allowed")):
        return "sandbox_or_permission"
    if any(k in low for k in ("timed out", "timeout", "deadline exceeded")):
        return "timeout"
    if any(k in low for k in ("syntax error", "command substitution", "unterminated", "unexpected eof")):
        return "quoting_or_shell_syntax"
    if "edit" in tool_name.lower() and any(k in low for k in ("not found", "target", "mismatch", "failed")):
        return "edit_target_mismatch"
    if any(k in low for k in ("unrecognized arguments", "unexpected keyword argument", "unknown option", "invalid choice", "typeerror")):
        return "cli_flag_or_signature"
    if any(k in low for k in ("no such file", "file does not exist", "does not exist", "filenotfounderror", "keyerror", "modulenotfounderror", "importerror")):
        return "missing_file_or_key"
    return "other"


def _files_written_in_tool(name: str, args: Any) -> list[str]:
    files: list[str] = []
    if isinstance(args, dict):
        if re.search(r"write|edit|patch|create|notebook|replace", name, re.IGNORECASE):
            for k in PATH_KEYS:
                val = args.get(k)
                if isinstance(val, str) and val.strip():
                    files.append(val.strip())
        for ch in args.get("changes") or []:
            if isinstance(ch, dict) and isinstance(ch.get("path"), str):
                files.append(ch["path"].strip())
    blob = args if isinstance(args, str) else json.dumps(args) if args else ""
    for m in re.finditer(r"\*\*\* (?:Add|Update) File: (\S+)", blob):
        files.append(m.group(1))
    return files


def _is_likely_adhoc_file(path_str: str) -> bool:
    low = path_str.replace("\\", "/").lower()
    name = Path(low).name
    if any(seg in low for seg in ("/scratch/", "/tmp/", "tmp_", "_tmp", "scratch_", "adhoc_")) or low.startswith(("scratch/", "tmp/")):
        return True
    managed_roots = ("scripts/", "tests/", "loop/", ".agents/skills/", "skill-distill/")
    in_managed_dir = low.startswith(managed_roots) or any(f"/{root}" in low for root in managed_roots)
    if (
        name.endswith((".py", ".sh"))
        and not in_managed_dir
        and (
            any(
                tok in name
                for tok in (
                    "probe",
                    "bench",
                    "ablation",
                    "shootout",
                    "eval_",
                    "debug_",
                    "check_",
                    "test_tmp",
                    "opt_",
                    "verify_",
                    "pareto_",
                    "sweep_",
                    "tune_",
                    "exp_",
                )
            )
            or name.endswith("_test.py")
            or bool(re.search(r"(?:^stage\d+_|_v\d+\.(?:py|sh)$)", name))
        )
    ):
        return True
    return False


def audit_session(
    log_path: Path,
    *,
    fmt: str = "auto",
    start_line: int | None = None,
    end_line: int | None = None,
    skill_path: Path | None = None,
    pricing_path: Path | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    rows, total_lines, malformed_lines = read_jsonl_slice(
        log_path, start_line=start_line, end_line=end_line
    )
    if not rows:
        raise ValueError(
            f"No valid JSON objects found in {log_path} (lines {start_line or 1}..{end_line or total_lines}, "
            f"malformed={malformed_lines})."
        )
    detected = detect_format(rows) if fmt == "auto" else fmt
    if detected not in EVENT_EXTRACTORS:
        raise ValueError(f"Unsupported session format '{detected}'; expected one of {SUPPORTED_FORMATS}")

    events = EVENT_EXTRACTORS[detected](rows)
    tokens = summarize_tokens(rows, detected, pricing_path=pricing_path)

    doc_scripts = extract_documented_scripts(skill_path) if skill_path is not None else []
    script_hits: dict[str, dict[str, int]] = {s: {"invocations": 0, "errors": 0} for s in doc_scripts}

    user_turns: list[dict[str, Any]] = []
    assistant_turns = 0
    tool_calls = 0
    tool_errors = 0
    subagent_calls = 0
    tool_name_counts: Counter[str] = Counter()
    cmd_stem_counts: Counter[str] = Counter()
    cmd_stem_errors: Counter[str] = Counter()
    inline_py_calls: list[dict[str, Any]] = []
    pipe_py_count = 0
    heredoc_count = 0
    file_write_counts: Counter[str] = Counter()
    error_categories: Counter[str] = Counter()
    error_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Pair each tool call with its immediately following result(s)
    paired_tools: list[dict[str, Any]] = []
    pending_tools: list[dict[str, Any]] = []

    for ev in events:
        kind = ev["kind"]
        if kind == "user":
            user_turns.append({"line": ev["line"], "text": _clip(ev["text"], 260)})
        elif kind == "assistant":
            assistant_turns += 1
        elif kind == "tool":
            tool_calls += 1
            tname = ev["name"]
            tool_name_counts[tname] += 1
            if tname in ("invoke_subagent", "Agent", "Task"):
                subagent_calls += 1
            cmd = _command_from_tool(tname, ev["args"])
            stem = _command_stem(cmd) if cmd else tname
            if cmd:
                cmd_stem_counts[stem] += 1
                if _INLINE_PY_RE.search(cmd):
                    inline_py_calls.append({"line": ev["line"], "snippet": _clip(cmd, 200)})
                if _PIPE_PY_RE.search(cmd):
                    pipe_py_count += 1
                if _HEREDOC_RE.search(cmd):
                    heredoc_count += 1
            for fp in _files_written_in_tool(tname, ev["args"]):
                file_write_counts[fp] += 1

            matched_doc_scripts: list[str] = []
            if cmd and doc_scripts:
                for ds in doc_scripts:
                    if ds.startswith("-m "):
                        mod = ds[3:]
                        if re.search(rf"-m\s+{re.escape(mod)}\b", cmd):
                            matched_doc_scripts.append(ds)
                    else:
                        # Match exact path or basename under scripts/
                        if ds in cmd or (ds.startswith("scripts/") and Path(ds).name in cmd and "scripts/" in cmd):
                            matched_doc_scripts.append(ds)
                for ds in matched_doc_scripts:
                    script_hits[ds]["invocations"] += 1

            rec = {
                "line": ev["line"],
                "name": tname,
                "cmd": cmd,
                "stem": stem,
                "matched_doc_scripts": matched_doc_scripts,
                "is_error": False,
                "error_output": None,
            }
            paired_tools.append(rec)
            pending_tools.append(rec)
        elif kind == "result":
            target = pending_tools.pop(0) if pending_tools else None
            if ev["is_error"]:
                tool_errors += 1
                tname = target["name"] if target else "unknown"
                cmd = target["cmd"] if target else None
                stem = target["stem"] if target else "unknown"
                if target is not None:
                    target["is_error"] = True
                    target["error_output"] = ev["output"]
                    for ds in target["matched_doc_scripts"]:
                        script_hits[ds]["errors"] += 1
                if cmd:
                    cmd_stem_errors[stem] += 1
                cat = _classify_error(tname, cmd, ev["output"])
                error_categories[cat] += 1
                if len(error_samples[cat]) < 3:
                    error_samples[cat].append(
                        {
                            "line": ev["line"],
                            "tool": tname,
                            "stem": stem,
                            "sample": _clip(ev["output"], 220),
                        }
                    )

    # Detect retry streaks (>= 2 consecutive errored calls with same stem)
    retry_streaks: list[dict[str, Any]] = []
    i = 0
    while i < len(paired_tools):
        if paired_tools[i]["is_error"]:
            stem = paired_tools[i]["stem"]
            j = i + 1
            while j < len(paired_tools) and paired_tools[j]["is_error"] and paired_tools[j]["stem"] == stem:
                j += 1
            if j - i >= 2:
                retry_streaks.append(
                    {
                        "stem": stem,
                        "count": j - i,
                        "start_line": paired_tools[i]["line"],
                        "end_line": paired_tools[j - 1]["line"],
                    }
                )
            i = j
        else:
            i += 1

    script_coverage: list[dict[str, Any]] = []
    for ds in doc_scripts:
        inv = script_hits[ds]["invocations"]
        errs = script_hits[ds]["errors"]
        if inv == 0:
            status = "UNUSED"
        elif errs > 0 and (errs / inv) >= 0.3:
            status = "HIGH_ERROR"
        else:
            status = "USED"
        script_coverage.append(
            {
                "script": ds,
                "invocations": inv,
                "errors": errs,
                "status": status,
            }
        )

    adhoc_files = [
        {"path": p, "writes": c}
        for p, c in file_write_counts.most_common()
        if _is_likely_adhoc_file(p)
    ]
    top_written_files = [{"path": p, "writes": c} for p, c in file_write_counts.most_common(top_n)]

    error_rate_pct = round((tool_errors / tool_calls) * 100.0, 2) if tool_calls > 0 else None
    error_rate_formula = f"{tool_errors} / {tool_calls} * 100" if tool_calls > 0 else None
    last_obj = rows[-1][1]
    last_step_index = last_obj.get("step_index") if isinstance(last_obj.get("step_index"), int) else None
    last_ts = last_obj.get("created_at") or last_obj.get("timestamp")
    last_timestamp = str(last_ts) if last_ts else None

    return {
        "schema": "session_skill_audit_v1",
        "session_id": session_key_for_log(log_path),
        "source": str(log_path),
        "format": detected,
        "line_range": {
            "start": start_line or 1,
            "end": min(end_line, total_lines) if end_line is not None else total_lines,
            "total_file_lines": total_lines,
            "parsed_records": len(rows),
            "malformed_lines": malformed_lines,
            "last_step_index": last_step_index,
            "last_timestamp": last_timestamp,
        },
        "overview": {
            "user_turns": len(user_turns),
            "assistant_turns": assistant_turns,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "tool_error_rate_pct": error_rate_pct,
            "tool_error_rate_formula": error_rate_formula,
            "subagent_calls": subagent_calls,
            "tool_breakdown": dict(tool_name_counts.most_common(top_n)),
        },
        "tokens_and_cost": tokens,
        "user_requests": user_turns,
        "skill_coverage": {
            "skill_path": str(skill_path) if skill_path is not None else None,
            "documented_scripts_count": len(doc_scripts),
            "unused_scripts_count": sum(1 for r in script_coverage if r["status"] == "UNUSED"),
            "scripts": script_coverage,
        },
        "adhoc_and_repetition": {
            "inline_python_c_count": len(inline_py_calls),
            "inline_python_c_samples": inline_py_calls[:top_n],
            "pipe_to_python_count": pipe_py_count,
            "heredoc_count": heredoc_count,
            "likely_adhoc_files": adhoc_files,
            "top_written_files": top_written_files,
            "top_command_stems": [
                {"stem": s, "calls": c, "errors": cmd_stem_errors.get(s, 0)}
                for s, c in cmd_stem_counts.most_common(top_n)
            ],
        },
        "friction_and_errors": {
            "categories": dict(error_categories.most_common()),
            "samples": dict(error_samples),
            "retry_streaks": retry_streaks,
        },
    }


def _fmt_int(val: int | None) -> str:
    return "n/a" if val is None else f"{val:,}"


def render_markdown(report: dict[str, Any]) -> str:
    lr = report["line_range"]
    ov = report["overview"]
    tc = report["tokens_and_cost"]
    sc = report["skill_coverage"]
    ad = report["adhoc_and_repetition"]
    fr = report["friction_and_errors"]

    err_s = (
        f"{ov['tool_error_rate_pct']:.2f}% [{ov['tool_error_rate_formula']}]"
        if ov["tool_error_rate_pct"] is not None
        else "n/a (0 tool calls)"
    )
    lines = [
        f"# Session Log Audit (`{report['format']}`)",
        "",
        f"- **Source:** `{report['source']}` (lines `{lr['start']}..{lr['end']}` of `{lr['total_file_lines']}`, parsed `{lr['parsed_records']}`, malformed `{lr['malformed_lines']}`)",
        f"- **Activity:** user_turns={ov['user_turns']}, assistant_turns={ov['assistant_turns']}, tool_calls={ov['tool_calls']}, tool_errors={ov['tool_errors']} ({err_s}), subagents={ov['subagent_calls']}",
    ]

    if tc["measured"]:
        cost_s = f"${tc['cost_usd']:.4f} ({tc['cost_basis']})" if tc["cost_usd"] is not None else f"n/a ({tc['cost_basis']})"
        ch_s = f"{tc['cache_hit_pct']:.2f}% [{tc['cache_hit_formula']}]" if tc["cache_hit_pct"] is not None else "n/a"
        lines.append(
            f"- **Tokens & Cost:** models={', '.join(tc['models']) or 'n/a'} | in={_fmt_int(tc['input_tokens'])} "
            f"(uncached={_fmt_int(tc['uncached_input_tokens'])}, cached={_fmt_int(tc['cached_input_tokens'])}, hit={ch_s}) | "
            f"out={_fmt_int(tc['output_tokens'])} | reasoning={_fmt_int(tc['reasoning_tokens'])} | cost={cost_s}"
        )
    else:
        lines.append(f"- **Tokens & Cost:** n/a ({tc['reason']})")

    if report["user_requests"]:
        lines.extend(["", "## User Requests Timeline", ""])
        for idx, ur in enumerate(report["user_requests"], start=1):
            lines.append(f"{idx}. **[L{ur['line']}]** {ur['text']}")

    if sc["skill_path"] is not None:
        lines.extend(
            [
                "",
                f"## Skill Script Coverage (`{sc['skill_path']}`)",
                "",
                f"Documented scripts/modules: **{sc['documented_scripts_count']}** · Unused (0×): **{sc['unused_scripts_count']}**",
                "",
                "| Script / Module | Invocations | Errors | Status |",
                "| :--- | ---: | ---: | :---: |",
            ]
        )
        for row in sc["scripts"]:
            lines.append(f"| `{row['script']}` | {row['invocations']} | {row['errors']} | `{row['status']}` |")

    lines.extend(
        [
            "",
            "## Ad-Hoc & Repeated Work Signals",
            "",
            f"- Inline `python -c` invocations: **{ad['inline_python_c_count']}**",
            f"- Pipe-to-python (`| python`) invocations: **{ad['pipe_to_python_count']}**",
            f"- Shell heredocs (`<<EOF`): **{ad['heredoc_count']}**",
            f"- Likely ad-hoc/scratch scripts written: **{len(ad['likely_adhoc_files'])}**",
        ]
    )
    if ad["likely_adhoc_files"]:
        lines.append("")
        lines.append("### Likely Ad-Hoc / Scratch Files Written")
        for f in ad["likely_adhoc_files"]:
            lines.append(f"- `{f['path']}` ({f['writes']}×)")

    if ad["inline_python_c_samples"]:
        lines.append("")
        lines.append("### Sample Inline `python -c` Calls")
        for samp in ad["inline_python_c_samples"][:5]:
            lines.append(f"- **[L{samp['line']}]** `{samp['snippet']}`")

    if ad["top_command_stems"]:
        lines.extend(["", "### Top Command Stems", "", "| Command Stem | Calls | Errors |", "| :--- | ---: | ---: |"])
        for row in ad["top_command_stems"]:
            lines.append(f"| `{row['stem']}` | {row['calls']} | {row['errors']} |")

    if ad["top_written_files"]:
        lines.extend(["", "### Most-Edited / Written Files", "", "| File | Writes/Edits |", "| :--- | ---: |"])
        for row in ad["top_written_files"]:
            lines.append(f"| `{row['path']}` | {row['writes']} |")

    lines.extend(["", "## Friction & Error Categories", ""])
    if not fr["categories"]:
        lines.append("- None (0 tool errors recorded).")
    else:
        lines.extend(["| Category | Count | Sample |", "| :--- | ---: | :--- |"])
        for cat, cnt in fr["categories"].items():
            samp = (fr["samples"].get(cat) or [{}])[0]
            samp_s = f"[L{samp.get('line')}] `{samp.get('stem')}`: {samp.get('sample')}" if samp else "n/a"
            lines.append(f"| `{cat}` | {cnt} | {samp_s} |")

    if fr["retry_streaks"]:
        lines.extend(["", "### Consecutive Error Retry Streaks"])
        for st in fr["retry_streaks"]:
            lines.append(f"- `{st['stem']}`: {st['count']}× consecutive errors (lines L{st['start_line']}–L{st['end_line']})")

    return "\n".join(lines) + "\n"


def format_audit_one_liner(report: dict[str, Any]) -> str:
    """Compact one-line summary for orchestrators such as `distill.py evidence`."""
    ov = report.get("overview") or {}
    ad = report.get("adhoc_and_repetition") or {}
    cov = (report.get("skill_coverage") or {}).get("scripts") or []
    unused = sum(1 for r in cov if r.get("status") == "UNUSED")
    high_err = sum(1 for r in cov if r.get("status") == "HIGH_ERROR")
    adhoc_n = int(ad.get("inline_python_c_count") or 0) + len(ad.get("likely_adhoc_files") or [])
    streaks = len((report.get("friction_and_errors") or {}).get("retry_streaks") or [])
    parts = [f"scripts_unused={unused}", f"high_err={high_err}", f"adhoc={adhoc_n}"]
    if streaks:
        parts.append(f"retry_streaks={streaks}")
    if ov.get("tool_calls") is not None:
        parts.insert(0, f"calls={ov['tool_calls']}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", type=Path, default=None, help="Path to JSONL session transcript (omit with --show-checkpoints).")
    parser.add_argument("--format", choices=["auto", *SUPPORTED_FORMATS], default="auto", help="Session log format (default: auto).")
    parser.add_argument("--start-line", type=int, default=None, help="1-indexed inclusive start line to slice.")
    parser.add_argument("--end-line", type=int, default=None, help="1-indexed inclusive end line to slice.")
    parser.add_argument("--since-last", action="store_true", help="Resume from last_audited_line + 1 using the checkpoint file.")
    parser.add_argument("--record-checkpoint", action="store_true", help="Record/advance the analyzed line watermark in the checkpoint file.")
    parser.add_argument("--show-checkpoints", action="store_true", help="Print all recorded transcript audit checkpoints and exit.")
    parser.add_argument("--checkpoint-file", type=Path, default=None, help="Checkpoint JSON path (default: <repo>/memory/session_eval_checkpoints.json).")
    parser.add_argument("--note", default=None, help="Optional note stored with --record-checkpoint.")
    parser.add_argument("--skill", type=Path, default=None, help="Target skill directory or SKILL.md to check script coverage against.")
    parser.add_argument("--pricing", type=Path, default=None, help="Optional JSON file overriding per-1M token API rates.")
    parser.add_argument("--top", type=int, default=10, help="Max entries per ranked list (default: 10).")
    parser.add_argument("--json", action="store_true", help="Output structured JSON instead of Markdown.")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Optional file path to save the report.")
    args = parser.parse_args(argv)

    cp_path = args.checkpoint_file or default_checkpoint_path()

    if args.show_checkpoints:
        try:
            cp_data = load_checkpoints(cp_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        rendered = json.dumps(cp_data, indent=2) + "\n" if args.json else render_checkpoints_markdown(cp_data, cp_path)
        sys.stdout.write(rendered)
        return 0

    if args.log is None:
        print("Error: provide a session log path (or pass --show-checkpoints).", file=sys.stderr)
        return 2

    start_line = args.start_line
    session_id = session_key_for_log(args.log)
    if args.since_last:
        try:
            cp_data = load_checkpoints(cp_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        prev = (cp_data.get("sessions") or {}).get(session_id)
        if prev and prev.get("last_audited_line") is not None:
            start_line = int(prev["last_audited_line"]) + 1
            if args.log.is_file():
                with args.log.open("r", encoding="utf-8", errors="replace") as fh:
                    total_lines = sum(1 for _ in fh)
                if total_lines < start_line:
                    up_to_date = {
                        "schema": "session_skill_audit_v1",
                        "session_id": session_id,
                        "up_to_date": True,
                        "last_audited_line": int(prev["last_audited_line"]),
                        "total_file_lines": total_lines,
                        "checkpoint_file": str(cp_path),
                    }
                    if args.json:
                        sys.stdout.write(json.dumps(up_to_date, indent=2) + "\n")
                    else:
                        sys.stdout.write(
                            f"Up to date: `{session_id}` already audited through line {prev['last_audited_line']} "
                            f"(file currently has {total_lines} lines).\n"
                        )
                    return 0

    try:
        report = audit_session(
            args.log,
            fmt=args.format,
            start_line=start_line,
            end_line=args.end_line,
            skill_path=args.skill,
            pricing_path=args.pricing,
            top_n=args.top,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.record_checkpoint:
        lr = report["line_range"]
        cp_rec = record_checkpoint(
            cp_path,
            session_id=report["session_id"],
            log_name=args.log.name,
            fmt=report["format"],
            start_line=lr["start"],
            end_line=lr["end"],
            last_step_index=lr.get("last_step_index"),
            last_timestamp=lr.get("last_timestamp"),
            skill=str(args.skill) if args.skill is not None else None,
            note=args.note,
        )
        report["checkpoint"] = {"file": str(cp_path), "last_audited_line": cp_rec["last_audited_line"]}

    rendered = json.dumps(report, indent=2) + "\n" if args.json else render_markdown(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
