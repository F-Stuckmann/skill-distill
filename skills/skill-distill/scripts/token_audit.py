#!/usr/bin/env python3
"""Automated single-session token-spend & context-amplification auditor for skill-distill.

Parses a coding-agent session transcript (`codex-exec`, `codex`, `claude`, `omp`, `antigravity`)
plus `usage.json` and pinpoints *where* tokens were burned—especially early-turn raw file/JSON
dumps that get re-read quadratically across every remaining turn—so teachers can fix token waste
immediately after a single `-k 1` pilot trial.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


_JSON_DUMP_RE = re.compile(
    r"(?:\b(?:cat|head|tail|sed)\b[^\n]*\.json\b|--json\b(?!\s*>)|\bjson\.dumps\b)",
    re.I,
)
_SOURCE_READ_RE = re.compile(
    r"\b(?:cat|sed|head|tail|rg|grep)\b[^\n]*\.(?:py|cpp|c|h|hpp|mm|ts|js|rs|go|sh)\b",
    re.I,
)
_WRITE_RE = re.compile(r"(?:cat\s*>|cat\s*>>|write_text|json\.dump|<<['\"]?EOF)", re.I)


def _extract_tool_events(trace_path: Path | None) -> list[dict[str, Any]]:
    """Extract ordered tool/command events `(cmd, out_len, exit_code)` from any supported JSONL log."""
    if trace_path is None or not trace_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    pending_claude: dict[str, str] = {}

    for raw_line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        # 1. codex exec --json (`item.type == "command_execution"`)
        it = obj.get("item")
        if isinstance(it, dict) and it.get("type") == "command_execution" and it.get("status") in ("completed", "failed"):
            cmd = str(it.get("command") or "")
            out = str(it.get("aggregated_output") or "")
            ec = it.get("exit_code")
            events.append({"cmd": cmd, "out_bytes": len(out), "exit_code": ec})
            continue

        # 2. antigravity transcript (`type == "GENERIC"` paired with prior tool_calls)
        if obj.get("type") == "GENERIC" and "content" in obj:
            out = str(obj.get("content") or "")
            ec = obj.get("exit_code")
            events.append({"cmd": str(obj.get("tool") or "tool"), "out_bytes": len(out), "exit_code": ec})
            continue

        # 3. claude / omp messages with tool_use + tool_result blocks
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_use":
                    tid = str(blk.get("id") or "")
                    name = str(blk.get("name") or "tool")
                    inp = blk.get("input")
                    cmd_s = str(inp.get("command") or inp.get("path") or inp) if isinstance(inp, dict) else str(inp or "")
                    pending_claude[tid] = f"{name}: {cmd_s}"
                elif btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    cmd_s = pending_claude.pop(tid, "tool_result")
                    rc = blk.get("content")
                    out_s = rc if isinstance(rc, str) else json.dumps(rc or "")
                    ec = 1 if blk.get("is_error") else 0
                    events.append({"cmd": cmd_s, "out_bytes": len(out_s), "exit_code": ec})
    return events


def _classify_event(cmd: str, exit_code: Any) -> str:
    if exit_code not in (0, None):
        return "failed_command"
    if "SKILL.md" in cmd or ".skill/" in cmd:
        return "skill_read"
    if _WRITE_RE.search(cmd) and not _JSON_DUMP_RE.search(cmd):
        return "file_write"
    if _JSON_DUMP_RE.search(cmd):
        return "raw_json_dump"
    if _SOURCE_READ_RE.search(cmd):
        return "repo_source_read"
    return "tool_exec"


def audit_session(
    trace_path: Path | None,
    *,
    usage: Mapping[str, Any] | None = None,
    label: str = "session",
) -> dict[str, Any]:
    """Compute single-session token-spend & context-amplification audit."""
    events = _extract_tool_events(trace_path)
    n_cmds = len(events)
    u = dict(usage or {})
    in_tok = u.get("input_tokens")
    unc_tok = u.get("uncached_input_tokens")
    cac_tok = u.get("cached_input_tokens")
    out_tok = u.get("output_tokens")
    cost_usd = u.get("cost_usd")

    in_per_cmd = round(float(in_tok) / n_cmds, 1) if (isinstance(in_tok, (int, float)) and n_cmds > 0) else None
    cached_pct = (
        round(100.0 * float(cac_tok) / float(in_tok), 1)
        if (isinstance(cac_tok, (int, float)) and isinstance(in_tok, (int, float)) and in_tok > 0)
        else None
    )

    cats: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "out_bytes": 0, "est_reread_tokens": 0.0})
    hotspots: list[dict[str, Any]] = []
    raw_out_bytes = 0
    first_5_out_bytes = 0
    errors = 0
    max_single_out = 0
    max_json_dump = 0

    for idx, ev in enumerate(events):
        cmd = ev["cmd"]
        ob = int(ev["out_bytes"])
        ec = ev["exit_code"]
        rem = max(1, n_cmds - idx)
        reread_tok = ((len(cmd) + ob) / 4.0) * rem
        cat = _classify_event(cmd, ec)

        raw_out_bytes += ob
        if idx < 5:
            first_5_out_bytes += ob
        if ec not in (0, None):
            errors += 1
        if ob > max_single_out and rem >= 3:
            max_single_out = ob
        if cat == "raw_json_dump" and ob > max_json_dump:
            max_json_dump = ob

        c = cats[cat]
        c["calls"] += 1
        c["out_bytes"] += ob
        c["est_reread_tokens"] += reread_tok
        hotspots.append(
            {
                "step": idx + 1,
                "remaining_turns": rem,
                "category": cat,
                "out_bytes": ob,
                "exit_code": ec,
                "est_reread_tokens": round(reread_tok),
                "cmd": cmd.replace("\n", " ")[:140],
            }
        )

    tot_reread = sum(c["est_reread_tokens"] for c in cats.values()) or 0.0
    categories_out: dict[str, dict[str, Any]] = {}
    for k, v in sorted(cats.items(), key=lambda kv: kv[1]["est_reread_tokens"], reverse=True):
        categories_out[k] = {
            "calls": v["calls"],
            "out_bytes": v["out_bytes"],
            "est_reread_tokens": round(v["est_reread_tokens"]),
            "share_pct": round(100.0 * v["est_reread_tokens"] / tot_reread, 1) if tot_reread > 0 else 0.0,
        }

    first_5_pct = round(100.0 * first_5_out_bytes / raw_out_bytes, 1) if raw_out_bytes > 0 else None
    err_rate_pct = round(100.0 * errors / n_cmds, 1) if n_cmds > 0 else None

    flags: list[dict[str, str]] = []
    if first_5_pct is not None and first_5_pct >= 45.0 and raw_out_bytes >= 30_000:
        flags.append(
            {
                "flag": "EARLY_CONTEXT_BLOAT",
                "metric": f"{first_5_pct:.1f}% of {raw_out_bytes/1024:.1f} KB stdout entered in first 5 cmds",
                "fix": "Replace early raw dumps with a compact 1-command auditor/summary CLI so early context stays < 3 KB.",
            }
        )
    if max_json_dump >= 8_000:
        flags.append(
            {
                "flag": "RAW_JSON_DUMP",
                "metric": f"largest raw JSON stdout={max_json_dump/1024:.1f} KB",
                "fix": "Add --out <file> (writing JSON to /tmp) and print only compact summary tables; forbid `cat *.json` in SKILL.md.",
            }
        )
    src_cat = categories_out.get("repo_source_read")
    if src_cat and (src_cat["share_pct"] >= 15.0 or src_cat["out_bytes"] >= 15_000):
        flags.append(
            {
                "flag": "EXCESSIVE_SOURCE_READ",
                "metric": f"repo_source_read={src_cat['out_bytes']/1024:.1f} KB ({src_cat['share_pct']:.1f}% of re-read tokens)",
                "fix": "Add --print-schema / compact CLI discovery flags and exact examples in SKILL.md so student stops reading scripts/drivers.",
            }
        )
    if (errors >= 3) or (err_rate_pct is not None and err_rate_pct >= 15.0 and errors >= 2):
        flags.append(
            {
                "flag": "HIGH_ERROR_RATE",
                "metric": f"{errors}/{n_cmds} failed commands ({err_rate_pct:.1f}%)",
                "fix": "Fix recurring CLI flag/schema mismatches in the script or SKILL.md before scaling to -k 3.",
            }
        )
    if max_single_out >= 12_000:
        flags.append(
            {
                "flag": "LARGE_SINGLE_OUTPUT",
                "metric": f"single early tool output={max_single_out/1024:.1f} KB",
                "fix": "Redirect verbose stdout to /tmp/*.log or add a compact summary mode to the invoked script.",
            }
        )
    if in_per_cmd is not None and in_per_cmd >= 35_000:
        flags.append(
            {
                "flag": "HIGH_CONTEXT_PER_CMD",
                "metric": f"{in_per_cmd:,.0f} input tokens/cmd",
                "fix": "Trim early stdout bloat and batch independent read/check commands to cut quadratic cached-input cost.",
            }
        )

    hotspots.sort(key=lambda h: h["est_reread_tokens"], reverse=True)
    return {
        "schema": "token_audit_v1",
        "label": label,
        "commands": n_cmds,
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
        "categories": categories_out,
        "top_hotspots": hotspots[:5],
        "flags": flags,
    }


def format_audit_one_liner(audit: Mapping[str, Any]) -> str:
    ipc = audit.get("input_tokens_per_cmd")
    ipc_s = f"{ipc:,.0f}" if isinstance(ipc, (int, float)) else "n/a"
    f5 = audit.get("first_5_output_pct")
    f5_s = f"{f5:.0f}%" if isinstance(f5, (int, float)) else "n/a"
    fl = ",".join(f["flag"] for f in (audit.get("flags") or [])) or "CLEAN"
    return f"in/cmd={ipc_s} first5={f5_s} flags=[{fl}]"


def render_audit_markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        f"## Token & Context-Amplification Audit: `{audit.get('label')}`",
        f"- **Commands:** `{audit.get('commands')}` (`errors={audit.get('errors')}`, `err_rate={audit.get('error_rate_pct')}%`) | "
        f"**Raw stdout:** `{(audit.get('raw_output_bytes') or 0)/1024:.1f} KB` (`first 5 cmds={audit.get('first_5_output_pct')}%`)",
        f"- **Tokens:** `in={audit.get('input_tokens')}` (`cached={audit.get('cached_share_pct')}%`), "
        f"`in/cmd={audit.get('input_tokens_per_cmd')}`, `out={audit.get('output_tokens')}`, `cost=${audit.get('cost_usd')}`",
    ]
    flags = audit.get("flags") or []
    if flags:
        lines.append("")
        lines.append("### Actionable Waste Flags")
        for f in flags:
            lines.append(f"- **`{f['flag']}`** ({f['metric']}): {f['fix']}")
    else:
        lines.append("- **Waste Flags:** `CLEAN` (no context bloat or high error rate detected)")

    cats = audit.get("categories") or {}
    if cats:
        lines.append("")
        lines.append("### Re-Read Token Share by Category")
        lines.append("| Category | Calls | Raw Out (KB) | Est. Re-Read Tok | Share |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for k, v in cats.items():
            lines.append(f"| `{k}` | {v['calls']} | {v['out_bytes']/1024:.1f} | {v['est_reread_tokens']:,} | {v['share_pct']:.1f}% |")

    hotspots = audit.get("top_hotspots") or []
    if hotspots:
        lines.append("")
        lines.append("### Top 5 Most Expensive Single Tool Calls")
        for h in hotspots:
            lines.append(
                f"- step {h['step']} (`{h['category']}`, `{h['out_bytes']:,} B × {h['remaining_turns']} rem turns ≈ "
                f"**{h['est_reread_tokens']:,} tok**`, ec=`{h['exit_code']}`): `{h['cmd']}`"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    if len(argv or sys.argv[1:]) < 1:
        print("Usage: token_audit.py <session.jsonl> [usage.json]", file=sys.stderr)
        return 2
    args = argv or sys.argv[1:]
    trace = Path(args[0])
    usage = json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) > 1 and Path(args[1]).is_file() else {}
    rep = audit_session(trace, usage=usage, label=trace.parent.parent.name)
    print(render_audit_markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
