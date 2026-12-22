#!/usr/bin/env python3
"""Harness-aware token & cost accounting adapters for skill-distill.

Supported harness adapters:
  - claude        Claude Code JSONL transcripts
  - codex         Codex rollout JSONL (~/.codex/sessions/...) + codex-exec JSONL
  - antigravity   Antigravity transcript.jsonl
  - command-code  Command Code / omp / pi JSONL session logs

Honest telemetry invariant:
  Any unmeasured field (e.g. reasoning tokens not split by the harness, or USD
  cost when on a quota plan / unpriced model) is emitted as None, never 0.0.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any


# Transparent default API pricing ($ per 1M tokens).
# Override or extend via SKILL_DISTILL_PRICING_JSON or --pricing <file.json>.
DEFAULT_RATES_PER_M: dict[str, dict[str, float]] = {
    # Model-specific API rates
    "claude-opus-4": {"input": 15.0, "cached": 1.50, "cache_write": 18.75, "output": 75.0},
    "claude-sonnet-4": {"input": 3.0, "cached": 0.30, "cache_write": 3.75, "output": 15.0},
    "claude-haiku-3.5": {"input": 0.80, "cached": 0.08, "cache_write": 1.00, "output": 4.0},
    "deepseek-v4": {"input": 0.27, "cached": 0.027, "cache_write": 0.27, "output": 1.10},
    "deepseek": {"input": 0.27, "cached": 0.027, "cache_write": 0.27, "output": 1.10},
    "gpt-6": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "gpt-5": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "gemini-4": {"input": 2.50, "cached": 0.25, "cache_write": 2.50, "output": 10.00},
    "gemini-2.5": {"input": 1.25, "cached": 0.31, "cache_write": 1.25, "output": 10.00},
    # Harness-level API defaults (used when model prefix isn't matched above)
    "codex": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "codex-exec": {"input": 2.00, "cached": 0.50, "cache_write": 2.00, "output": 8.00},
    "claude": {"input": 3.00, "cached": 0.30, "cache_write": 3.75, "output": 15.0},
    "antigravity": {"input": 2.50, "cached": 0.25, "cache_write": 2.50, "output": 10.00},
    "command-code": {"input": 2.00, "cached": 0.20, "cache_write": 2.00, "output": 8.00},
    "opencode": {"input": 2.00, "cached": 0.20, "cache_write": 2.00, "output": 8.00},
}


def _load_rates(pricing_path: str | None = None) -> dict[str, dict[str, float]]:
    rates = dict(DEFAULT_RATES_PER_M)
    p = pricing_path or os.environ.get("SKILL_DISTILL_PRICING_JSON")
    if p and Path(p).is_file():
        extra = json.loads(Path(p).read_text(encoding="utf-8"))
        if isinstance(extra, dict):
            rates.update(extra)
    return rates


def _match_rate(
    model: str,
    rates: dict[str, dict[str, float]],
    harness: str = "",
) -> tuple[str | None, dict[str, float] | None]:
    ml = (model or "").lower()
    if ml:
        for prefix, r in rates.items():
            if prefix.lower() in ml:
                return prefix, r
    hl = (harness or "").lower()
    if hl and hl in rates:
        return hl, rates[hl]
    return None, None


def _estimate_usd(
    model: str,
    uncached_in: int,
    cached_in: int,
    cache_write_in: int,
    out_tok: int,
    rates: dict[str, dict[str, float]],
    harness: str = "",
) -> tuple[float | None, str | None]:
    key, r = _match_rate(model, rates, harness=harness)
    if not r:
        return None, None
    usd = (
        uncached_in * r.get("input", 0.0)
        + cached_in * r.get("cached", 0.0)
        + cache_write_in * r.get("cache_write", r.get("input", 0.0))
        + out_tok * r.get("output", 0.0)
    ) / 1_000_000.0
    return round(usd, 6), f"api_pricing({key})"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return rows
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and (
                str(obj.get("schema_version") or "").startswith("ATIF") or isinstance(obj.get("steps"), list)
            ):
                return [obj]
        except json.JSONDecodeError:
            pass
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


_CC_EVENT_TYPES = {
    "run_start", "turn_start", "message_start", "model_request_start",
    "model_request_end", "message_end", "tool_queued", "tool_running",
    "tool_completed", "tool_failed", "tool_error", "turn_end", "run_end",
}


def detect_adapter(rows: list[dict[str, Any]]) -> str:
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
        if t in ("thread.started", "item.completed", "item.started", "turn.started", "turn.completed"):
            return "codex-exec"
        if t in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC") and "step_index" in o:
            return "antigravity"
        if t in ("user", "assistant") and "message" in o:
            return "claude"
        if t in ("text", "tool_use", "step_start", "step_finish") and isinstance(o.get("part"), dict):
            return "opencode"
        if t in ("session", "model_change", "message") and (
            "version" in o or isinstance(o.get("message"), dict)
        ):
            return "command-code"
    return "unknown"


def _parse_claude(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    uncached = cached = cache_write = out_tok = turns = 0
    reasoning: int | None = None
    explicit_cost: float | None = None
    models: list[str] = []
    for o in rows:
        if "costUSD" in o and o["costUSD"] is not None:
            explicit_cost = (explicit_cost or 0.0) + float(o["costUSD"])
        elif "total_cost_usd" in o and o["total_cost_usd"] is not None:
            explicit_cost = float(o["total_cost_usd"])
        m = o.get("message") or {}
        u = m.get("usage") or o.get("usage")
        if isinstance(u, dict) and o.get("type") == "assistant":
            turns += 1
            if m.get("model"):
                models.append(str(m["model"]))
            uncached += int(u.get("input_tokens") or 0)
            cached += int(u.get("cache_read_input_tokens") or 0)
            cache_write += int(u.get("cache_creation_input_tokens") or 0)
            out_tok += int(u.get("output_tokens") or 0)
            if "reasoning_tokens" in u and u["reasoning_tokens"] is not None:
                reasoning = (reasoning or 0) + int(u["reasoning_tokens"])
    total_in = uncached + cached + cache_write
    model = models[-1] if models else ""
    cost_usd, cost_basis = (
        (round(explicit_cost, 6), "harness_reported_usd")
        if explicit_cost is not None
        else _estimate_usd(model, uncached, cached, cache_write, out_tok, rates, harness="claude")
    )
    return {
        "adapter": "claude",
        "models": sorted(set(models)),
        "threads": 1,
        "turns": turns,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": cache_write,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def _parse_codex_rollout_file(path: Path) -> dict[str, Any]:
    cwd = ""
    model = ""
    last_tot: dict[str, Any] | None = None
    first_rl: dict[str, Any] | None = None
    last_rl: dict[str, Any] | None = None
    plan_type: str | None = None
    turns = 0
    for o in _read_jsonl(path):
        t = o.get("type")
        pl = o.get("payload") or {}
        if t == "session_meta":
            cwd = str(pl.get("cwd") or "")
        elif t == "turn_context":
            turns += 1
            if not model and pl.get("model"):
                model = str(pl["model"])
        elif t == "event_msg" and pl.get("type") == "token_count":
            info = pl.get("info") or {}
            tot = info.get("total_token_usage")
            if isinstance(tot, dict):
                last_tot = tot
            rl = pl.get("rate_limits")
            if isinstance(rl, dict):
                if rl.get("plan_type"):
                    plan_type = str(rl["plan_type"])
                if rl.get("primary"):
                    snap = {
                        "primary_pct": rl["primary"].get("used_percent"),
                        "secondary_pct": (rl.get("secondary") or {}).get("used_percent"),
                    }
                    if first_rl is None:
                        first_rl = snap
                    last_rl = snap
    return {
        "cwd": cwd,
        "model": model,
        "turns": turns,
        "usage": last_tot,
        "plan_type": plan_type,
        "first_rl": first_rl,
        "last_rl": last_rl,
    }


def _find_codex_rollouts_for_workspace(workspace: Path | None) -> list[Path]:
    if workspace is None:
        return []
    ws_real = os.path.realpath(str(workspace))
    root = Path.home() / ".codex" / "sessions"
    if not root.is_dir():
        return []
    matched: list[Path] = []
    for p_str in sorted(glob.glob(str(root / "*" / "*" / "*" / "rollout-*.jsonl"))):
        p = Path(p_str)
        try:
            with p.open("r", encoding="utf-8", errors="replace") as f:
                first = f.readline()
            o = json.loads(first)
            cwd = (o.get("payload") or {}).get("cwd") or ""
            if cwd and os.path.realpath(cwd) == ws_real:
                matched.append(p)
        except Exception:
            continue
    return matched


def _parse_codex(
    rows: list[dict[str, Any]],
    rates: dict[str, dict[str, float]],
    *,
    source_path: Path | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    # Prefer full rollout files (coordinator + subagents) when available for workspace
    rollout_files = _find_codex_rollouts_for_workspace(workspace)
    if not rollout_files and source_path and detect_adapter(rows) == "codex":
        rollout_files = [source_path]

    if rollout_files:
        total_in = cached = out_tok = reasoning = turns = 0
        models: list[str] = []
        plan_type: str | None = None
        p_min = s_min = None
        p_max = s_max = None
        for rf in rollout_files:
            info = _parse_codex_rollout_file(rf)
            if info["model"]:
                models.append(info["model"])
            if info["plan_type"]:
                plan_type = info["plan_type"]
            turns += info["turns"]
            u = info["usage"]
            if isinstance(u, dict):
                total_in += int(u.get("input_tokens") or 0)
                cached += int(u.get("cached_input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
                reasoning += int(u.get("reasoning_output_tokens") or 0)
            for snap in (info["first_rl"], info["last_rl"]):
                if not snap:
                    continue
                pp, sp = snap.get("primary_pct"), snap.get("secondary_pct")
                if pp is not None:
                    p_min = pp if p_min is None else min(p_min, pp)
                    p_max = pp if p_max is None else max(p_max, pp)
                if sp is not None:
                    s_min = sp if s_min is None else min(s_min, sp)
                    s_max = sp if s_max is None else max(s_max, sp)
        uncached = max(0, total_in - cached)
        model = models[0] if models else ""
        cost_usd, cost_basis = _estimate_usd(model, uncached, cached, 0, out_tok, rates, harness="codex")
        quota = None
        if p_min is not None and p_max is not None:
            quota = {
                "plan_type": plan_type,
                "primary_5h_delta_pct": round(p_max - p_min, 2),
                "primary_5h_end_pct": p_max,
                "secondary_weekly_delta_pct": round(s_max - s_min, 2) if (s_min is not None and s_max is not None) else None,
                "secondary_weekly_end_pct": s_max,
            }
        return {
            "adapter": "codex",
            "models": sorted(set(models)),
            "threads": len(rollout_files),
            "turns": turns,
            "input_tokens": total_in,
            "uncached_input_tokens": uncached,
            "cached_input_tokens": cached,
            "cache_write_input_tokens": 0,
            "output_tokens": out_tok,
            "reasoning_tokens": reasoning,
            "cost_usd": cost_usd,
            "cost_basis": cost_basis or (f"codex_{plan_type}_quota" if plan_type else "unavailable"),
            "quota": quota,
        }

    # Fallback: codex exec --json stdout (top-level coordinator only)
    total_in = cached = cache_write = out_tok = reasoning = turns = 0
    for o in rows:
        u = o.get("usage")
        if isinstance(u, dict):
            turns += 1
            total_in += int(u.get("input_tokens") or 0)
            cached += int(u.get("cached_input_tokens") or 0)
            cache_write += int(u.get("cache_write_input_tokens") or 0)
            out_tok += int(u.get("output_tokens") or 0)
            reasoning += int(u.get("reasoning_output_tokens") or 0)
    uncached = max(0, total_in - cached)
    cost_usd, cost_basis = (
        _estimate_usd("", uncached, cached, cache_write, out_tok, rates, harness="codex-exec")
        if turns
        else (None, None)
    )
    return {
        "adapter": "codex-exec",
        "models": [],
        "threads": 1 if turns else 0,
        "turns": turns,
        "input_tokens": total_in if turns else None,
        "uncached_input_tokens": uncached if turns else None,
        "cached_input_tokens": cached if turns else None,
        "cache_write_input_tokens": cache_write if turns else None,
        "output_tokens": out_tok if turns else None,
        "reasoning_tokens": reasoning if turns else None,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable (codex-exec coordinator only; no rollout matched)",
        "quota": None,
    }


def _parse_antigravity(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    uncached = cached = out_tok = turns = 0
    reasoning: int | None = None
    models: list[str] = []
    for o in rows:
        if o.get("type") != "PLANNER_RESPONSE":
            continue
        turns += 1
        if o.get("model"):
            models.append(str(o["model"]))
        uncached += int(o.get("input_tokens") or 0)
        cached += int(o.get("cache_read_tokens") or 0)
        out_tok += int(o.get("output_tokens") or 0)
        if o.get("reasoning_tokens") is not None or o.get("thinking_tokens") is not None:
            reasoning = (reasoning or 0) + int(o.get("reasoning_tokens") or o.get("thinking_tokens") or 0)
    total_in = uncached + cached
    model = models[-1] if models else ""
    cost_usd, cost_basis = _estimate_usd(model, uncached, cached, 0, out_tok, rates, harness="antigravity")
    return {
        "adapter": "antigravity",
        "models": sorted(set(models)),
        "threads": 1,
        "turns": turns,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": 0,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def _parse_command_code_ndjson(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    models: list[str] = []
    agg_usage: dict[str, Any] | None = None
    req_usages: list[dict[str, Any]] = []
    turn_usages: list[dict[str, Any]] = []
    run_turn_count: int | None = None
    explicit_cost: float | None = None
    tool_calls_queued = 0
    tool_calls_msg_end = 0

    for o in rows:
        t = o.get("type")
        if t == "event" and isinstance(o.get("event"), dict):
            ev = o["event"]
            et = ev.get("type")
            if ev.get("model"):
                models.append(str(ev["model"]))
            if et == "tool_queued":
                tool_calls_queued += 1
            elif et == "message_end":
                for blk in ev.get("content") or []:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        tool_calls_msg_end += 1
            if et == "model_request_end" and isinstance(ev.get("usage"), dict):
                req_usages.append(ev["usage"])
            elif et == "turn_end" and isinstance(ev.get("usage"), dict):
                turn_usages.append(ev["usage"])
            elif et == "run_end" and isinstance(ev.get("result"), dict):
                res = ev["result"]
                if res.get("turnCount") is not None:
                    run_turn_count = int(res["turnCount"])
                if isinstance(res.get("usage"), dict):
                    agg_usage = res["usage"]
                for ck in ("costUsd", "cost_usd", "total_cost_usd"):
                    if res.get(ck) is not None:
                        explicit_cost = float(res[ck])
        elif t == "result":
            if o.get("model"):
                models.append(str(o["model"]))
            if isinstance(o.get("usage"), dict):
                agg_usage = o["usage"]
            for ck in ("costUsd", "cost_usd", "total_cost_usd"):
                if o.get(ck) is not None:
                    explicit_cost = float(o[ck])

    def _u_int(u: dict[str, Any], *keys: str) -> int:
        for k in keys:
            if u.get(k) is not None:
                return int(u[k])
        return 0

    def _u_opt_int(u: dict[str, Any], *keys: str) -> int | None:
        for k in keys:
            if u.get(k) is not None:
                return int(u[k])
        return None

    turns = len(req_usages) or len(turn_usages) or (run_turn_count or (1 if agg_usage is not None else 0))
    total_in: int | None = None
    cached: int | None = None
    cache_write: int | None = None
    out_tok: int | None = None
    reasoning: int | None = None

    if agg_usage is not None:
        total_in = _u_int(agg_usage, "inputTokens", "input_tokens", "input")
        cached = _u_int(agg_usage, "cacheReadTokens", "cache_read_input_tokens", "cached_input_tokens", "cacheRead")
        cache_write = _u_int(agg_usage, "cacheWriteTokens", "cache_creation_input_tokens", "cacheWrite")
        out_tok = _u_int(agg_usage, "outputTokens", "output_tokens", "output")
        reasoning = _u_opt_int(agg_usage, "reasoningTokens", "reasoning_tokens", "reasoning")
    elif req_usages or turn_usages:
        src = req_usages or turn_usages
        total_in = sum(_u_int(u, "inputTokens", "input_tokens", "input") for u in src)
        cached = sum(_u_int(u, "cacheReadTokens", "cache_read_input_tokens", "cached_input_tokens", "cacheRead") for u in src)
        cache_write = sum(_u_int(u, "cacheWriteTokens", "cache_creation_input_tokens", "cacheWrite") for u in src)
        out_tok = sum(_u_int(u, "outputTokens", "output_tokens", "output") for u in src)
        for u in src:
            rv = _u_opt_int(u, "reasoningTokens", "reasoning_tokens", "reasoning")
            if rv is not None:
                reasoning = (reasoning or 0) + rv

    # In Command Code usage, inputTokens is total input (including cacheReadTokens and cacheWriteTokens).
    uncached = max(0, total_in - (cached or 0) - (cache_write or 0)) if total_in is not None else None
    model = models[-1] if models else ""
    if explicit_cost is not None:
        cost_usd, cost_basis = round(explicit_cost, 6), "harness_reported_usd"
    elif total_in is not None or out_tok is not None:
        cost_usd, cost_basis = _estimate_usd(
            model, int(uncached or 0), int(cached or 0), int(cache_write or 0), int(out_tok or 0), rates, harness="command-code"
        )
    else:
        cost_usd, cost_basis = None, None
    tool_calls = tool_calls_queued or tool_calls_msg_end
    return {
        "adapter": "command-code",
        "models": sorted(set(models)),
        "threads": 1 if turns else 0,
        "turns": turns,
        "tool_calls": tool_calls,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": cache_write,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def _parse_command_code(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    if any(
        (o.get("type") == "event" and isinstance(o.get("event"), dict) and o["event"].get("type") in _CC_EVENT_TYPES)
        or (o.get("type") == "result" and "sessionId" in o)
        for o in rows[:50]
    ):
        return _parse_command_code_ndjson(rows, rates)
    uncached = cached = cache_write = out_tok = turns = 0
    reasoning: int | None = None
    explicit_cost: float | None = None
    models: list[str] = []
    for o in rows:
        if o.get("type") == "model_change" and o.get("modelId"):
            models.append(str(o["modelId"]))
        m = o.get("message") if isinstance(o.get("message"), dict) else o
        u = m.get("usage")
        if isinstance(u, dict):
            turns += 1
            if m.get("model"):
                models.append(str(m["model"]))
            uncached += int(u.get("input") or u.get("input_tokens") or 0)
            cached += int(u.get("cacheRead") or u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
            cache_write += int(u.get("cacheWrite") or u.get("cache_creation_input_tokens") or 0)
            out_tok += int(u.get("output") or u.get("output_tokens") or 0)
            r_val = u.get("reasoning") if u.get("reasoning") is not None else u.get("reasoning_tokens")
            if r_val is not None:
                reasoning = (reasoning or 0) + int(r_val)
            c = u.get("cost")
            if isinstance(c, dict) and c.get("total") is not None:
                explicit_cost = (explicit_cost or 0.0) + float(c["total"])
            elif isinstance(c, (int, float)):
                explicit_cost = (explicit_cost or 0.0) + float(c)
            elif u.get("cost_usd") is not None:
                explicit_cost = (explicit_cost or 0.0) + float(u["cost_usd"])
    total_in = uncached + cached + cache_write
    model = models[-1] if models else ""
    cost_usd, cost_basis = (
        (round(explicit_cost, 6), "harness_reported_usd")
        if explicit_cost is not None
        else _estimate_usd(model, uncached, cached, cache_write, out_tok, rates, harness="command-code")
    )
    return {
        "adapter": "command-code",
        "models": sorted(set(models)),
        "threads": 1,
        "turns": turns,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": cache_write,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def _parse_atif(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    doc = rows[0] if rows else {}
    agent_info = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
    harness = str(agent_info.get("name") or "atif")
    model = str(agent_info.get("model_name") or "")
    models = [model] if model else []
    fm = doc.get("final_metrics") if isinstance(doc.get("final_metrics"), dict) else {}
    steps = doc.get("steps") if isinstance(doc.get("steps"), list) else []
    turns = sum(1 for s in steps if isinstance(s, dict) and s.get("source") == "agent")

    total_in: int | None = fm.get("total_prompt_tokens")
    cached: int | None = fm.get("total_cached_tokens")
    out_tok: int | None = fm.get("total_completion_tokens")
    reasoning: int | None = fm.get("total_reasoning_tokens")
    explicit_cost: float | None = fm.get("total_cost_usd")

    if total_in is None and out_tok is None:
        s_in = s_cac = s_out = 0
        s_reas: int | None = None
        s_cost: float | None = None
        saw = False
        for st in steps:
            if not isinstance(st, dict):
                continue
            if st.get("model_name"):
                models.append(str(st["model_name"]))
            m = st.get("metrics")
            if isinstance(m, dict):
                if any(m.get(k) is not None for k in ("prompt_tokens", "completion_tokens", "cached_tokens")):
                    saw = True
                    s_in += int(m.get("prompt_tokens") or 0)
                    s_cac += int(m.get("cached_tokens") or 0)
                    s_out += int(m.get("completion_tokens") or 0)
                if m.get("reasoning_tokens") is not None:
                    s_reas = (s_reas or 0) + int(m["reasoning_tokens"])
                if m.get("cost_usd") is not None:
                    s_cost = (s_cost or 0.0) + float(m["cost_usd"])
        if saw:
            total_in, cached, out_tok, reasoning = s_in, s_cac, s_out, s_reas
            if explicit_cost is None:
                explicit_cost = s_cost

    uncached = max(0, int(total_in) - int(cached or 0)) if total_in is not None else None
    model_last = models[-1] if models else ""
    if explicit_cost is not None:
        cost_usd, cost_basis = round(float(explicit_cost), 6), "harness_reported_usd"
    elif total_in is not None or out_tok is not None:
        cost_usd, cost_basis = _estimate_usd(
            model_last, int(uncached or 0), int(cached or 0), 0, int(out_tok or 0), rates, harness=harness
        )
    else:
        cost_usd, cost_basis = None, None
    return {
        "adapter": f"atif({harness})" if harness != "atif" else "atif",
        "models": sorted(set(m for m in models if m)),
        "threads": 1,
        "turns": turns,
        "input_tokens": int(total_in) if total_in is not None else None,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": int(cached) if cached is not None else None,
        "cache_write_input_tokens": 0 if total_in is not None else None,
        "output_tokens": int(out_tok) if out_tok is not None else None,
        "reasoning_tokens": int(reasoning) if reasoning is not None else None,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def _parse_opencode(rows: list[dict[str, Any]], rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    uncached = cached = cache_write = out_tok = turns = 0
    reasoning: int | None = None
    explicit_cost: float | None = None
    models: list[str] = []
    saw = False
    for o in rows:
        part = o.get("part") if isinstance(o.get("part"), dict) else {}
        if part.get("model"):
            models.append(str(part["model"]))
        toks = part.get("tokens")
        if isinstance(toks, dict):
            saw = True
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
    total_in = uncached + cached + cache_write if saw else None
    model = models[-1] if models else ""
    if explicit_cost is not None:
        cost_usd, cost_basis = round(explicit_cost, 6), "harness_reported_usd"
    elif saw:
        cost_usd, cost_basis = _estimate_usd(model, uncached, cached, cache_write, out_tok, rates, harness="opencode")
    else:
        cost_usd, cost_basis = None, None
    return {
        "adapter": "opencode",
        "models": sorted(set(models)),
        "threads": 1 if saw else 0,
        "turns": turns,
        "input_tokens": total_in,
        "uncached_input_tokens": uncached if saw else None,
        "cached_input_tokens": cached if saw else None,
        "cache_write_input_tokens": cache_write if saw else None,
        "output_tokens": out_tok if saw else None,
        "reasoning_tokens": reasoning,
        "cost_usd": cost_usd,
        "cost_basis": cost_basis or "unavailable",
        "quota": None,
    }


def summarize_usage(
    log_path: Path | None,
    *,
    adapter: str | None = None,
    workspace: Path | None = None,
    pricing_path: str | None = None,
) -> dict[str, Any]:
    rates = _load_rates(pricing_path)
    rows = _read_jsonl(log_path) if (log_path and log_path.is_file()) else []
    detected = detect_adapter(rows) if rows else "unknown"
    kind = "atif" if detected == "atif" else (adapter or detected)
    if kind == "atif":
        res = _parse_atif(rows, rates)
    elif kind in ("codex", "codex-exec"):
        res = _parse_codex(rows, rates, source_path=log_path, workspace=workspace)
    elif kind == "claude":
        res = _parse_claude(rows, rates)
    elif kind == "antigravity":
        res = _parse_antigravity(rows, rates)
    elif kind == "opencode":
        res = _parse_opencode(rows, rates)
    elif kind in ("command-code", "command_code", "omp", "pi"):
        res = _parse_command_code(rows, rates)
    else:
        res = {
            "adapter": kind,
            "models": [],
            "threads": 0,
            "turns": 0,
            "input_tokens": None,
            "uncached_input_tokens": None,
            "cached_input_tokens": None,
            "cache_write_input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "cost_usd": None,
            "cost_basis": "unsupported_harness",
            "quota": None,
        }
    models = res.get("models") or []
    model_key = models[-1] if models else ""
    rate_key, matched_rate = _match_rate(model_key, rates, harness=str(res.get("adapter") or kind))
    if matched_rate:
        res["pricing"] = {
            "rate_key": rate_key,
            "input_per_mtok": matched_rate.get("input"),
            "cached_input_per_mtok": matched_rate.get("cached"),
            "cache_write_per_mtok": matched_rate.get("cache_write", matched_rate.get("input")),
            "output_per_mtok": matched_rate.get("output"),
        }
    return res


def format_cost_cell(u: dict[str, Any] | None) -> str:
    if not u:
        return "n/a"
    if u.get("cost_usd") is not None:
        return f"${float(u['cost_usd']):.4f}"
    q = u.get("quota")
    if isinstance(q, dict) and q.get("primary_5h_delta_pct") is not None:
        s = f"+{q['primary_5h_delta_pct']:.1f}% 5h"
        if q.get("secondary_weekly_delta_pct") is not None:
            s += f" / +{q['secondary_weekly_delta_pct']:.1f}% wk"
        return s
    return "n/a"


def _fmt_int(v: Any) -> str:
    return "n/a" if v is None else f"{int(v):,}"


def render_usage_markdown(entries: list[tuple[str, dict[str, Any] | None]]) -> str:
    lines = [
        "| Session | Harness / Model | Input | Uncached | Cached | Output | Reasoning | Cost / Quota |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    tot_in = tot_unc = tot_cac = tot_out = 0
    tot_reas: int | None = None
    tot_usd: float | None = None
    for label, u in entries:
        if not u:
            lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        hm = u.get("adapter") or "n/a"
        if u.get("models"):
            hm += f" ({', '.join(u['models'])})"
        lines.append(
            f"| {label} | {hm} | {_fmt_int(u.get('input_tokens'))} | {_fmt_int(u.get('uncached_input_tokens'))} | "
            f"{_fmt_int(u.get('cached_input_tokens'))} | {_fmt_int(u.get('output_tokens'))} | "
            f"{_fmt_int(u.get('reasoning_tokens'))} | {format_cost_cell(u)} |"
        )
        if u.get("input_tokens") is not None:
            tot_in += int(u["input_tokens"])
        if u.get("uncached_input_tokens") is not None:
            tot_unc += int(u["uncached_input_tokens"])
        if u.get("cached_input_tokens") is not None:
            tot_cac += int(u["cached_input_tokens"])
        if u.get("output_tokens") is not None:
            tot_out += int(u["output_tokens"])
        if u.get("reasoning_tokens") is not None:
            tot_reas = (tot_reas or 0) + int(u["reasoning_tokens"])
        if u.get("cost_usd") is not None:
            tot_usd = (tot_usd or 0.0) + float(u["cost_usd"])
    tot_cost = f"${tot_usd:.4f}" if tot_usd is not None else "n/a"
    lines.append(
        f"| **Total** | — | **{_fmt_int(tot_in)}** | **{_fmt_int(tot_unc)}** | **{_fmt_int(tot_cac)}** | "
        f"**{_fmt_int(tot_out)}** | **{_fmt_int(tot_reas)}** | **{tot_cost}** |"
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path, help="Session JSONL log path")
    ap.add_argument("--adapter", choices=["claude", "codex", "codex-exec", "antigravity", "command-code", "omp", "opencode", "atif"])
    ap.add_argument("--workspace", type=Path, default=None, help="Trial workspace (used by codex adapter to aggregate subagent rollouts)")
    ap.add_argument("--pricing", default=None, help="Optional JSON file with per-1M token rates")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    u = summarize_usage(a.log, adapter=a.adapter, workspace=a.workspace, pricing_path=a.pricing)
    if a.json:
        print(json.dumps(u, indent=2))
    else:
        print(render_usage_markdown([(a.log.name, u)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
