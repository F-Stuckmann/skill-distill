#!/usr/bin/env python3
"""Deterministic verification, budget-gate, statistical reliability, A/B lift, and Pareto helpers for skill-distill.

Covers:
  - Structured verifier output parsing (`results.json`, Harbor `ctrf.json`, `reward.txt`)
  - Efficiency budget gates (`max_tokens`, `max_cost_usd`, `max_wall_s`)
  - Statistical reliability (`pass@1`, `pass@k`, `pass^k`, score mean/stdev, p50/p95 tokens/cost/wall)
  - Baseline (`--arm baseline` / `--no-skill`) vs. Candidate A/B lift tables
  - Cross-model matrix & Cost-Quality Pareto frontier analysis
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
import statistics
from pathlib import Path
from typing import Any


def parse_wall_seconds(trial_dir: Path) -> float | None:
    """Compute wall-clock duration in seconds from `started_at` and `ended_at` ISO timestamps."""
    s_path = trial_dir / "started_at"
    e_path = trial_dir / "ended_at"
    if not (s_path.is_file() and e_path.is_file()):
        return None
    try:
        t0 = dt.datetime.fromisoformat(s_path.read_text(encoding="utf-8").strip())
        t1 = dt.datetime.fromisoformat(e_path.read_text(encoding="utf-8").strip())
        return round(max(0.0, (t1 - t0).total_seconds()), 2)
    except Exception:
        return None


def parse_resource_wait_seconds(trial_dir: Path) -> float:
    """Sum exclusive-resource queue wait + handoff cooldown seconds logged for a trial."""
    total = 0.0
    for rel in (
        "work/resource_wait.jsonl",
        "work/gpu_lock_wait.jsonl",
        "tmp/resource_wait.jsonl",
        "tmp/gpu_lock_wait.jsonl",
    ):
        p = trial_dir / rel
        if not p.is_file():
            continue
        try:
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict):
                    ov = rec.get("total_overhead_s")
                    if ov is None:
                        ov = float(rec.get("wait_s") or 0.0) + float(rec.get("handoff_cooldown_s") or 0.0)
                    total += max(0.0, float(ov))
        except Exception:
            continue
    return round(total, 2)


# Backward-compatible alias
parse_gpu_lock_wait_seconds = parse_resource_wait_seconds


def parse_verifier_outputs(evidence_dir: Path, checks_exit: int | None = None) -> dict[str, Any]:
    """Parse optional structured verifier files (`results.json`, `ctrf.json`, `reward.txt`) in `evidence_dir`."""
    res_p = evidence_dir / "results.json"
    ctrf_p = evidence_dir / "ctrf.json"
    rew_p = evidence_dir / "reward.txt"

    criteria: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    reward: float | None = None
    source = "exit_code"

    if res_p.is_file():
        try:
            raw = json.loads(res_p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                source = "results.json"
                if raw.get("reward") is not None:
                    reward = float(raw["reward"])
                if isinstance(raw.get("metrics"), dict):
                    metrics.update(raw["metrics"])
                for idx, c in enumerate(raw.get("criteria") or [], start=1):
                    if isinstance(c, dict):
                        criteria.append(
                            {
                                "id": str(c.get("id") or f"c{idx}"),
                                "name": str(c.get("name") or c.get("id") or f"criterion_{idx}"),
                                "passed": bool(c.get("passed")),
                                "score": float(c["score"]) if c.get("score") is not None else (1.0 if c.get("passed") else 0.0),
                                "detail": str(c.get("detail") or ""),
                            }
                        )
        except Exception:
            pass

    if not criteria and ctrf_p.is_file():
        try:
            raw = json.loads(ctrf_p.read_text(encoding="utf-8"))
            tests = ((raw.get("results") or {}).get("tests") or []) if isinstance(raw, dict) else []
            if tests:
                source = "ctrf.json"
                for idx, t in enumerate(tests, start=1):
                    if isinstance(t, dict):
                        passed = str(t.get("status") or "").lower() == "passed"
                        criteria.append(
                            {
                                "id": f"t{idx}",
                                "name": str(t.get("name") or f"test_{idx}"),
                                "passed": passed,
                                "score": 1.0 if passed else 0.0,
                                "detail": str(t.get("message") or ""),
                            }
                        )
        except Exception:
            pass

    if reward is None and rew_p.is_file():
        try:
            reward = float(rew_p.read_text(encoding="utf-8").strip().splitlines()[0])
            if source == "exit_code":
                source = "reward.txt"
        except Exception:
            pass

    if reward is None:
        if criteria:
            reward = round(sum(1 for c in criteria if c["passed"]) / len(criteria), 4)
        elif checks_exit is not None:
            reward = 1.0 if checks_exit == 0 else 0.0

    passed_count = sum(1 for c in criteria if c["passed"]) if criteria else None
    total_count = len(criteria) if criteria else None
    return {
        "source": source,
        "reward": reward,
        "criteria_passed": passed_count,
        "criteria_total": total_count,
        "criteria": criteria,
        "metrics": metrics,
    }


def evaluate_budget(
    budgets: dict[str, Any] | None,
    *,
    usage: dict[str, Any] | None = None,
    wall_seconds: float | None = None,
) -> dict[str, Any]:
    """Evaluate efficiency budget gates (`max_tokens`, `max_cost_usd`, `max_wall_s`)."""
    b = budgets or {}
    max_tokens = b.get("max_tokens")
    max_cost_usd = b.get("max_cost_usd")
    max_wall_s = b.get("max_wall_s")

    if max_tokens is None and max_cost_usd is None and max_wall_s is None:
        return {"configured": False, "ok": True, "violations": []}

    violations: list[dict[str, Any]] = []
    u = usage or {}
    in_tok = u.get("input_tokens")
    out_tok = u.get("output_tokens")
    total_tok = (
        int(in_tok or 0) + int(out_tok or 0)
        if (in_tok is not None or out_tok is not None)
        else None
    )
    cost = u.get("cost_usd")

    if max_tokens is not None and total_tok is not None and total_tok > int(max_tokens):
        violations.append(
            {"metric": "tokens", "actual": total_tok, "limit": int(max_tokens), "message": f"tokens {total_tok:,} > max_tokens {int(max_tokens):,}"}
        )
    if max_cost_usd is not None and cost is not None and float(cost) > float(max_cost_usd):
        violations.append(
            {"metric": "cost_usd", "actual": round(float(cost), 6), "limit": float(max_cost_usd), "message": f"cost ${float(cost):.4f} > max_cost_usd ${float(max_cost_usd):.4f}"}
        )
    if max_wall_s is not None and wall_seconds is not None and float(wall_seconds) > float(max_wall_s):
        violations.append(
            {"metric": "wall_s", "actual": round(float(wall_seconds), 2), "limit": float(max_wall_s), "message": f"wall {float(wall_seconds):.1f}s > max_wall_s {float(max_wall_s):.1f}s"}
        )

    return {"configured": True, "ok": len(violations) == 0, "violations": violations}


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Unbiased empirical pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or k > n:
        return None
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)


def pass_pow_k(n: int, c: int, k: int) -> float | None:
    """Reliability metric pass^k = (c / n)^k (probability all k independent runs succeed)."""
    if n <= 0 or k <= 0:
        return None
    return round((c / n) ** k, 4)


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (0..100); returns None if values is empty."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 4)
    idx = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(xs[lo], 4)
    val = xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)
    return round(val, 4)


def compute_iter_stats(trial_records: list[dict[str, Any]], *, arm: str = "candidate") -> dict[str, Any]:
    """Compute statistical reliability, score variance, and efficiency p50/p95 across trials."""
    n = len(trial_records)
    if n == 0:
        return {
            "arm": arm,
            "n_trials": 0,
            "passes": 0,
            "pass_rate": None,
            "pass_at_1": None,
            "pass_at_k": None,
            "pass_pow_k": None,
            "mean_score": None,
            "stdev_score": None,
            "mean_reward": None,
            "p50_tokens": None,
            "p95_tokens": None,
            "p50_cost_usd": None,
            "p95_cost_usd": None,
            "p50_wall_s": None,
            "p95_wall_s": None,
            "budget_violations": 0,
        }

    passes = 0
    scores: list[float] = []
    rewards: list[float] = []
    tokens: list[float] = []
    costs: list[float] = []
    walls: list[float] = []
    budget_violations = 0

    for rec in trial_records:
        verdict = rec.get("verdict")
        budget_ok = rec.get("budget_ok", True)
        if not budget_ok:
            budget_violations += 1
        if verdict is not None:
            is_pass = (verdict == "match") and budget_ok
        else:
            checks_exit = rec.get("checks_exit")
            is_pass = (checks_exit == 0) and budget_ok
        if is_pass:
            passes += 1
        if rec.get("score") is not None:
            scores.append(float(rec["score"]))
        if rec.get("reward") is not None:
            rewards.append(float(rec["reward"]))
        if rec.get("total_tokens") is not None:
            tokens.append(float(rec["total_tokens"]))
        if rec.get("cost_usd") is not None:
            costs.append(float(rec["cost_usd"]))
        if rec.get("wall_s") is not None:
            walls.append(float(rec["wall_s"]))

    return {
        "arm": arm,
        "n_trials": n,
        "passes": passes,
        "pass_rate": round(passes / n, 4),
        "pass_at_1": pass_at_k(n, passes, 1),
        "pass_at_k": pass_at_k(n, passes, n),
        "pass_pow_k": pass_pow_k(n, passes, n),
        "mean_score": round(statistics.mean(scores), 2) if scores else None,
        "stdev_score": round(statistics.stdev(scores), 2) if len(scores) >= 2 else (0.0 if len(scores) == 1 else None),
        "mean_reward": round(statistics.mean(rewards), 4) if rewards else None,
        "p50_tokens": percentile(tokens, 50),
        "p95_tokens": percentile(tokens, 95),
        "p50_cost_usd": percentile(costs, 50),
        "p95_cost_usd": percentile(costs, 95),
        "p50_wall_s": percentile(walls, 50),
        "p95_wall_s": percentile(walls, 95),
        "budget_violations": budget_violations,
    }


def _delta(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None:
        return None
    return round(cand - base, 4)


def compute_baseline_lift(baseline_stats: dict[str, Any], candidate_stats: dict[str, Any]) -> dict[str, Any]:
    """Compute A/B lift deltas (candidate - baseline) across reliability, quality, and efficiency."""
    return {
        "baseline": baseline_stats,
        "candidate": candidate_stats,
        "delta_pass_rate": _delta(candidate_stats.get("pass_rate"), baseline_stats.get("pass_rate")),
        "delta_pass_pow_k": _delta(candidate_stats.get("pass_pow_k"), baseline_stats.get("pass_pow_k")),
        "delta_mean_score": _delta(candidate_stats.get("mean_score"), baseline_stats.get("mean_score")),
        "delta_mean_reward": _delta(candidate_stats.get("mean_reward"), baseline_stats.get("mean_reward")),
        "delta_p50_tokens": _delta(candidate_stats.get("p50_tokens"), baseline_stats.get("p50_tokens")),
        "delta_p50_cost_usd": _delta(candidate_stats.get("p50_cost_usd"), baseline_stats.get("p50_cost_usd")),
        "delta_p50_wall_s": _delta(candidate_stats.get("p50_wall_s"), baseline_stats.get("p50_wall_s")),
    }


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _fmt_signed_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:+.1f}pp"


def _fmt_num(v: float | None, decimals: int = 2, prefix: str = "", suffix: str = "", signed: bool = False) -> str:
    if v is None:
        return "n/a"
    fmt = f"{'+' if signed else ''},.{decimals}f"
    return f"{prefix}{format(v, fmt)}{suffix}"


def render_iter_stats_markdown(iter_stats_rows: list[tuple[int, dict[str, Any]]]) -> str:
    lines = [
        "| Iter | Arm | Trials | Pass Rate | pass@1 | pass@k | pass^k | Score (mean±sd) | p50 / p95 Tokens | p50 Cost | p50 Wall | Budget Fails |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for it_n, st in iter_stats_rows:
        sc = "n/a"
        if st.get("mean_score") is not None:
            sd = st.get("stdev_score")
            sc = f"{st['mean_score']:.2f}±{sd:.2f}" if sd is not None else f"{st['mean_score']:.2f}"
        toks = (
            f"{int(st['p50_tokens']):,} / {int(st['p95_tokens']):,}"
            if st.get("p50_tokens") is not None and st.get("p95_tokens") is not None
            else "n/a"
        )
        lines.append(
            f"| {it_n} | {st.get('arm', 'candidate')} | {st['passes']}/{st['n_trials']} | "
            f"{_fmt_pct(st.get('pass_rate'))} | {_fmt_pct(st.get('pass_at_1'))} | "
            f"{_fmt_pct(st.get('pass_at_k'))} | {_fmt_pct(st.get('pass_pow_k'))} | {sc} | {toks} | "
            f"{_fmt_num(st.get('p50_cost_usd'), 4, prefix='$')} | {_fmt_num(st.get('p50_wall_s'), 1, suffix='s')} | "
            f"{st.get('budget_violations', 0)} |"
        )
    return "\n".join(lines)


def render_lift_markdown(lift: dict[str, Any]) -> str:
    b = lift["baseline"]
    c = lift["candidate"]
    lines = [
        "| Metric | Baseline (`no-skill`) | Candidate (`with-skill`) | Lift (`Δ`) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Pass Rate | {_fmt_pct(b.get('pass_rate'))} | {_fmt_pct(c.get('pass_rate'))} | **{_fmt_signed_pct(lift.get('delta_pass_rate'))}** |",
        f"| Reliability (`pass^k`) | {_fmt_pct(b.get('pass_pow_k'))} | {_fmt_pct(c.get('pass_pow_k'))} | {_fmt_signed_pct(lift.get('delta_pass_pow_k'))} |",
        f"| Mean Score | {_fmt_num(b.get('mean_score'), 2)} | {_fmt_num(c.get('mean_score'), 2)} | {_fmt_num(lift.get('delta_mean_score'), 2, signed=True)} |",
        f"| p50 Tokens | {_fmt_num(b.get('p50_tokens'), 0)} | {_fmt_num(c.get('p50_tokens'), 0)} | {_fmt_num(lift.get('delta_p50_tokens'), 0, signed=True)} |",
        f"| p50 Cost (USD) | {_fmt_num(b.get('p50_cost_usd'), 4, prefix='$')} | {_fmt_num(c.get('p50_cost_usd'), 4, prefix='$')} | {_fmt_num(lift.get('delta_p50_cost_usd'), 4, prefix='$', signed=True)} |",
        f"| p50 Wall Time | {_fmt_num(b.get('p50_wall_s'), 1, suffix='s')} | {_fmt_num(c.get('p50_wall_s'), 1, suffix='s')} | {_fmt_num(lift.get('delta_p50_wall_s'), 1, suffix='s', signed=True)} |",
    ]
    return "\n".join(lines)


def render_lift_html(lift: dict[str, Any]) -> str:
    b = lift["baseline"]
    c = lift["candidate"]
    e = html.escape
    rows_data = [
        ("Pass Rate", _fmt_pct(b.get("pass_rate")), _fmt_pct(c.get("pass_rate")), _fmt_signed_pct(lift.get("delta_pass_rate"))),
        ("Reliability (pass^k)", _fmt_pct(b.get("pass_pow_k")), _fmt_pct(c.get("pass_pow_k")), _fmt_signed_pct(lift.get("delta_pass_pow_k"))),
        ("Mean Score", _fmt_num(b.get("mean_score"), 2), _fmt_num(c.get("mean_score"), 2), _fmt_num(lift.get("delta_mean_score"), 2, signed=True)),
        ("p50 Tokens", _fmt_num(b.get("p50_tokens"), 0), _fmt_num(c.get("p50_tokens"), 0), _fmt_num(lift.get("delta_p50_tokens"), 0, signed=True)),
        ("p50 Cost (USD)", _fmt_num(b.get("p50_cost_usd"), 4, prefix="$"), _fmt_num(c.get("p50_cost_usd"), 4, prefix="$"), _fmt_num(lift.get("delta_p50_cost_usd"), 4, prefix="$", signed=True)),
        ("p50 Wall Time", _fmt_num(b.get("p50_wall_s"), 1, suffix="s"), _fmt_num(c.get("p50_wall_s"), 1, suffix="s"), _fmt_num(lift.get("delta_p50_wall_s"), 1, suffix="s", signed=True)),
    ]
    tr = "".join(
        f"<tr><td>{e(m)}</td><td>{e(bv)}</td><td>{e(cv)}</td><td><b>{e(dv)}</b></td></tr>"
        for m, bv, cv, dv in rows_data
    )
    return (
        "<h2>Baseline vs. Skill Lift (A/B)</h2><div class=tbl><table>"
        "<tr><th>metric</th><th>baseline (no-skill)</th><th>candidate (with-skill)</th><th>lift (Δ)</th></tr>"
        f"{tr}</table></div>"
    )


def compute_pareto_frontier(student_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark non-dominated students maximizing `pass_rate` while minimizing `mean_cost_usd`.

    A student B dominates A if:
      B.pass_rate >= A.pass_rate AND B.mean_cost_usd <= A.mean_cost_usd
      AND at least one inequality is strict.
    Students missing `pass_rate` are excluded from the frontier.
    """
    valid = [dict(s) for s in student_summaries]
    for a in valid:
        pr_a = a.get("pass_rate")
        cost_a = a.get("mean_cost_usd")
        if pr_a is None:
            a["pareto_optimal"] = False
            continue
        dominated = False
        for b in valid:
            if b is a:
                continue
            pr_b = b.get("pass_rate")
            cost_b = b.get("mean_cost_usd")
            if pr_b is None:
                continue
            if cost_a is not None and cost_b is not None:
                if pr_b >= pr_a and cost_b <= cost_a and (pr_b > pr_a or cost_b < cost_a):
                    dominated = True
                    break
            elif pr_b > pr_a:
                dominated = True
                break
        a["pareto_optimal"] = not dominated
    valid.sort(key=lambda x: (-(x.get("pass_rate") if x.get("pass_rate") is not None else -1.0), x.get("mean_cost_usd") if x.get("mean_cost_usd") is not None else float("inf")))
    return valid
