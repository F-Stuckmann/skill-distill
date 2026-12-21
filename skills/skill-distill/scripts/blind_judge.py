#!/usr/bin/env python3
"""Decomposed acceptance rubrics & anonymized blind A/B judging helpers for skill-distill.

Eliminates teacher confirmation bias by:
  1. Decomposing `acceptance.json` (or `acceptance.md` bullets) into discrete binary/weighted criteria.
  2. Generating anonymized A/B evaluation packets (`blind_eval/packet_tK.md`) that shuffle
     trial vs. reference (or trial vs. previous iteration) while keeping the unblinding key
     in a separate `blind_key.json`.
  3. Resolving independent judge outputs back to trial verdicts + computing judge-vs-human
     agreement when human `decision` rows exist in `ledger.jsonl`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any


def load_acceptance_criteria(run_dir: Path) -> list[dict[str, Any]]:
    """Load structured acceptance criteria from `acceptance.json` or parse bullets from `acceptance.md`."""
    aj = run_dir / "acceptance.json"
    if aj.is_file():
        raw = json.loads(aj.read_text(encoding="utf-8"))
        items = raw.get("criteria") if isinstance(raw, dict) else raw
        out: list[dict[str, Any]] = []
        for idx, c in enumerate(items or [], start=1):
            if isinstance(c, dict):
                out.append(
                    {
                        "id": str(c.get("id") or f"c{idx}"),
                        "text": str(c.get("text") or c.get("name") or "").strip(),
                        "kind": str(c.get("kind") or "rubric"),
                        "weight": float(c.get("weight", 1.0)),
                        "required": bool(c.get("required", True)),
                    }
                )
        return out

    amd = run_dir / "acceptance.md"
    if not amd.is_file():
        return []
    out = []
    idx = 0
    for line in amd.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*(?:[-*]|\d+[.)])\s+(?:\[[ xX]\]\s+)?(.+)$", line)
        if m:
            txt = m.group(1).strip()
            if txt:
                idx += 1
                out.append(
                    {
                        "id": f"c{idx}",
                        "text": txt,
                        "kind": "rubric",
                        "weight": 1.0,
                        "required": True,
                    }
                )
    return out


def score_criteria(
    criteria_spec: list[dict[str, Any]],
    judgements: dict[str, Any],
) -> dict[str, Any]:
    """Compute a weighted 0–10 score and required-criteria gate from per-criterion pass/fail judgements."""
    if not criteria_spec:
        # Ad-hoc criteria map with no spec file
        total = len(judgements)
        passed = sum(1 for v in judgements.values() if _is_passed(v))
        score = round(10.0 * passed / total, 2) if total else None
        return {
            "score": score,
            "passed": passed,
            "total": total,
            "required_ok": passed == total if total else True,
            "criteria": [
                {"id": k, "passed": _is_passed(v), "note": _note_of(v)} for k, v in judgements.items()
            ],
        }

    total_w = 0.0
    earned_w = 0.0
    passed = 0
    required_ok = True
    rows: list[dict[str, Any]] = []
    for c in criteria_spec:
        cid = c["id"]
        w = float(c.get("weight", 1.0))
        req = bool(c.get("required", True))
        total_w += w
        raw = judgements.get(cid)
        ok = _is_passed(raw) if raw is not None else False
        if ok:
            passed += 1
            earned_w += w
        elif req:
            required_ok = False
        rows.append(
            {
                "id": cid,
                "text": c.get("text", ""),
                "required": req,
                "weight": w,
                "passed": ok,
                "note": _note_of(raw),
            }
        )
    score = round(10.0 * earned_w / total_w, 2) if total_w > 0 else 0.0
    return {
        "score": score,
        "passed": passed,
        "total": len(criteria_spec),
        "required_ok": required_ok,
        "criteria": rows,
    }


def _is_passed(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) > 0
    if isinstance(val, dict):
        if "passed" in val:
            return bool(val["passed"])
        if "pass" in val:
            return bool(val["pass"])
        if "status" in val:
            return str(val["status"]).lower() in ("pass", "passed", "ok", "match", "true")
    if isinstance(val, str):
        return val.strip().lower() in ("pass", "passed", "true", "yes", "1", "ok")
    return False


def _note_of(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("note") or val.get("detail") or "")
    return ""


def _read_ev_snippet(ev_dir: Path) -> dict[str, Any]:
    """Read anonymized evidence artifacts (no paths, no iteration/trial identifiers)."""
    def _clip(p: Path, limit: int = 3500) -> str:
        if not p.is_file():
            return "(not available)"
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        return txt if len(txt) <= limit else txt[-limit:]

    summary = json.loads((ev_dir / "summary.json").read_text(encoding="utf-8")) if (ev_dir / "summary.json").is_file() else {}
    return {
        "checks_exit": summary.get("checks_exit"),
        "verifier": summary.get("verifier"),
        "files_count": summary.get("files"),
        "files": _clip(ev_dir / "files.txt", 2000),
        "diffstat": _clip(ev_dir / "diffstat.txt", 2000),
        "checks_log": _clip(ev_dir / "checks.log", 3000),
        "screenshots": sorted(p.name for p in [*ev_dir.glob("*.png"), *ev_dir.glob("*.jpg")]) if ev_dir.is_dir() else [],
    }


def build_blind_packets(
    run_dir: Path,
    iter_num: int,
    *,
    against: str = "reference",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate anonymized A/B judge packets for every trial in `iters/NN/` and persist `blind_key.json`."""
    it_dir = run_dir / "iters" / f"{iter_num:02d}"
    trials = sorted(p for p in it_dir.glob("t*") if p.is_dir())
    if not trials:
        raise FileNotFoundError(f"No trial directories found under {it_dir}")

    if against == "reference":
        baseline_ev = run_dir / "reference" / "evidence"
    elif against == "prev":
        prev_it = run_dir / "iters" / f"{iter_num - 1:02d}"
        prev_trials = sorted(p for p in prev_it.glob("t*") if p.is_dir()) if prev_it.is_dir() else []
        if not prev_trials:
            raise FileNotFoundError(f"No previous iteration trials found under {prev_it}")
        baseline_ev = prev_trials[0] / "evidence"
    else:
        raise ValueError(f"Unsupported --against target: {against!r} (expected 'reference' or 'prev')")

    prompt_text = (run_dir / "prompt.md").read_text(encoding="utf-8", errors="replace") if (run_dir / "prompt.md").is_file() else ""
    criteria = load_acceptance_criteria(run_dir)
    out_dir = it_dir / "blind_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ev_data = _read_ev_snippet(baseline_ev)
    key_map: dict[str, Any] = {
        "schema": "skill_distill_blind_key_v1",
        "iter": iter_num,
        "against": against,
        "seed": seed,
        "packets": {},
    }

    packets_written: list[str] = []
    for t in trials:
        rng = random.Random(f"{seed}:{iter_num}:{t.name}")
        trial_is_a = rng.choice([True, False])
        t_ev_data = _read_ev_snippet(t / "evidence")
        cand_a = t_ev_data if trial_is_a else base_ev_data
        cand_b = base_ev_data if trial_is_a else t_ev_data

        blind_id = f"blind_{iter_num:02d}_{t.name}"
        key_map["packets"][blind_id] = {
            "trial": t.name,
            "trial_num": int(t.name[1:]) if t.name[1:].isdigit() else 1,
            "A": "trial" if trial_is_a else against,
            "B": against if trial_is_a else "trial",
        }

        pkt_json = {
            "blind_id": blind_id,
            "task_prompt": prompt_text,
            "criteria": criteria,
            "candidate_A": cand_a,
            "candidate_B": cand_b,
            "instructions": (
                "Judge Candidate A and Candidate B strictly against the Task Prompt and Acceptance Criteria. "
                "Do NOT assume which candidate is the reference. Output JSON with keys: "
                "blind_id, winner ('A'|'B'|'tie'), candidate_A ({score, criteria}), candidate_B ({score, criteria}), note."
            ),
        }
        (out_dir / f"{blind_id}.json").write_text(json.dumps(pkt_json, indent=2) + "\n", encoding="utf-8")

        crit_md = "\n".join(f"- `{c['id']}` ({'required' if c['required'] else 'optional'}, w={c['weight']}): {c['text']}" for c in criteria) or "- (no criteria file provided)"
        md = (
            f"# Blind Evaluation Packet `{blind_id}`\n\n"
            f"## Task Prompt\n\n```\n{prompt_text.strip()}\n```\n\n"
            f"## Acceptance Criteria\n\n{crit_md}\n\n"
            f"## Candidate A\n\n"
            f"- checks_exit: `{cand_a['checks_exit']}` · files: `{cand_a['files_count']}`\n"
            f"### Diffstat\n```\n{cand_a['diffstat']}\n```\n"
            f"### Checks Log\n```\n{cand_a['checks_log']}\n```\n\n"
            f"## Candidate B\n\n"
            f"- checks_exit: `{cand_b['checks_exit']}` · files: `{cand_b['files_count']}`\n"
            f"### Diffstat\n```\n{cand_b['diffstat']}\n```\n"
            f"### Checks Log\n```\n{cand_b['checks_log']}\n```\n"
        )
        (out_dir / f"{blind_id}.md").write_text(md, encoding="utf-8")
        packets_written.append(str(out_dir / f"{blind_id}.md"))

    key_path = out_dir / "blind_key.json"
    key_path.write_text(json.dumps(key_map, indent=2) + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "key_path": str(key_path), "packets": packets_written}


def resolve_blind_judgements(
    run_dir: Path,
    iter_num: int,
    judgements_path: Path,
    *,
    judge_name: str = "blind-judge",
) -> dict[str, Any]:
    """Unblind independent judge outputs using `blind_key.json` and produce resolved verdict records."""
    key_path = run_dir / "iters" / f"{iter_num:02d}" / "blind_eval" / "blind_key.json"
    if not key_path.is_file():
        raise FileNotFoundError(f"blind_key.json not found at {key_path} (run blind-pack first)")
    key_map = json.loads(key_path.read_text(encoding="utf-8"))
    raw = json.loads(judgements_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else (raw.get("judgements") or [raw])
    criteria_spec = load_acceptance_criteria(run_dir)

    resolved: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        bid = str(item.get("blind_id") or "")
        mapping = (key_map.get("packets") or {}).get(bid)
        if not mapping:
            raise KeyError(f"Unknown blind_id {bid!r} not in {key_path}")
        trial_slot = "A" if mapping["A"] == "trial" else "B"
        other_slot = "B" if trial_slot == "A" else "A"
        cand_key = f"candidate_{trial_slot}"
        cand_data = item.get(cand_key) or item.get(cand_key.lower()) or {}

        crit_eval = None
        if isinstance(cand_data.get("criteria"), dict) and cand_data["criteria"]:
            crit_eval = score_criteria(criteria_spec, cand_data["criteria"])

        score = cand_data.get("score")
        if score is None and crit_eval is not None:
            score = crit_eval["score"]
        score = float(score) if score is not None else 0.0

        winner = str(item.get("winner") or "").upper()
        if winner == trial_slot:
            preference = "trial_preferred"
        elif winner == other_slot:
            preference = f"{key_map.get('against', 'baseline')}_preferred"
        else:
            preference = "tie"

        explicit_v = item.get("verdict")
        if explicit_v in ("match", "close", "miss", "broken"):
            verdict = explicit_v
        else:
            req_ok = crit_eval["required_ok"] if crit_eval is not None else True
            if req_ok and (preference in ("trial_preferred", "tie") or score >= 8.5):
                verdict = "match"
            elif score >= 6.0:
                verdict = "close"
            else:
                verdict = "miss"

        resolved.append(
            {
                "kind": "verdict",
                "iter": iter_num,
                "trial": mapping["trial_num"],
                "trial_name": mapping["trial"],
                "blind_id": bid,
                "judge": judge_name,
                "blind_preference": preference,
                "verdict": verdict,
                "score": round(score, 2),
                "criteria_eval": crit_eval,
                "first_divergence": str(item.get("first_divergence") or ""),
                "note": str(item.get("note") or ""),
                "fix": str(item.get("fix") or ""),
            }
        )

    # Judge-vs-human calibration if human decisions exist in ledger.jsonl
    ledger_p = run_dir / "ledger.jsonl"
    agreement = None
    if ledger_p.is_file():
        decisions = {}
        for ln in ledger_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("kind") == "decision" and r.get("iter") is not None:
                decisions[int(r["iter"])] = r.get("decision")
        if iter_num in decisions and resolved:
            human_pass = decisions[iter_num] == "pass"
            judge_pass = all(r["verdict"] == "match" for r in resolved)
            agreement = {
                "iter": iter_num,
                "human_decision": decisions[iter_num],
                "judge_all_match": judge_pass,
                "agreed": human_pass == judge_pass,
            }

    return {"iter": iter_num, "resolved": resolved, "human_agreement": agreement}
