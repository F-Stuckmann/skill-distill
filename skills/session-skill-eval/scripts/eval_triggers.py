#!/usr/bin/env python3
"""Deterministic and live-runner Skill Trigger / Routing Evaluator.

Benchmarks whether a skill's YAML frontmatter (`name` + `description`) activates
accurately across:
  - positive / direct & paraphrased prompts (`should_trigger: true`)
  - negative / near-miss distractors (`should_trigger: false`)
  - multi-skill registries with sibling skills (disambiguation & confusion matrix)

Supports two evaluation modes:
  1. `lexical` (offline, zero API cost): evaluates description trigger phrases,
     positive scope tokens, and explicit exclusion clauses ("Not for ...").
  2. `runner` (live harness or custom script via `--runner-cmd`): invokes an
     external command with `TRIGGER_PROMPT`, `SKILL_REGISTRY_JSON`, and
     `TARGET_SKILL` env vars and reads JSON `{"triggered_skills": [...]}`.

Outputs Markdown + `--json` (`schema: skill_trigger_eval_v1`) with precision,
recall, F1, false-positive rate (FPR), per-category breakdown, and optional
fail-closed gates (`--min-f1`, `--max-fpr`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "by",
    "at", "from", "into", "is", "are", "be", "as", "that", "this", "it", "its",
    "when", "use", "using", "used", "can", "will", "should", "must", "any",
    "all", "your", "our", "their", "my", "we", "you", "they", "about", "after",
    "before", "then", "also", "only", "just", "do", "does", "did", "not", "no",
    "how", "what", "why", "where", "which", "who", "please", "want", "need",
    "help", "make", "run", "one", "two", "more", "most", "some", "other", "up",
    "out", "over", "under", "than", "so", "if", "but", "has", "have", "had",
}

_NEG_SPLIT_RE = re.compile(
    r"\b(?:not\s+for|do\s+not\s+use(?:\s+for|\s+when)?|don't\s+use(?:\s+for|\s+when)?|"
    r"never\s+use(?:\s+for|\s+when)?|avoid\s+using(?:\s+for|\s+when)?|outside\s+of)\b",
    re.IGNORECASE,
)
_QUOTED_PHRASE_RE = re.compile(r'["\']([^"\']{4,80})["\']')
_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def parse_frontmatter(skill_dir: Path) -> dict[str, str]:
    """Parse YAML frontmatter `name` and `description` from `<skill_dir>/SKILL.md`."""
    md = skill_dir / "SKILL.md"
    if not md.is_file():
        raise FileNotFoundError(f"SKILL.md not found in {skill_dir}")
    text = md.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"{md} is missing YAML frontmatter delimited by '---'")
    fields: dict[str, str] = {}
    cur_key: str | None = None
    for line in m.group(1).splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            k, v = line.split(":", 1)
            cur_key = k.strip()
            v = v.strip()
            fields[cur_key] = "" if v in (">-", ">", "|", "|-") else v
        elif cur_key and (line.startswith("  ") or line.startswith("\t")):
            fields[cur_key] = (fields[cur_key] + " " + line.strip()).strip()
    if not fields.get("name") or not fields.get("description"):
        raise ValueError(f"{md} frontmatter must define both 'name' and 'description'")
    return {"name": fields["name"], "description": fields["description"], "path": str(skill_dir.resolve())}


def load_skill_registry(
    target_skill: Path,
    *,
    skills_dir: Path | None = None,
    siblings: list[Path] | None = None,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Load the target skill plus optional sibling skills into a deduplicated registry."""
    target = parse_frontmatter(target_skill)
    by_name: dict[str, dict[str, str]] = {target["name"]: target}

    extra_dirs: list[Path] = []
    if skills_dir and skills_dir.is_dir():
        for child in sorted(skills_dir.iterdir()):
            if child.is_dir() and (child / "SKILL.md").is_file():
                extra_dirs.append(child)
    for sib in siblings or []:
        if sib.is_dir() and (sib / "SKILL.md").is_file():
            extra_dirs.append(sib)

    for d in extra_dirs:
        try:
            meta = parse_frontmatter(d)
        except Exception:
            continue
        by_name.setdefault(meta["name"], meta)
    return target, list(by_name.values())


def _stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _WORD_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        out.add(_stem(raw))
        if "-" in raw:
            for part in raw.split("-"):
                if part and part not in _STOPWORDS:
                    out.add(_stem(part))
    return out


def _bigrams(text: str) -> set[str]:
    words = [_stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]
    return {f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)}


def _split_pos_neg(description: str) -> tuple[str, str]:
    parts = _NEG_SPLIT_RE.split(description, maxsplit=1)
    pos = parts[0]
    neg = parts[1] if len(parts) > 1 else ""
    return pos, neg


def score_prompt_lexical(prompt: str, skill: dict[str, str]) -> float:
    """Compute a deterministic [0, 1] trigger affinity score for `prompt` against `skill`."""
    desc = skill["description"]
    name = skill["name"]
    pos_text, neg_text = _split_pos_neg(desc)

    p_lower = prompt.lower()
    p_toks = _tokenize(prompt)
    if not p_toks:
        return 0.0
    p_bi = _bigrams(prompt)

    # Exact skill name mention is a strong direct signal
    name_hit = 0.0
    if name.lower() in p_lower or name.lower().replace("-", " ") in p_lower:
        name_hit = 0.65

    # Explicit quoted example trigger phrases in the positive description
    phrase_hit = 0.0
    for q in _QUOTED_PHRASE_RE.findall(pos_text):
        q_clean = re.sub(r"<[^>]+>", "", q).strip().lower()
        q_toks = _tokenize(q_clean)
        if q_clean and q_clean in p_lower:
            phrase_hit = max(phrase_hit, 0.70)
        elif q_toks and len(q_toks & p_toks) / len(q_toks) >= 0.75:
            phrase_hit = max(phrase_hit, 0.50)

    pos_toks = _tokenize(pos_text) | _tokenize(name)
    pos_bi = _bigrams(pos_text)
    overlap = len(p_toks & pos_toks)
    prompt_cov = overlap / max(1, len(p_toks))
    desc_cov = overlap / max(1, min(len(pos_toks), 18))
    bi_overlap = len(p_bi & pos_bi) / max(1, min(len(p_bi), 6)) if p_bi else 0.0

    raw = max(name_hit, phrase_hit) + 0.55 * prompt_cov + 0.30 * desc_cov + 0.25 * bi_overlap

    # Penalize matches against explicit negative exclusion clauses ("Not for ...")
    if neg_text:
        neg_toks = _tokenize(neg_text)
        neg_only = neg_toks - pos_toks
        neg_hits = len(p_toks & neg_only)
        if neg_hits > 0:
            raw -= 0.45 * (neg_hits / max(1, min(len(neg_only), 4)))

    return round(max(0.0, min(1.0, raw)), 4)


def predict_lexical(
    prompt: str,
    registry: list[dict[str, str]],
    *,
    threshold: float = 0.28,
) -> tuple[list[str], dict[str, float]]:
    """Predict which skill(s) trigger for `prompt` using deterministic lexical scoring."""
    scores = {s["name"]: score_prompt_lexical(prompt, s) for s in registry}
    best_name, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < threshold:
        return [], scores
    return [best_name], scores


def predict_runner(
    prompt: str,
    registry: list[dict[str, str]],
    target_name: str,
    runner_cmd: str,
    *,
    timeout_s: int = 120,
) -> tuple[list[str], dict[str, Any]]:
    """Invoke an external live-harness or mock command to predict triggered skills."""
    payload = {"prompt": prompt, "target_skill": target_name, "skills": registry}
    env = {
        **os.environ,
        "TRIGGER_PROMPT": prompt,
        "TARGET_SKILL": target_name,
        "SKILL_REGISTRY_JSON": json.dumps(registry),
    }
    r = subprocess.run(
        runner_cmd,
        shell=True,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
    )
    if r.returncode != 0:
        raise RuntimeError(f"runner command exited {r.returncode}: {r.stderr.strip() or r.stdout.strip()}")
    out = r.stdout.strip()
    if not out:
        return [], {"raw": ""}
    try:
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            tr = parsed.get("triggered_skills")
            if isinstance(tr, list):
                return [str(x) for x in tr if str(x).strip()], parsed
            if parsed.get("triggered_skill"):
                return [str(parsed["triggered_skill"])], parsed
        elif isinstance(parsed, list):
            return [str(x) for x in parsed if str(x).strip()], {"triggered_skills": parsed}
    except json.JSONDecodeError:
        pass
    # Fallback: match known skill names in plain stdout
    names = [s["name"] for s in registry if s["name"] in out]
    return names, {"raw": out[:300]}


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    """Load trigger test cases from `.jsonl` or `.json`."""
    if not cases_path.is_file():
        raise FileNotFoundError(f"Trigger cases file not found: {cases_path}")
    raw = cases_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Trigger cases file is empty: {cases_path}")
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON trigger cases must be a list of objects")
        return [c for c in data if isinstance(c, dict)]
    if raw.startswith("{") and "\n" not in raw:
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("cases"), list):
            return [c for c in obj["cases"] if isinstance(c, dict)]
        return [obj]
    # Try whole-file JSON object with `cases` key first, else JSONL
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("cases"), list):
            return [c for c in obj["cases"] if isinstance(c, dict)]
    except json.JSONDecodeError:
        pass
    cases: list[dict[str, Any]] = []
    for idx, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {idx} in {cases_path} is not a JSON object")
        cases.append(obj)
    return cases


def evaluate_triggers(
    target_skill: Path,
    cases_path: Path,
    *,
    skills_dir: Path | None = None,
    siblings: list[Path] | None = None,
    mode: str = "lexical",
    threshold: float = 0.28,
    runner_cmd: str | None = None,
    min_f1: float | None = None,
    max_fpr: float | None = None,
) -> dict[str, Any]:
    """Run trigger/routing evaluation and compute precision, recall, F1, FPR, and confusion matrix."""
    target, registry = load_skill_registry(target_skill, skills_dir=skills_dir, siblings=siblings)
    target_name = target["name"]
    cases = load_cases(cases_path)
    if mode == "runner" and not runner_cmd:
        raise ValueError("--runner-cmd is required when --mode runner is used")

    tp = fp = tn = fn = 0
    routing_total = routing_correct = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    results: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        cid = str(case.get("id") or f"case_{idx}")
        prompt = str(case.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Case {cid} is missing non-empty 'prompt'")
        should = bool(case.get("should_trigger", True))
        expected = case.get("expected_skill")
        if expected is None and should:
            expected = target_name
        category = str(case.get("category") or ("positive" if should else "negative"))

        if mode == "runner":
            triggered, meta = predict_runner(prompt, registry, target_name, runner_cmd or "")
        else:
            triggered, meta = predict_lexical(prompt, registry, threshold=threshold)

        target_triggered = target_name in triggered
        predicted_primary = triggered[0] if triggered else "NONE"
        expected_label = str(expected) if expected else "NONE"
        confusion[expected_label][predicted_primary] += 1

        if should and target_triggered:
            tp += 1
            binary_ok = True
        elif should and not target_triggered:
            fn += 1
            binary_ok = False
        elif not should and target_triggered:
            fp += 1
            binary_ok = False
        else:
            tn += 1
            binary_ok = True

        routing_ok = (predicted_primary == expected_label)
        if expected is not None or not should:
            routing_total += 1
            if routing_ok:
                routing_correct += 1

        by_category[category]["total"] += 1
        if binary_ok and routing_ok:
            by_category[category]["correct"] += 1

        results.append(
            {
                "id": cid,
                "category": category,
                "prompt": prompt,
                "should_trigger": should,
                "expected_skill": expected,
                "triggered_skills": triggered,
                "predicted_primary": predicted_primary,
                "binary_ok": binary_ok,
                "routing_ok": routing_ok,
                "meta": meta,
            }
        )

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else (0.0 if (tp + fp + fn) > 0 else None)
    )
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None
    accuracy = round((tp + tn) / len(cases), 4) if cases else None
    routing_acc = round(routing_correct / routing_total, 4) if routing_total > 0 else None

    gate_failures: list[str] = []
    if min_f1 is not None and (f1 is None or f1 < min_f1):
        gate_failures.append(f"F1 {f1} < min_f1 {min_f1}")
    if max_fpr is not None and (fpr is not None and fpr > max_fpr):
        gate_failures.append(f"FPR {fpr} > max_fpr {max_fpr}")

    return {
        "schema": "skill_trigger_eval_v1",
        "ok": len(gate_failures) == 0,
        "mode": mode,
        "target_skill": target_name,
        "registry_skills": [s["name"] for s in registry],
        "cases_total": len(cases),
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "accuracy": accuracy,
            "routing_accuracy": routing_acc,
        },
        "by_category": dict(by_category),
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "gate_failures": gate_failures,
        "results": results,
    }


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    c = report["counts"]
    status = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"# Skill Trigger & Routing Eval: `{report['target_skill']}` (`{status}`)",
        "",
        f"- **Mode:** `{report['mode']}` · **Registry:** {', '.join(f'`{s}`' for s in report['registry_skills'])}",
        f"- **Cases:** {report['cases_total']} (TP={c['tp']}, FP={c['fp']}, TN={c['tn']}, FN={c['fn']})",
        f"- **Precision:** {_fmt_pct(m['precision'])} · **Recall:** {_fmt_pct(m['recall'])} · **F1:** {_fmt_pct(m['f1'])} · **FPR:** {_fmt_pct(m['false_positive_rate'])} · **Routing Acc:** {_fmt_pct(m['routing_accuracy'])}",
    ]
    if report["gate_failures"]:
        lines.append(f"- **Gate Failures:** {'; '.join(report['gate_failures'])}")
    lines.extend(["", "## Per-Category Accuracy", "", "| Category | Correct / Total | Rate |", "| :--- | ---: | ---: |"])
    for cat, stats in sorted(report["by_category"].items()):
        rate = stats["correct"] / stats["total"] if stats["total"] else 0.0
        lines.append(f"| `{cat}` | {stats['correct']}/{stats['total']} | {rate * 100:.1f}% |")

    failures = [r for r in report["results"] if not (r["binary_ok"] and r["routing_ok"])]
    if failures:
        lines.extend(["", "## Misrouted / Failed Cases", "", "| ID | Category | Expected | Predicted | Prompt |", "| :--- | :--- | :--- | :--- | :--- |"])
        for f in failures:
            lines.append(
                f"| `{f['id']}` | `{f['category']}` | `{f['expected_skill'] or 'NONE'}` | `{f['predicted_primary']}` | {f['prompt'][:90]} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", required=True, type=Path, help="Target skill directory containing SKILL.md")
    ap.add_argument("--cases", required=True, type=Path, help="Trigger evaluation cases (.jsonl or .json)")
    ap.add_argument("--skills-dir", type=Path, default=None, help="Directory of sibling skills for routing disambiguation")
    ap.add_argument("--sibling", type=Path, action="append", default=[], help="Additional sibling skill directory (repeatable)")
    ap.add_argument("--mode", choices=["lexical", "runner"], default="lexical", help="Evaluation backend (default: lexical)")
    ap.add_argument("--threshold", type=float, default=0.28, help="Lexical trigger score threshold (default: 0.28)")
    ap.add_argument("--runner-cmd", default=None, help="External command for --mode runner")
    ap.add_argument("--min-f1", type=float, default=None, help="Fail closed if F1 is below this threshold")
    ap.add_argument("--max-fpr", type=float, default=None, help="Fail closed if false-positive rate exceeds this threshold")
    ap.add_argument("--out", type=Path, default=None, help="Write report output to file")
    ap.add_argument("--json", action="store_true", help="Emit structured skill_trigger_eval_v1 JSON")
    a = ap.parse_args()

    try:
        rep = evaluate_triggers(
            a.skill,
            a.cases,
            skills_dir=a.skills_dir,
            siblings=a.sibling,
            mode=a.mode,
            threshold=a.threshold,
            runner_cmd=a.runner_cmd,
            min_f1=a.min_f1,
            max_fpr=a.max_fpr,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rendered = (json.dumps(rep, indent=2) + "\n") if a.json else render_markdown(rep)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
