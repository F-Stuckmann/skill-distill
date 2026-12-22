#!/usr/bin/env python3
"""Deterministic contract, link, leak, and CLI-flag validator for workspace skills.

Validates any Antigravity/Codex/Claude workspace skill directory (`<skill_dir>/SKILL.md`):
  1. YAML frontmatter (`name` matches directory & slug regex; third-person `description` >= 40 chars).
  2. Conciseness budget (`SKILL.md` line count <= `--max-lines`, default 220).
  3. Progressive-disclosure links (every `./...` Markdown link resolves to an existing non-empty file).
  4. Documented script & CLI flag contract (every script / `-m module` in bash blocks exists, and
     every documented `--flag` is accepted by the real script's `--help` output).
  5. Private-data & machine-path leak hygiene (scans skill Markdown & helper scripts, excluding
     `conversations/`, for personal home paths, API keys, and any `--forbid` tokens).

Exits 0 only when every check passes; exits 1 on any contract failure (fail-closed).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REL_LINK_RE = re.compile(r"\[[^\]]+\]\((\./[^)#\s]+)(?:#[^)]+)?\)")
BASH_BLOCK_RE = re.compile(r"```(?:bash|sh|zsh|shell)\n(.*?)```", re.DOTALL)
FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])(--[a-zA-Z0-9][a-zA-Z0-9_-]*)")

DEFAULT_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)


def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand
    return cur


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    norm = text.replace("\r\n", "\n")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", norm, flags=re.DOTALL)
    if not m:
        raise ValueError("SKILL.md is missing YAML frontmatter delimited by '---'")
    fm_block, body = m.group(1), m.group(2)
    fields: dict[str, str] = {}
    cur_key: str | None = None
    for line in fm_block.splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+:", line):
            k, v = line.split(":", 1)
            cur_key = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            fields[cur_key] = "" if v in (">-", ">", "|", "|-") else v
        elif cur_key and (line.startswith("  ") or line.startswith("\t")):
            fields[cur_key] = (fields[cur_key] + " " + line.strip()).strip()
    return fields, body


def _resolve_script_path(raw_path: str, *, skill_dir: Path, repo_root: Path) -> Path | None:
    cleaned = raw_path.strip()
    candidates: list[Path] = []
    if cleaned.startswith("./"):
        candidates.append((skill_dir / cleaned).resolve())
        candidates.append((repo_root / cleaned).resolve())
    else:
        candidates.append((repo_root / cleaned).resolve())
        candidates.append((skill_dir / cleaned).resolve())
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


SUBCMD_RE = re.compile(r"^\s+([a-z][a-z0-9_-]*)(?:\s|$)")


def _split_shell_segments(line: str) -> list[str]:
    return [seg.strip() for seg in re.split(r"\s*(?:&&|\|\||;|\|)\s*", line) if seg.strip()]


def _extract_subcommand_flags(
    skill_md_text: str,
    *,
    skill_dir: Path,
    repo_root: Path,
) -> dict[str, dict[str, set[str]]]:
    """Return `{resolved_script: {subcommand: {flags}}}` for subparser-based CLI invocations."""
    out: dict[str, dict[str, set[str]]] = {}
    for blk in BASH_BLOCK_RE.findall(skill_md_text):
        joined = re.sub(r"\\\n\s*", " ", blk)
        for raw_line in joined.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            for seg in _split_shell_segments(line):
                m_script = re.search(
                    r"(?:^|\s)((?:\./)?(?:[A-Za-z0-9_.-]+/)*scripts/[A-Za-z0-9_.-]+\.(?:py|sh))\b(.*)",
                    seg,
                )
                if not m_script:
                    continue
                spath, rest = m_script.group(1), m_script.group(2)
                resolved = _resolve_script_path(spath, skill_dir=skill_dir, repo_root=repo_root)
                if resolved is None:
                    continue
                m_sub = SUBCMD_RE.match(rest)
                if m_sub:
                    sub = m_sub.group(1)
                    sub_flags = set(FLAG_RE.findall(rest[m_sub.end() :]))
                    if sub_flags:
                        out.setdefault(str(resolved), {}).setdefault(sub, set()).update(sub_flags)
    return out


def extract_cli_contracts(
    skill_md_text: str,
    *,
    skill_dir: Path,
    repo_root: Path,
) -> tuple[dict[str, set[str]], dict[str, set[str]], list[str]]:
    """Return `(script_flags, module_flags, missing_scripts)` from bash blocks in SKILL.md."""
    script_flags: dict[str, set[str]] = {}
    module_flags: dict[str, set[str]] = {}
    missing_scripts: list[str] = []

    for blk in BASH_BLOCK_RE.findall(skill_md_text):
        joined = re.sub(r"\\\n\s*", " ", blk)
        for raw_line in joined.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            for seg in _split_shell_segments(line):
                m_script = re.search(
                    r"(?:^|\s)((?:\./)?(?:[A-Za-z0-9_.-]+/)*scripts/[A-Za-z0-9_.-]+\.(?:py|sh))\b(.*)",
                    seg,
                )
                if m_script:
                    spath, rest = m_script.group(1), m_script.group(2)
                    resolved = _resolve_script_path(spath, skill_dir=skill_dir, repo_root=repo_root)
                    if resolved is None:
                        missing_scripts.append(spath)
                    else:
                        script_flags.setdefault(str(resolved), set()).update(FLAG_RE.findall(rest))
                    continue
                m_mod = re.search(r"-m\s+([A-Za-z_][A-Za-z0-9_.]*)\b(.*)", seg)
                if m_mod:
                    mod, rest = m_mod.group(1), m_mod.group(2)
                    if mod not in ("unittest", "pip", "venv"):
                        module_flags.setdefault(mod, set()).update(FLAG_RE.findall(rest))
    return script_flags, module_flags, sorted(set(missing_scripts))


def validate_skill(
    skill_path: Path,
    *,
    repo_root: Path | None = None,
    max_lines: int = 220,
    expected_name: str | None = None,
    forbid_patterns: list[str] | None = None,
    forbid_file: Path | None = None,
    check_default_leaks: bool = True,
    python_exe: str = sys.executable,
    check_cli_help: bool = True,
) -> dict[str, Any]:
    skill_dir = skill_path.parent.resolve() if skill_path.is_file() else skill_path.resolve()
    skill_md = skill_path.resolve() if skill_path.is_file() else (skill_dir / "SKILL.md")
    root = (repo_root.resolve() if repo_root is not None else find_repo_root(skill_dir))

    errors: list[str] = []
    checks: dict[str, Any] = {}

    if not skill_md.is_file():
        return {
            "ok": False,
            "skill_dir": str(skill_dir),
            "skill_md": str(skill_md),
            "checks": {"skill_md_exists": False},
            "errors": [f"Missing SKILL.md at {skill_md}"],
        }

    text = skill_md.read_text(encoding="utf-8")
    line_count = len(text.splitlines())

    # 1. Frontmatter
    fm: dict[str, str] = {}
    body = text
    fm_ok = True
    try:
        fm, body = parse_frontmatter(text)
    except ValueError as exc:
        fm_ok = False
        errors.append(str(exc))

    if fm_ok:
        name = fm.get("name", "")
        desc = fm.get("description", "")
        target_name = expected_name or skill_dir.name
        if name != target_name:
            fm_ok = False
            errors.append(f"Frontmatter name '{name}' does not match expected name '{target_name}'")
        if not SLUG_RE.match(name):
            fm_ok = False
            errors.append(f"Frontmatter name '{name}' must be lowercase hyphenated slug")
        if len(desc) < 40:
            fm_ok = False
            errors.append(f"Frontmatter description too short ({len(desc)} chars; require >= 40)")
        if not re.search(r"\b(?:use when|use to|use for)\b", desc, re.IGNORECASE):
            fm_ok = False
            errors.append("Frontmatter description must clearly state when to use the skill (e.g. 'Use when ...')")
    checks["frontmatter"] = {"ok": fm_ok, "name": fm.get("name"), "description_len": len(fm.get("description", ""))}

    # 2. Conciseness budget
    budget_ok = line_count <= max_lines
    if not budget_ok:
        errors.append(f"SKILL.md exceeds line budget: {line_count} > {max_lines}")
    checks["line_budget"] = {"ok": budget_ok, "lines": line_count, "max_lines": max_lines}

    # 3. Progressive-disclosure relative links (SKILL.md + references/*.md)
    md_files = [skill_md]
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        md_files.extend(sorted(refs_dir.glob("*.md")))

    checked_links: list[str] = []
    broken_links: list[str] = []
    for mf in md_files:
        m_text = mf.read_text(encoding="utf-8")
        for rel in REL_LINK_RE.findall(m_text):
            checked_links.append(f"{mf.relative_to(skill_dir)} -> {rel}")
            target = (mf.parent / rel).resolve()
            try:
                target.relative_to(skill_dir)
            except ValueError:
                broken_links.append(f"{rel} (escapes skill directory)")
                continue
            if not target.is_file():
                broken_links.append(f"{rel} (file missing)")
            elif target.stat().st_size == 0:
                broken_links.append(f"{rel} (file is empty)")
    for b in broken_links:
        errors.append(f"Broken progressive-disclosure link: {b}")
    checks["links"] = {"ok": len(broken_links) == 0, "checked": len(checked_links), "broken": broken_links}

    # 4. Documented scripts & CLI flags
    script_flags, module_flags, missing_scripts = extract_cli_contracts(
        text, skill_dir=skill_dir, repo_root=root
    )
    script_subcmd_flags = _extract_subcommand_flags(text, skill_dir=skill_dir, repo_root=root)
    for ms in missing_scripts:
        errors.append(f"Documented script not found: {ms}")

    cli_results: dict[str, Any] = {}
    cli_ok = len(missing_scripts) == 0
    if check_cli_help:
        for spath_str, flags in sorted(script_flags.items()):
            spath = Path(spath_str)
            base_cmd = [python_exe, str(spath)] if spath.suffix == ".py" else ["bash", str(spath)]
            proc = subprocess.run([*base_cmd, "--help"], capture_output=True, text=True, cwd=str(root), timeout=30, check=False)
            help_out = proc.stdout + "\n" + proc.stderr
            missing_flags = sorted(f for f in flags if f not in help_out)
            if missing_flags and spath_str in script_subcmd_flags:
                # Verify subcommand-specific flags against `<script> <subcmd> --help`
                verified_by_sub: set[str] = set()
                sub_missing: set[str] = set()
                for sub_name, sflags in sorted(script_subcmd_flags[spath_str].items()):
                    if not (sflags & set(missing_flags)):
                        continue
                    sproc = subprocess.run(
                        [*base_cmd, sub_name, "--help"],
                        capture_output=True,
                        text=True,
                        cwd=str(root),
                        timeout=30,
                        check=False,
                    )
                    shelp = sproc.stdout + "\n" + sproc.stderr
                    for fl in sflags & set(missing_flags):
                        if sproc.returncode == 0 and fl in shelp:
                            verified_by_sub.add(fl)
                        else:
                            sub_missing.add(fl)
                missing_flags = sorted((set(missing_flags) - verified_by_sub) | sub_missing)
            ok_one = proc.returncode == 0 and not missing_flags
            cli_results[spath_str] = {
                "ok": ok_one,
                "returncode": proc.returncode,
                "checked_flags": sorted(flags),
                "missing_flags": missing_flags,
            }
            if not ok_one:
                cli_ok = False
                if proc.returncode != 0:
                    errors.append(f"Script --help failed ({proc.returncode}): {spath_str}")
                if missing_flags:
                    errors.append(f"Undocumented/rejected CLI flags for {spath.name}: {', '.join(missing_flags)}")

        for mod, flags in sorted(module_flags.items()):
            if not flags:
                continue
            proc = subprocess.run(
                [python_exe, "-m", mod, "--help"],
                capture_output=True,
                text=True,
                cwd=str(root),
                timeout=30,
                check=False,
            )
            help_out = proc.stdout + "\n" + proc.stderr
            missing_flags = sorted(f for f in flags if f not in help_out)
            ok_one = proc.returncode == 0 and not missing_flags
            cli_results[f"-m {mod}"] = {
                "ok": ok_one,
                "returncode": proc.returncode,
                "checked_flags": sorted(flags),
                "missing_flags": missing_flags,
            }
            if not ok_one:
                cli_ok = False
                if proc.returncode != 0:
                    errors.append(f"Module -m {mod} --help failed ({proc.returncode})")
                if missing_flags:
                    errors.append(f"Undocumented/rejected CLI flags for -m {mod}: {', '.join(missing_flags)}")
    checks["cli_contracts"] = {
        "ok": cli_ok,
        "missing_scripts": missing_scripts,
        "verified": cli_results,
    }

    # 5. Leak / private-data hygiene (excluding conversations/)
    scan_files: list[Path] = []
    for p in sorted(skill_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(skill_dir).parts
        if "conversations" in rel_parts or "__pycache__" in rel_parts:
            continue
        if p.suffix.lower() in (".md", ".py", ".sh", ".json", ".yaml", ".yml", ".txt"):
            scan_files.append(p)

    all_forbid = list(forbid_patterns or [])
    if forbid_file and Path(forbid_file).is_file():
        for raw_tok in Path(forbid_file).read_text(encoding="utf-8", errors="replace").splitlines():
            tok = raw_tok.strip()
            if tok and not tok.startswith("#"):
                all_forbid.append(tok)

    leaks: list[dict[str, Any]] = []
    for sf in scan_files:
        content = sf.read_text(encoding="utf-8", errors="replace")
        rel_s = str(sf.relative_to(skill_dir))
        if check_default_leaks:
            for label, rx in DEFAULT_LEAK_PATTERNS:
                for m in rx.finditer(content):
                    leaks.append({"file": rel_s, "rule": label, "match": m.group(0)})
        for tok in all_forbid:
            if tok and tok in content:
                leaks.append({"file": rel_s, "rule": "forbidden_token", "match": tok})
    for lk in leaks:
        errors.append(f"Leak/forbidden pattern ({lk['rule']}) in {lk['file']}: {lk['match']!r}")
    checks["leak_hygiene"] = {"ok": len(leaks) == 0, "scanned_files": len(scan_files), "leaks": leaks}

    return {
        "ok": len(errors) == 0,
        "skill_dir": str(skill_dir),
        "skill_md": str(skill_md),
        "repo_root": str(root),
        "checks": checks,
        "errors": errors,
    }


def render_markdown(res: dict[str, Any]) -> str:
    status = "PASS" if res["ok"] else "FAIL"
    ch = res["checks"]
    lines = [
        f"# Skill Validation: `{Path(res['skill_dir']).name}` — **{status}**",
        "",
        f"- **Frontmatter:** `{'PASS' if ch['frontmatter']['ok'] else 'FAIL'}` (name=`{ch['frontmatter'].get('name')}`, desc={ch['frontmatter'].get('description_len')} chars)",
        f"- **Line budget:** `{'PASS' if ch['line_budget']['ok'] else 'FAIL'}` ({ch['line_budget']['lines']} / {ch['line_budget']['max_lines']} lines)",
        f"- **Links:** `{'PASS' if ch['links']['ok'] else 'FAIL'}` ({ch['links']['checked']} checked, {len(ch['links']['broken'])} broken)",
        f"- **CLI contracts:** `{'PASS' if ch['cli_contracts']['ok'] else 'FAIL'}` ({len(ch['cli_contracts']['verified'])} verified, {len(ch['cli_contracts']['missing_scripts'])} missing)",
        f"- **Leak hygiene:** `{'PASS' if ch['leak_hygiene']['ok'] else 'FAIL'}` ({ch['leak_hygiene']['scanned_files']} files scanned, {len(ch['leak_hygiene']['leaks'])} findings)",
    ]
    if res["errors"]:
        lines.extend(["", "## Errors", ""])
        for err in res["errors"]:
            lines.append(f"- {err}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skill_dir", type=Path, help="Path to workspace skill directory or SKILL.md.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root for resolving repo scripts (auto-detected if omitted).")
    parser.add_argument("--max-lines", type=int, default=220, help="Maximum allowed SKILL.md line count (default: 220).")
    parser.add_argument("--expected-name", default=None, help="Expected frontmatter skill name (defaults to skill directory name; useful for <run>/skill/).")
    parser.add_argument("--forbid", action="append", default=[], help="Forbidden substring/leak token to reject (repeatable).")
    parser.add_argument("--forbid-file", type=Path, default=None, help="Path to newline-separated forbidden domain/overfitting tokens file.")
    parser.add_argument("--no-default-leaks", action="store_true", help="Disable built-in home-path and API-key leak checks.")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter used to verify script --help (default: current Python).")
    parser.add_argument("--skip-cli-help", action="store_true", help="Skip invoking --help on documented scripts.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON instead of Markdown.")
    args = parser.parse_args(argv)

    res = validate_skill(
        args.skill_dir,
        repo_root=args.repo_root,
        max_lines=args.max_lines,
        expected_name=args.expected_name,
        forbid_patterns=args.forbid,
        forbid_file=args.forbid_file,
        check_default_leaks=not args.no_default_leaks,
        python_exe=args.python,
        check_cli_help=not args.skip_cli_help,
    )
    if args.json:
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
    else:
        sys.stdout.write(render_markdown(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
