#!/usr/bin/env python3
"""Export skill-distill runs and archived conversations to Harbor-compatible task packages.

Produces the canonical Harbor task layout:
  <out_dir>/
    task.toml                  # Harbor task configuration, timeouts, resources, metadata
    instruction.md             # Verbatim task prompt
    environment/
      Dockerfile               # Reproducible container build + workspace/skill setup
      workspace/               # Optional copied starting workspace snapshot (when available)
    tests/
      test.sh                  # Harbor verifier entrypoint writing reward.txt + ctrf.json
      checks.sh                # Original skill-distill verification script
    solution/
      solve.sh                 # Oracle reference replay/patch script
    harbor_export_manifest.json
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", text.lower()).strip("-") or "task"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _load_source_spec(source_dir: Path) -> dict[str, Any]:
    """Load task metadata from either a distill run (`run.json`) or archived conversation (`reproducer.json`)."""
    source_dir = source_dir.resolve()
    if (source_dir / "run.json").is_file():
        cfg = json.loads((source_dir / "run.json").read_text(encoding="utf-8"))
        return {
            "source_kind": "distill_run",
            "source_dir": source_dir,
            "task_id": _slug(source_dir.name),
            "skill_name": str(cfg.get("name") or source_dir.name),
            "mode": str(cfg.get("mode") or "live"),
            "variant": str(cfg.get("variant") or ""),
            "role": str(cfg.get("role") or "primary"),
            "timeout_sec": int(float(cfg.get("timeout_min", 60)) * 60),
            "setup": str(cfg.get("setup") or ""),
            "base": cfg.get("base") or {"kind": "empty"},
            "prompt_path": source_dir / "prompt.md",
            "checks_path": source_dir / "checks.sh",
            "acceptance_path": source_dir / "acceptance.md",
            "reference_md_path": source_dir / "reference" / "reference.md",
            "reference_workspace": Path(cfg["reference_workspace"]).resolve() if cfg.get("reference_workspace") else None,
            "skill_dir": (source_dir / "skill") if (source_dir / "skill" / "SKILL.md").is_file() else None,
        }
    if (source_dir / "reproducer.json").is_file():
        rep = json.loads((source_dir / "reproducer.json").read_text(encoding="utf-8"))
        # Parent layout: <skill_dir>/conversations/<task_id>/
        cand_skill = source_dir.parent.parent if source_dir.parent.name == "conversations" else None
        return {
            "source_kind": "archived_conversation",
            "source_dir": source_dir,
            "task_id": _slug(str(rep.get("task_id") or source_dir.name)),
            "skill_name": str(rep.get("skill_name") or source_dir.name),
            "mode": str(rep.get("mode") or "live"),
            "variant": str(rep.get("variant") or ""),
            "role": str(rep.get("role") or "primary"),
            "timeout_sec": int(float(rep.get("timeout_min", 60)) * 60),
            "setup": str(rep.get("setup") or ""),
            "base": rep.get("base") or {"kind": "empty"},
            "prompt_path": source_dir / "prompt.md",
            "checks_path": source_dir / "checks.sh",
            "acceptance_path": source_dir / "acceptance.md",
            "reference_md_path": source_dir / "reference.md",
            "reference_workspace": Path(rep["reference_workspace"]).resolve() if rep.get("reference_workspace") else None,
            "skill_dir": cand_skill if (cand_skill and (cand_skill / "SKILL.md").is_file()) else None,
        }
    raise FileNotFoundError(
        f"Expected run.json or reproducer.json in {source_dir}"
    )


def _export_git_base(base: dict[str, Any], dest_ws: Path) -> bool:
    """Materialize the exact base commit into `environment/workspace/` when locally accessible."""
    if base.get("kind") != "git":
        return False
    repo_path = Path(str(base.get("path") or ""))
    ref = str(base.get("ref") or "HEAD")
    if not repo_path.is_dir():
        return False
    r = subprocess.run(
        ["git", "clone", "-q", "--no-hardlinks", str(repo_path), str(dest_ws)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return False
    subprocess.run(["git", "checkout", "-q", ref], cwd=dest_ws, capture_output=True, text=True)
    subprocess.run(["git", "remote", "remove", "origin"], cwd=dest_ws, capture_output=True, text=True)
    return True


def _build_dockerfile(
    *,
    base_image: str,
    has_workspace_copy: bool,
    include_skill: bool,
    skill_name: str,
    setup_cmd: str,
) -> str:
    lines = [
        f"FROM {base_image}",
        "",
        "RUN apt-get update && apt-get install -y --no-install-recommends git bash ca-certificates \\",
        "    && rm -rf /var/lib/apt/lists/*",
        "",
        "WORKDIR /app",
    ]
    if has_workspace_copy:
        lines.append("COPY workspace/ /app/")
    else:
        lines.extend(
            [
                "RUN git init -q && git config user.name skill-distill && git config user.email skill-distill@localhost \\",
                '    && git commit -q --allow-empty -m "start"',
            ]
        )
    if include_skill:
        lines.extend(
            [
                f"COPY skill/ /app/.skill/{skill_name}/",
                'RUN mkdir -p /app/.git/info && echo ".skill/" >> /app/.git/info/exclude',
            ]
        )
    if setup_cmd.strip():
        lines.append(f"RUN {setup_cmd.strip()}")
    lines.append("")
    return "\n".join(lines)


def _build_harbor_test_sh(has_checks: bool) -> str:
    if not has_checks:
        return """#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
echo "0" > /logs/verifier/reward.txt
echo '{"results":{"tool":{"name":"skill-distill"},"summary":{"tests":1,"passed":0,"failed":1},"tests":[{"name":"checks_present","status":"failed","message":"No checks.sh exported"}]}}' > /logs/verifier/ctrf.json
exit 1
"""
    return """#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier
export WORKSPACE="/app"
export OUT="/logs/verifier"

bash "$(dirname "$0")/checks.sh" > /logs/verifier/checks.log 2>&1
RC=$?

python3 - "$RC" /logs/verifier <<'PY'
import json, sys
from pathlib import Path

rc = int(sys.argv[1])
out = Path(sys.argv[2])
reward = 1.0 if rc == 0 else 0.0
tests = []

res_p = out / "results.json"
if res_p.is_file():
    try:
        raw = json.loads(res_p.read_text(encoding="utf-8"))
        if raw.get("reward") is not None:
            reward = float(raw["reward"])
        for c in raw.get("criteria") or []:
            tests.append({
                "name": str(c.get("name") or c.get("id") or "criterion"),
                "status": "passed" if c.get("passed") else "failed",
                "message": str(c.get("detail") or ""),
            })
    except Exception:
        pass

if not tests:
    tests = [{"name": "checks.sh", "status": "passed" if rc == 0 else "failed", "message": f"exit_code={rc}"}]

if not (out / "reward.txt").is_file():
    (out / "reward.txt").write_text(f"{reward}\\n", encoding="utf-8")

if not (out / "ctrf.json").is_file():
    passed = sum(1 for t in tests if t["status"] == "passed")
    ctrf = {
        "results": {
            "tool": {"name": "skill-distill-harbor-verifier"},
            "summary": {"tests": len(tests), "passed": passed, "failed": len(tests) - passed},
            "tests": tests,
        }
    }
    (out / "ctrf.json").write_text(json.dumps(ctrf, indent=2) + "\\n", encoding="utf-8")
PY

exit "$RC"
"""


def _build_task_toml(spec: dict[str, Any], *, include_skill: bool) -> str:
    tags = [spec["mode"], spec["role"]]
    if spec.get("variant"):
        tags.append(spec["variant"])
    if include_skill:
        tags.append("with-skill")
    else:
        tags.append("no-skill")
    tags_toml = ", ".join(json.dumps(t) for t in tags if t)
    return (
        'version = "1.0"\n\n'
        "[metadata]\n"
        f'task_id = {json.dumps(spec["task_id"])}\n'
        f'skill_name = {json.dumps(spec["skill_name"])}\n'
        f'source_kind = {json.dumps(spec["source_kind"])}\n'
        f'role = {json.dumps(spec["role"])}\n'
        f"tags = [{tags_toml}]\n\n"
        "[verifier]\n"
        "timeout_sec = 600.0\n\n"
        "[agent]\n"
        f'timeout_sec = {float(spec["timeout_sec"]):.1f}\n\n'
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        "cpus = 2\n"
        'memory = "4G"\n'
        'storage = "10G"\n'
    )


def export_task_to_harbor(
    source_dir: Path,
    out_dir: Path,
    *,
    skill_dir: Path | None = None,
    include_skill: bool = False,
    base_image: str = "python:3.12-slim",
    copy_workspace: bool = True,
) -> dict[str, Any]:
    """Export one distill run or archived conversation into a Harbor-compatible task directory."""
    spec = _load_source_spec(source_dir)
    out_dir = out_dir.resolve()
    env_dir = out_dir / "environment"
    tests_dir = out_dir / "tests"
    sol_dir = out_dir / "solution"
    for d in (env_dir, tests_dir, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. instruction.md
    prompt_txt = spec["prompt_path"].read_text(encoding="utf-8") if spec["prompt_path"].is_file() else ""
    if include_skill:
        prompt_txt = (
            prompt_txt.rstrip()
            + f"\n\n---\nA skill for this task is at `.skill/{spec['skill_name']}/SKILL.md` in this folder. "
            "Read all of it before you start, and follow it.\n"
        )
    (out_dir / "instruction.md").write_text(prompt_txt, encoding="utf-8")

    # 2. environment/ (optional workspace copy + optional skill copy + Dockerfile)
    has_ws_copy = False
    if copy_workspace and (spec.get("base") or {}).get("kind") == "git":
        ws_dest = env_dir / "workspace"
        if ws_dest.exists():
            shutil.rmtree(ws_dest)
        has_ws_copy = _export_git_base(spec["base"], ws_dest)

    effective_skill = skill_dir.resolve() if skill_dir else spec.get("skill_dir")
    copied_skill = False
    if include_skill and effective_skill and effective_skill.is_dir():
        sk_dest = env_dir / "skill"
        if sk_dest.exists():
            shutil.rmtree(sk_dest)
        shutil.copytree(
            effective_skill,
            sk_dest,
            ignore=shutil.ignore_patterns("conversations", "__pycache__", ".git"),
        )
        copied_skill = True

    dockerfile = _build_dockerfile(
        base_image=base_image,
        has_workspace_copy=has_ws_copy,
        include_skill=copied_skill,
        skill_name=spec["skill_name"],
        setup_cmd=spec["setup"],
    )
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    # 3. tests/ (checks.sh + Harbor test.sh wrapper + acceptance.md)
    has_checks = spec["checks_path"].is_file()
    if has_checks:
        shutil.copy2(spec["checks_path"], tests_dir / "checks.sh")
        (tests_dir / "checks.sh").chmod(0o755)
    if spec["acceptance_path"].is_file():
        shutil.copy2(spec["acceptance_path"], tests_dir / "acceptance.md")
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(_build_harbor_test_sh(has_checks), encoding="utf-8")
    test_sh.chmod(0o755)

    # 4. solution/ (oracle patch if reference_workspace is a git repo, plus reference.md)
    has_oracle_patch = False
    ref_ws = spec.get("reference_workspace")
    if ref_ws and ref_ws.is_dir() and (ref_ws / ".git").exists():
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=ref_ws, capture_output=True, text=True)
        if diff.returncode == 0 and diff.stdout.strip():
            (sol_dir / "oracle.patch").write_text(diff.stdout, encoding="utf-8")
            has_oracle_patch = True
    if spec["reference_md_path"].is_file():
        shutil.copy2(spec["reference_md_path"], sol_dir / "reference.md")
    solve_sh = sol_dir / "solve.sh"
    if has_oracle_patch:
        solve_sh.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\ngit apply \"$(dirname \"$0\")/oracle.patch\"\n",
            encoding="utf-8",
        )
    else:
        solve_sh.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\necho 'No automatic oracle patch exported; see solution/reference.md' >&2\nexit 1\n",
            encoding="utf-8",
        )
    solve_sh.chmod(0o755)

    # 5. task.toml + manifest
    (out_dir / "task.toml").write_text(_build_task_toml(spec, include_skill=copied_skill), encoding="utf-8")
    manifest = {
        "schema": "skill_distill_harbor_export_v1",
        "exported_at": _now(),
        "task_id": spec["task_id"],
        "skill_name": spec["skill_name"],
        "source_kind": spec["source_kind"],
        "source_dir": str(spec["source_dir"]),
        "out_dir": str(out_dir),
        "include_skill": copied_skill,
        "has_workspace_copy": has_ws_copy,
        "has_checks": has_checks,
        "has_oracle_patch": has_oracle_patch,
        "files": [
            "task.toml",
            "instruction.md",
            "environment/Dockerfile",
            "tests/test.sh",
            "solution/solve.sh",
        ],
    }
    (out_dir / "harbor_export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_skill_conversations_to_harbor(
    skill_dir: Path,
    out_dataset_dir: Path,
    *,
    include_skill: bool = False,
    base_image: str = "python:3.12-slim",
    copy_workspace: bool = True,
) -> dict[str, Any]:
    """Batch-export every archived conversation under `<skill_dir>/conversations/` into a Harbor dataset."""
    skill_dir = skill_dir.resolve()
    conv_root = skill_dir / "conversations"
    if not conv_root.is_dir():
        raise FileNotFoundError(f"No conversations/ directory found under {skill_dir}")
    conv_dirs = sorted(p for p in conv_root.iterdir() if p.is_dir() and (p / "reproducer.json").is_file())
    if not conv_dirs:
        raise FileNotFoundError(f"No archived conversations with reproducer.json found under {conv_root}")

    out_dataset_dir = out_dataset_dir.resolve()
    out_dataset_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    for cdir in conv_dirs:
        m = export_task_to_harbor(
            cdir,
            out_dataset_dir / _slug(cdir.name),
            skill_dir=skill_dir,
            include_skill=include_skill,
            base_image=base_image,
            copy_workspace=copy_workspace,
        )
        exported.append(m)

    dataset_manifest = {
        "schema": "skill_distill_harbor_dataset_v1",
        "exported_at": _now(),
        "skill_dir": str(skill_dir),
        "include_skill": include_skill,
        "tasks_count": len(exported),
        "tasks": [{"task_id": m["task_id"], "out_dir": m["out_dir"], "has_checks": m["has_checks"]} for m in exported],
    }
    (out_dataset_dir / "dataset.json").write_text(json.dumps(dataset_manifest, indent=2) + "\n", encoding="utf-8")
    return dataset_manifest
