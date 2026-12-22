#!/usr/bin/env python3
"""Domain-agnostic exclusive-resource FIFO lease & overlap audit verifier for skill-distill.

Use this when parallel student trials share a single physical resource (e.g. a GPU,
accelerator, embedded board, or shared test rig) that must never be benchmarked concurrently.

Features:
  - Strict mutual exclusion via `fcntl.flock` + live-PID FIFO `.ticket` queue.
  - Process-tree re-entrancy via `SKILL_DISTILL_LOCK_TOKEN` (nested helper commands inherit lease).
  - Optional inter-tenant handoff cooldown (`--cooldown <sec>`) when switching workspaces.
  - Per-trial wait-time logging to `SKILL_DISTILL_WAIT_LOG` (or `AGENT_LOOP_GPU_WAIT_LOG`) so
    `distill.py` credits queue wait time against trial timeouts and computes `active_wall_seconds`.
  - Host-wide append-only `<lock_dir>/<resource>.usage.jsonl` ledger + `--verify-log` overlap
    auditor and top-N longest-lease anomaly reporter.

Usage:
  resource_lock.py --resource gpu0 --tool bench --cooldown 2.0 -- python3 my_bench.py
  resource_lock.py --status [--lock-dir DIR] [--resource gpu0]
  resource_lock.py --verify-log [--lock-dir DIR] [--resource gpu0] [--since EPOCH] [--top 5] [--json]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pwd
import re
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "default").strip()) or "default"


def resolve_lock_dir(explicit: str | Path | None = None) -> Path:
    raw = str(explicit or "").strip() or (
        os.environ.get("SKILL_DISTILL_LOCK_DIR")
        or os.environ.get("AGENT_LOOP_GPU_LOCK_DIR")
        or ""
    ).strip()
    if raw:
        p = Path(raw)
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (KeyError, AttributeError):
        real_home = Path.home()
    cand = real_home / ".local" / "state" / "skill-distill" / "resource-locks"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    except OSError:
        fb = Path.cwd() / ".skill_distill_locks"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _prune_stale_tickets(qdir: Path) -> list[Path]:
    live: list[Path] = []
    if not qdir.is_dir():
        return live
    for p in sorted(qdir.glob("*.ticket")):
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            pid = int(meta.get("pid") or 0)
        except Exception:
            pid = 0
        if pid and _pid_alive(pid):
            live.append(p)
        else:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
    return live


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, sort_keys=True) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


class ExclusiveResourceLease:
    """Context manager acquiring an exclusive FIFO lease on `<lock_dir>/<resource>`."""

    def __init__(
        self,
        resource: str = "default",
        *,
        lock_dir: str | Path | None = None,
        tool: str = "cmd",
        workspace: str | None = None,
        cooldown_s: float = 0.0,
        poll_s: float = 0.05,
        timeout_s: float | None = None,
    ) -> None:
        self.resource = _safe_name(resource)
        self.lock_dir = resolve_lock_dir(lock_dir)
        self.tool = tool
        self.workspace = workspace or os.environ.get("WORKSPACE") or os.getcwd()
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.poll_s = max(0.01, float(poll_s))
        self.timeout_s = timeout_s
        self._lock_fd: int | None = None
        self._ticket: Path | None = None
        self._token: str = ""
        self._inherited: bool = False
        self._prev_env_token: str | None = None
        self.acquired_at: float = 0.0
        self.wait_s: float = 0.0
        self.handoff_cooldown_s: float = 0.0

    def _paths(self) -> tuple[Path, Path, Path, Path]:
        base = self.lock_dir / self.resource
        return (
            self.lock_dir / f"{self.resource}.lock",
            self.lock_dir / f"{self.resource}.queue",
            self.lock_dir / f"{self.resource}.owner.json",
            self.lock_dir / f"{self.resource}.usage.jsonl",
        )

    def __enter__(self) -> "ExclusiveResourceLease":
        env_tok = os.environ.get("SKILL_DISTILL_LOCK_TOKEN") or ""
        lock_f, qdir, owner_f, _ = self._paths()
        if env_tok and owner_f.is_file():
            try:
                owner = json.loads(owner_f.read_text(encoding="utf-8"))
                if owner.get("token") == env_tok and _pid_alive(int(owner.get("pid") or 0)):
                    self._inherited = True
                    self._token = env_tok
                    self.acquired_at = time.time()
                    return self
            except Exception:
                pass

        qdir.mkdir(parents=True, exist_ok=True)
        t_req = time.monotonic()
        ticket_name = f"{time.time_ns():020d}_{os.getpid()}_{uuid.uuid4().hex[:6]}.ticket"
        self._ticket = qdir / ticket_name
        self._ticket.write_text(
            json.dumps({"pid": os.getpid(), "tool": self.tool, "workspace": self.workspace, "at": time.time()}),
            encoding="utf-8",
        )
        fd = os.open(str(lock_f), os.O_RDWR | os.O_CREAT, 0o644)
        self._lock_fd = fd
        try:
            while True:
                live = _prune_stale_tickets(qdir)
                is_head = (not live) or (live[0].name == ticket_name)
                if is_head:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        pass
                if self.timeout_s is not None and (time.monotonic() - t_req) >= self.timeout_s:
                    raise TimeoutError(f"timed out after {self.timeout_s}s waiting for resource '{self.resource}'")
                time.sleep(self.poll_s)

            self.wait_s = round(max(0.0, time.monotonic() - t_req), 4)
            # Check inter-tenant handoff cooldown
            if self.cooldown_s > 0.0 and owner_f.is_file():
                try:
                    prev = json.loads(owner_f.read_text(encoding="utf-8"))
                    prev_ws = str(prev.get("workspace") or "")
                    prev_rel = float(prev.get("released_at") or 0.0)
                    if prev_ws and prev_ws != self.workspace and prev_rel > 0:
                        rem_cd = self.cooldown_s - (time.time() - prev_rel)
                        if rem_cd > 0:
                            time.sleep(rem_cd)
                            self.handoff_cooldown_s = round(rem_cd, 4)
                except Exception:
                    pass

            self.acquired_at = time.time()
            self._token = uuid.uuid4().hex
            self._prev_env_token = os.environ.get("SKILL_DISTILL_LOCK_TOKEN")
            os.environ["SKILL_DISTILL_LOCK_TOKEN"] = self._token
            owner_f.write_text(
                json.dumps(
                    {
                        "state": "BUSY",
                        "token": self._token,
                        "pid": os.getpid(),
                        "tool": self.tool,
                        "workspace": self.workspace,
                        "acquired_at": self.acquired_at,
                    }
                ),
                encoding="utf-8",
            )
            if self._ticket:
                self._ticket.unlink(missing_ok=True)
                self._ticket = None
            return self
        except Exception:
            if self._ticket:
                self._ticket.unlink(missing_ok=True)
                self._ticket = None
            os.close(fd)
            self._lock_fd = None
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._inherited:
            return
        released_at = time.time()
        held_s = round(max(0.0, released_at - self.acquired_at), 4)
        _, _, owner_f, usage_f = self._paths()
        rec = {
            "resource": self.resource,
            "acquired_at": round(self.acquired_at, 6),
            "released_at": round(released_at, 6),
            "pid": os.getpid(),
            "tool": self.tool,
            "workspace": self.workspace,
            "held_s": held_s,
            "wait_s": self.wait_s,
            "handoff_cooldown_s": self.handoff_cooldown_s,
            "total_overhead_s": round(self.wait_s + self.handoff_cooldown_s, 4),
        }
        try:
            _append_jsonl(usage_f, rec)
        except OSError:
            pass
        wait_log = (os.environ.get("SKILL_DISTILL_WAIT_LOG") or os.environ.get("AGENT_LOOP_GPU_WAIT_LOG") or "").strip()
        if wait_log:
            try:
                _append_jsonl(Path(wait_log), rec)
            except OSError:
                pass
        try:
            owner_f.write_text(
                json.dumps(
                    {
                        "state": "IDLE",
                        "token": "",
                        "pid": 0,
                        "tool": self.tool,
                        "workspace": self.workspace,
                        "released_at": released_at,
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        if self._prev_env_token is None:
            os.environ.pop("SKILL_DISTILL_LOCK_TOKEN", None)
        else:
            os.environ["SKILL_DISTILL_LOCK_TOKEN"] = self._prev_env_token
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None


def verify_usage_log(
    lock_dir: Path,
    resource: str = "default",
    *,
    since: float | None = None,
    top_n: int = 5,
    epsilon_s: float = 0.002,
) -> dict[str, Any]:
    """Audit `<lock_dir>/<resource>.usage.jsonl` for overlapping leases and longest-lease anomalies."""
    res_name = _safe_name(resource)
    usage_f = Path(lock_dir) / f"{res_name}.usage.jsonl"
    if not usage_f.is_file():
        return {
            "ok": True,
            "resource": res_name,
            "log": str(usage_f),
            "leases": 0,
            "overlaps": [],
            "workspaces": {},
            "top_longest": [],
            "note": "usage log not found (no leases recorded yet)",
        }

    records: list[dict[str, Any]] = []
    for raw in usage_f.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        acq = float(rec.get("acquired_at") or 0.0)
        rel = float(rec.get("released_at") or acq)
        if since is not None and rel < since:
            continue
        records.append(rec)

    records.sort(key=lambda r: (float(r.get("acquired_at") or 0.0), float(r.get("released_at") or 0.0)))
    overlaps: list[dict[str, Any]] = []
    by_ws: dict[str, dict[str, Any]] = defaultdict(lambda: {"leases": 0, "held_s": 0.0, "wait_s": 0.0, "cooldown_s": 0.0, "tools": set()})

    prev: dict[str, Any] | None = None
    for rec in records:
        acq = float(rec.get("acquired_at") or 0.0)
        rel = float(rec.get("released_at") or acq)
        if prev is not None:
            prev_rel = float(prev.get("released_at") or 0.0)
            if acq + epsilon_s < prev_rel:
                overlaps.append(
                    {
                        "overlap_s": round(prev_rel - acq, 4),
                        "prev_pid": prev.get("pid"),
                        "prev_ws": prev.get("workspace"),
                        "prev_released_at": prev_rel,
                        "curr_pid": rec.get("pid"),
                        "curr_ws": rec.get("workspace"),
                        "curr_acquired_at": acq,
                    }
                )
        if prev is None or rel >= float(prev.get("released_at") or 0.0):
            prev = rec
        ws = str(rec.get("workspace") or "unknown")
        w = by_ws[ws]
        w["leases"] += 1
        w["held_s"] += float(rec.get("held_s") or max(0.0, rel - acq))
        w["wait_s"] += float(rec.get("wait_s") or 0.0)
        w["cooldown_s"] += float(rec.get("handoff_cooldown_s") or 0.0)
        if rec.get("tool"):
            w["tools"].add(str(rec["tool"]))

    ws_out = {
        ws: {
            "leases": w["leases"],
            "held_s": round(w["held_s"], 3),
            "wait_s": round(w["wait_s"], 3),
            "cooldown_s": round(w["cooldown_s"], 3),
            "tools": sorted(w["tools"]),
        }
        for ws, w in sorted(by_ws.items())
    }
    top_longest = sorted(
        records,
        key=lambda r: float(r.get("held_s") or (float(r.get("released_at") or 0.0) - float(r.get("acquired_at") or 0.0))),
        reverse=True,
    )[: max(0, int(top_n))]

    return {
        "ok": len(overlaps) == 0,
        "resource": res_name,
        "log": str(usage_f),
        "leases": len(records),
        "workspaces_count": len(ws_out),
        "held_s": round(sum(w["held_s"] for w in ws_out.values()), 3),
        "waited_s": round(sum(w["wait_s"] for w in ws_out.values()), 3),
        "overlaps": overlaps,
        "workspaces": ws_out,
        "top_longest": [
            {
                "held_s": round(float(r.get("held_s") or 0.0), 3),
                "wait_s": round(float(r.get("wait_s") or 0.0), 3),
                "tool": r.get("tool"),
                "pid": r.get("pid"),
                "workspace": r.get("workspace"),
                "acquired_at": r.get("acquired_at"),
            }
            for r in top_longest
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock-dir", default=None, help="Shared lock directory (default: SKILL_DISTILL_LOCK_DIR or ~/.local/state/skill-distill/resource-locks)")
    ap.add_argument("--resource", default="default", help="Logical resource name (e.g. gpu0, dev0, default)")
    ap.add_argument("--tool", default="cmd", help="Tool label recorded in usage log")
    ap.add_argument("--cooldown", type=float, default=0.0, help="Inter-tenant handoff cooldown seconds")
    ap.add_argument("--status", action="store_true", help="Print current lock owner and queue depth")
    ap.add_argument("--verify-log", action="store_true", help="Verify zero overlapping leases and print top-N longest leases")
    ap.add_argument("--since", type=float, default=None, help="Only include leases released at/after UNIX epoch timestamp")
    ap.add_argument("--top", type=int, default=5, help="Number of longest leases to display in --verify-log")
    ap.add_argument("--json", action="store_true", help="Emit JSON output for --status or --verify-log")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute under the exclusive lease (after `--`)")
    args = ap.parse_args(argv)

    ldir = resolve_lock_dir(args.lock_dir)
    res_name = _safe_name(args.resource)

    if args.status:
        owner_f = ldir / f"{res_name}.owner.json"
        qdir = ldir / f"{res_name}.queue"
        owner = json.loads(owner_f.read_text(encoding="utf-8")) if owner_f.is_file() else {"state": "IDLE"}
        if owner.get("state") == "BUSY" and not _pid_alive(int(owner.get("pid") or 0)):
            owner["state"] = "STALE_IDLE"
        qlen = len(_prune_stale_tickets(qdir))
        info = {"lock_dir": str(ldir), "resource": res_name, "state": owner.get("state", "IDLE"), "queue": qlen, "owner": owner}
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Resource Lock Dir: {ldir}\n  {res_name}: {info['state']}  queue={qlen}")
        return 0

    if args.verify_log:
        rep = verify_usage_log(ldir, res_name, since=args.since, top_n=args.top)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            verdict = "PASS" if rep["ok"] else "FAIL"
            print(f"Resource Usage Audit [{res_name}]: {verdict} ({len(rep['overlaps'])} overlaps)")
            print(f"  log: {rep['log']}")
            print(f"  leases={rep['leases']}  workspaces={rep.get('workspaces_count', 0)}  held={rep.get('held_s', 0)}s  waited={rep.get('waited_s', 0)}s")
            for ov in rep["overlaps"][:5]:
                print(f"  [OVERLAP {ov['overlap_s']}s] prev_pid={ov['prev_pid']} vs curr_pid={ov['curr_pid']}")
            if rep["top_longest"]:
                print(f"  top {len(rep['top_longest'])} longest leases:")
                for item in rep["top_longest"]:
                    print(f"    - held={item['held_s']}s wait={item['wait_s']}s tool={item['tool']} ws={item['workspace']}")
        return 0 if rep["ok"] else 1

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("provide --status, --verify-log, or a command after `--`")

    with ExclusiveResourceLease(res_name, lock_dir=ldir, tool=args.tool, cooldown_s=args.cooldown):
        proc = subprocess.run(cmd)
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
