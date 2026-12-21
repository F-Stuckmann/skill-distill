#!/usr/bin/env python3
"""Generic, domain-agnostic auditor for agent memory databanks, token efficiency, and auto-population.

Works on ANY repository with a SQLite/FTS5 memory databank, structured JSON/JSONL records,
automation scripts, and agent skills — with zero domain-specific hardcoding. Optional
repo-specific invariants (canonical tag vocabularies, prompt token budgets, required table
PKs, custom FTS probes, field-sync rules) can be supplied via `--config <json>` (auto-loaded
from `memory/audit_config.json` or `.agents/memory_audit_config.json` if present).

Audits six pillars:
  1. Databank Health & Schema Integrity (tables, PKs, secondary indexes, FTS5 sync triggers,
     side-effect schema writes, generated-docs staleness).
  2. Token Efficiency & Insertion Consistency (JSON prose bloat, oversized unprojected records,
     `view=`/`fields=` projections, WAL incremental `upsert_*` vs. full DB rebuilds).
  3. Retrieval Semantics & CLI Parity (SQLite FTS5 recall probes, JSON `LIKE` scans, outcome
     filtering on best-record queries, CLI exposure of DB query/write functions, optional
     tag-vocabulary drift).
  4. Script & Skill DB-Access Contracts (phantom manifest files referenced in skills, raw
     JSON reads vs. compact CLIs, regex scraping of free-text fields indicating schema gaps).
  5. Work-Tracking & Episodic Coverage (empty episodic/log tables, session-log DB CLI vs.
     raw-JSON bypasses, audit checkpoint watermarks).
  6. Mechanical / Automatic Memory Population (4-tier classification of producer scripts:
     Tier A default-on `--no-save` vs. Tier B opt-in `--persist`/`--log-*` vs. Tier C
     ephemeral producer with 0 DB writes vs. Tier D manual skill prose / non-incremental
     full-rebuild persisters / partial field sync).

Missing inputs stay None / n/a — never fabricated zeros.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHECKPOINT_REL = Path("memory/memory_audit_checkpoints.json")
DEFAULT_CONFIG_CANDIDATES: tuple[str, ...] = (
    "memory/audit_config.json",
    ".agents/memory_audit_config.json",
)

# Generic thresholds (overridable via config["thresholds"])
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "max_notes_share_pct": 35.0,
    "min_notes_bloat_chars": 600,
    "max_single_record_tokens": 2500,
    "max_prompt_tokens": 1800,
}

# Generic naming heuristics for auto-discovery across any domain
PROSE_FIELD_NAMES = frozenset({"notes", "note", "description", "descriptions", "comments", "summary", "prose"})
EPISODIC_TABLE_HINTS = ("attempt", "episode", "event", "history", "run_log", "experiment", "trial", "trace")
INDEX_CANDIDATE_COLS = ("created_at", "updated_at", "timestamp", "parent_id", "median_ms", "score", "latency_ms")
FREE_TEXT_COLS = ("reason", "notes", "message", "summary", "description")
NON_PRODUCER_PREFIXES = ("build_", "render_", "analyze_", "query_", "audit_", "setup_", "prepare_", "export_", "init_", "migrate_", "validate_", "check_")
READ_ONLY_SCRIPT_HINTS = ("query", "inspect", "audit", "render", "build_kb", "analyze", "view", "show", "list")
PERSIST_OPT_IN_FLAGS = ("--persist", "--log-attempt", "--log-run", "--save-db", "--record", "--write-db")
PERSIST_OPT_OUT_FLAGS = ("--no-save", "--no-persist", "--no-log", "--no-db", "--dry-run")
FILE_OUT_FLAGS = ("--out", "--out-json", "--save", "--save-dir", "--output", "--json")
DB_WRITER_PATTERNS = re.compile(r"\b(upsert_\w+|persist_\w+|save_\w+|insert_\w+|log_\w+|record_\w+|build_database)\s*\(")
FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{3,}")
BACKTICK_FILE_RE = re.compile(r"`([A-Za-z0-9_.-]+\.(?:json|ya?ml|toml))`")


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand
    return cur


def _finding(
    severity: str,
    pillar: str,
    code: str,
    message: str,
    *,
    location: str | None = None,
    recommendation: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "severity": severity,
        "pillar": pillar,
        "code": code,
        "message": message,
    }
    if location:
        out["location"] = location
    if recommendation:
        out["recommendation"] = recommendation
    if evidence is not None:
        out["evidence"] = evidence
    return out


def _estimate_tokens(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


def _discover_db_path(repo_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for rel in ("memory/knowledge.db", "data/knowledge.db", "memory/memory.db"):
        cand = repo_root / rel
        if cand.is_file():
            return cand.resolve()
    for base in (repo_root / "memory", repo_root / "data", repo_root / "db"):
        if base.is_dir():
            dbs = sorted(list(base.glob("*.db")) + list(base.glob("*.sqlite")) + list(base.glob("*.sqlite3")))
            if dbs:
                return dbs[0].resolve()
    return (repo_root / "memory" / "knowledge.db").resolve()


def _discover_kb_dir(repo_root: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.resolve() if explicit.is_dir() else None
    for rel in ("kb", "memory_kb", "src/kb", "src/memory", "db"):
        cand = repo_root / rel
        if cand.is_dir() and any(cand.glob("*.py")):
            return cand.resolve()
    return None


def _load_config(repo_root: Path, explicit: Path | None) -> tuple[dict[str, Any], str | None]:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Audit config file not found: {explicit}")
        return json.loads(explicit.read_text(encoding="utf-8")), str(explicit)
    for rel in DEFAULT_CONFIG_CANDIDATES:
        cand = repo_root / rel
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8")), str(cand.relative_to(repo_root))
    return {}, None


def _table_columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return [
        {"cid": r[0], "name": r[1], "type": r[2], "notnull": bool(r[3]), "pk": int(r[5])}
        for r in rows
    ]


def _table_indexes(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    idxs: list[dict[str, Any]] = []
    for row in conn.execute(f'PRAGMA index_list("{table}")').fetchall():
        idx_name = row[1]
        cols = [c[2] for c in conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall()]
        idxs.append({"name": idx_name, "unique": bool(row[2]), "origin": row[3], "columns": cols})
    return idxs


def _parse_def_names(py_path: Path) -> set[str]:
    if not py_path.is_file():
        return set()
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except SyntaxError:
        return set()
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    }


def _import_attr(spec: str, repo_root: Path) -> Any:
    """Import `module.path:attr_name` cleanly with repo_root on sys.path."""
    mod_name, _, attr_name = spec.partition(":")
    if not mod_name or not attr_name:
        raise ValueError(f"Expected 'module:attribute' spec, got {spec!r}")
    added = False
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
        added = True
    try:
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    finally:
        if added and str(repo_root) in sys.path:
            sys.path.remove(str(repo_root))


def _audit_database(
    repo_root: Path,
    db_path: Path,
    config: dict[str, Any],
    findings: list[dict[str, Any]],
    *,
    db_expected: bool = True,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "db_path": str(db_path),
        "exists": db_path.is_file(),
        "tables": {},
        "indexes": {},
        "fts_tables": {},
        "fts_probes": {},
    }
    if not db_path.is_file():
        if db_expected:
            findings.append(
                _finding(
                    "ERROR",
                    "databank_health",
                    "DB_MISSING",
                    f"SQLite databank not found at {db_path}.",
                    location=str(db_path),
                    recommendation="Build or initialize the SQLite databank before running queries.",
                )
            )
        return summary

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        master_rows = conn.execute(
            "SELECT name, type, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        triggers_by_tbl: dict[str, list[str]] = {}
        for r in master_rows:
            if r["type"] == "trigger":
                t_sql = str(r["sql"] or "")
                m_on = re.search(r"\bON\s+([A-Za-z0-9_]+)", t_sql, re.IGNORECASE)
                if m_on:
                    triggers_by_tbl.setdefault(m_on.group(1), []).append(r["name"])

        raw_tables = [r for r in master_rows if r["type"] == "table"]
        real_tables = [
            r
            for r in raw_tables
            if not any(r["name"].endswith(s) for s in ("_data", "_idx", "_docsize", "_config", "_content"))
        ]
        for r in real_tables:
            tbl = r["name"]
            sql_def = str(r["sql"] or "")
            is_fts = "USING FTS5" in sql_def.upper()
            cnt = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
            cols = _table_columns(conn, tbl)
            idxs = _table_indexes(conn, tbl)
            summary["tables"][tbl] = {
                "rows": cnt,
                "is_fts": is_fts,
                "columns": [c["name"] for c in cols],
                "pk": [c["name"] for c in sorted((c for c in cols if c["pk"] > 0), key=lambda x: x["pk"])],
                "triggers": triggers_by_tbl.get(tbl, []),
            }
            summary["indexes"][tbl] = idxs
            if is_fts:
                m_content = re.search(r"content\s*=\s*['\"]([^'\"]+)['\"]", sql_def, re.IGNORECASE)
                base_tbl = m_content.group(1) if m_content else None
                summary["fts_tables"][tbl] = {"rows": cnt, "content_table": base_tbl}

        # 1. Generic episodic table checks (empty rows + missing indexes on common query/sort cols)
        for tbl, info in summary["tables"].items():
            if info["is_fts"]:
                continue
            low = tbl.lower()
            is_episodic = any(h in low for h in EPISODIC_TABLE_HINTS)
            if is_episodic and info["rows"] == 0:
                findings.append(
                    _finding(
                        "WARN",
                        "work_tracking",
                        "EMPTY_EPISODIC_TABLE",
                        f"Episodic/log table `{tbl}` has 0 rows; work performed is not being persisted.",
                        location=str(db_path),
                        recommendation=f"Auto-populate `{tbl}` via incremental upserts from evaluation/benchmark scripts.",
                    )
                )
            # Check secondary indexes for common timestamp/parent/metric columns present on the table
            if is_episodic or info["rows"] >= 50:
                idx_col_sets = [set(ix["columns"]) for ix in summary["indexes"].get(tbl, [])]
                covered_cols: set[str] = set().union(*idx_col_sets) if idx_col_sets else set()
                present_candidates = [c for c in INDEX_CANDIDATE_COLS if c in info["columns"]]
                uncovered = [c for c in present_candidates if c not in covered_cols]
                if uncovered:
                    findings.append(
                        _finding(
                            "WARN",
                            "databank_health",
                            "TABLE_MISSING_INDEXES",
                            f"Table `{tbl}` lacks secondary indexes covering query/sort column(s): {', '.join(uncovered)}.",
                            location=str(db_path),
                            recommendation=f"Add compound SQLite indexes on `{tbl}` covering {', '.join(uncovered)}.",
                            evidence={"table": tbl, "uncovered_columns": uncovered},
                        )
                    )

            # Check external-content FTS sync triggers on mutable/episodic tables
            fts_for_tbl = [ft for ft, finfo in summary["fts_tables"].items() if finfo.get("content_table") == tbl]
            if is_episodic and not fts_for_tbl:
                findings.append(
                    _finding(
                        "INFO",
                        "retrieval_semantics",
                        "EPISODIC_TABLE_NO_FTS",
                        f"Episodic table `{tbl}` has no FTS5 virtual table for full-text search over past work.",
                        location=str(db_path),
                        recommendation=f"Add `{tbl}_fts` with sync triggers so agents can search prior work by concept.",
                    )
                )
            if is_episodic and fts_for_tbl and len(info["triggers"]) < 3:
                findings.append(
                    _finding(
                        "WARN",
                        "databank_health",
                        "FTS_EXTERNAL_CONTENT_NO_SYNC_TRIGGERS",
                        f"External-content FTS5 table `{fts_for_tbl[0]}` on mutable table `{tbl}` lacks INSERT/UPDATE/DELETE sync triggers.",
                        location=str(db_path),
                        recommendation="Add AFTER INSERT/UPDATE/DELETE triggers so incremental upserts keep FTS5 synchronized.",
                    )
                )

        # 2. Optional config-driven required PK / column checks (generic mechanism for any domain!)
        for tbl, req_pk in (config.get("required_table_pks") or {}).items():
            if tbl in summary["tables"]:
                cur_pk = summary["tables"][tbl]["pk"]
                missing_pk = [c for c in req_pk if c not in cur_pk]
                if missing_pk:
                    findings.append(
                        _finding(
                            "ERROR",
                            "schema_gaps",
                            "TABLE_PK_UNDERSPECIFIED",
                            f"Table `{tbl}` primary key is {cur_pk}, missing required regime/scope keys: {', '.join(missing_pk)}.",
                            location=str(db_path),
                            recommendation=f"Key `{tbl}` by `({', '.join(req_pk)})` so distinct regimes never collide or overwrite.",
                            evidence={"table": tbl, "current_pk": cur_pk, "missing_pk": missing_pk},
                        )
                    )

        for tbl, req_cols in (config.get("required_table_columns") or {}).items():
            if tbl in summary["tables"]:
                cur_cols = set(summary["tables"][tbl]["columns"])
                missing_cols = [c for c in req_cols if c not in cur_cols]
                if missing_cols:
                    findings.append(
                        _finding(
                            "WARN",
                            "schema_gaps",
                            "TABLE_MISSING_STRUCTURED_COLUMNS",
                            f"Table `{tbl}` is missing structured columns: {', '.join(missing_cols)}.",
                            location=str(db_path),
                            recommendation=f"Add typed columns ({', '.join(missing_cols)}) to `{tbl}` and its Pydantic/JSON schema.",
                            evidence={"table": tbl, "missing_columns": missing_cols},
                        )
                    )

        for req_tbl in config.get("required_tables") or []:
            if req_tbl not in summary["tables"]:
                findings.append(
                    _finding(
                        "WARN",
                        "schema_gaps",
                        "REQUIRED_TABLE_MISSING",
                        f"Configured expected table `{req_tbl}` does not exist in {db_path.name}.",
                        location=str(db_path),
                        recommendation=f"Create and populate `{req_tbl}` in the DB schema.",
                    )
                )

        # 3. FTS5 recall probes (either config-defined query callable + probes, OR auto-sampled SQL FTS5 health check)
        fts_cfg = config.get("fts_probes")
        if isinstance(fts_cfg, dict) and fts_cfg.get("callable") and fts_cfg.get("terms"):
            try:
                fn = _import_attr(str(fts_cfg["callable"]), repo_root)
                zero_hits: list[str] = []
                for term in fts_cfg["terms"]:
                    hits = fn(query=str(term), limit=5, db_path=db_path)
                    summary["fts_probes"][str(term)] = len(hits)
                    if not hits:
                        zero_hits.append(str(term))
                if zero_hits:
                    findings.append(
                        _finding(
                            "WARN",
                            "retrieval_semantics",
                            "FTS5_ZERO_HIT_PROBES",
                            f"Configured FTS5 queries returned 0 hits for: {', '.join(zero_hits)}.",
                            location=str(fts_cfg["callable"]),
                            recommendation="Add 2-stage AND->OR BM25 fallback, domain synonym expansion, or missing corpus entries.",
                            evidence={"zero_hit_probes": zero_hits},
                        )
                    )
            except Exception as exc:
                summary["fts_probes_error"] = str(exc)
        else:
            # Generic zero-config FTS5 health check: sample a real token from each populated FTS5 table and verify MATCH works
            for fts_tbl, finfo in summary["fts_tables"].items():
                if finfo["rows"] == 0:
                    continue
                row = conn.execute(f'SELECT * FROM "{fts_tbl}" LIMIT 1').fetchone()
                if not row:
                    continue
                sample_tok = None
                for val in tuple(row):
                    if isinstance(val, str):
                        toks = FTS_TOKEN_RE.findall(val)
                        if toks:
                            sample_tok = toks[0]
                            break
                if sample_tok:
                    matched = conn.execute(
                        f'SELECT COUNT(*) FROM "{fts_tbl}" WHERE "{fts_tbl}" MATCH ?',
                        (f'"{sample_tok}"',),
                    ).fetchone()[0]
                    summary["fts_probes"][f"{fts_tbl}:{sample_tok}"] = matched
                    if matched == 0:
                        findings.append(
                            _finding(
                                "ERROR",
                                "retrieval_semantics",
                                "FTS5_INDEX_OUT_OF_SYNC",
                                f"FTS5 table `{fts_tbl}` returned 0 matches for token `{sample_tok}` present in its own row.",
                                location=str(db_path),
                                recommendation=f"Rebuild `{fts_tbl}` (`INSERT INTO {fts_tbl}({fts_tbl}) VALUES('rebuild')`) and add sync triggers.",
                            )
                        )
    finally:
        conn.close()

    return summary


def _audit_data_and_tokens(
    repo_root: Path,
    db_path: Path,
    data_dir: Path,
    config: dict[str, Any],
    thresholds: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "records": {},
        "prompts": {},
        "vocabulary": {},
        "generated_docs": {},
    }

    max_notes_share = float(thresholds["max_notes_share_pct"])
    min_notes_chars = int(thresholds["min_notes_bloat_chars"])
    max_rec_tokens = int(thresholds["max_single_record_tokens"])

    # 1. Generic JSON record audit across data/<subdir>/*.json (skip schemas/)
    entity_ids_by_dir: dict[str, list[str]] = {}
    if data_dir.is_dir():
        for subdir in sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name != "schemas"):
            dir_stats: dict[str, Any] = {}
            entity_ids: list[str] = []
            for jp in sorted(subdir.glob("*.json")):
                try:
                    obj = json.loads(jp.read_text(encoding="utf-8"))
                except Exception as exc:
                    findings.append(
                        _finding(
                            "ERROR",
                            "databank_health",
                            "CORRUPT_DATA_JSON",
                            f"Invalid JSON in `{jp.relative_to(repo_root)}`: {exc}",
                            location=str(jp.relative_to(repo_root)),
                        )
                    )
                    continue
                raw_json = json.dumps(obj)
                raw_chars = len(raw_json)
                est_tok = _estimate_tokens(raw_json)

                # Inspect prose share on dict records
                prose_chars = 0
                max_note = 0
                if isinstance(obj, dict):
                    for key in ("sku_id", "arch", "pattern_id", "paper_id", "id", "name"):
                        if isinstance(obj.get(key), str) and obj[key]:
                            entity_ids.append(obj[key])
                            break
                    for k, v in obj.items():
                        if k.lower() in PROSE_FIELD_NAMES:
                            if isinstance(v, list):
                                lens = [len(str(x)) for x in v]
                                prose_chars += sum(lens)
                                max_note = max(max_note, max(lens, default=0))
                            elif isinstance(v, str):
                                prose_chars += len(v)
                                max_note = max(max_note, len(v))

                prose_share = round(100.0 * prose_chars / max(1, raw_chars), 1)
                rel_p = str(jp.relative_to(repo_root))
                dir_stats[jp.stem] = {
                    "file": rel_p,
                    "est_tokens": est_tok,
                    "prose_chars": prose_chars,
                    "prose_share_pct": prose_share,
                    "max_prose_item_chars": max_note,
                }
                if prose_share > max_notes_share and prose_chars > min_notes_chars:
                    findings.append(
                        _finding(
                            "WARN",
                            "token_efficiency",
                            "DATA_RECORD_PROSE_BLOAT",
                            f"`{rel_p}` stores {prose_share:.1f}% ({prose_chars} chars) in unstructured prose fields.",
                            location=rel_p,
                            recommendation="Extract structured numeric/categorical facts into typed schema fields and keep prose notes concise.",
                            evidence=dir_stats[jp.stem],
                        )
                    )
                if est_tok > max_rec_tokens:
                    findings.append(
                        _finding(
                            "INFO",
                            "token_efficiency",
                            "LARGE_DATA_RECORD",
                            f"`{rel_p}` is ~{est_tok} est. tokens (> {max_rec_tokens}); raw reads will bloat context.",
                            location=rel_p,
                            recommendation="Ensure callers read this record via a projected `view=` CLI/query rather than reading raw JSON.",
                            evidence={"file": rel_p, "est_tokens": est_tok},
                        )
                    )
            metrics["records"][subdir.name] = dir_stats
            entity_ids_by_dir[subdir.name] = entity_ids

    # 2. Optional config-driven vocabulary alignment checks (e.g. pattern tags vs. canonical emitter)
    for vchk in config.get("vocabulary_checks") or []:
        try:
            canon_obj = _import_attr(str(vchk["canonical_attr"]), repo_root)
            attr_field = vchk.get("canonical_item_attr")
            canonical_set = {
                str(getattr(item, attr_field) if attr_field else item) for item in canon_obj
            }
            field_name = str(vchk["record_field"])
            id_field = str(vchk.get("id_field", "id"))
            orphans: dict[str, list[str]] = {}
            total = 0
            for jp in sorted(repo_root.glob(str(vchk["records_glob"]))):
                payload = json.loads(jp.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else [payload]
                for rec in items:
                    total += 1
                    vals = set(rec.get(field_name) or [])
                    diff = sorted(vals - canonical_set)
                    if diff:
                        orphans[str(rec.get(id_field, jp.stem))] = diff
            metrics["vocabulary"][str(vchk["name"])] = {"total": total, "orphans": orphans}
            if orphans:
                findings.append(
                    _finding(
                        "ERROR",
                        "retrieval_semantics",
                        "VOCABULARY_DRIFT",
                        f"Vocabulary check `{vchk['name']}`: {len(orphans)}/{total} records use orphan `{field_name}` values not in `{vchk['canonical_attr']}`.",
                        location=str(vchk["records_glob"]),
                        recommendation=f"Align `{field_name}` to `{vchk['canonical_attr']}` and enforce with a unit test.",
                        evidence={"orphans": orphans},
                    )
                )
        except Exception as exc:
            metrics["vocabulary"][str(vchk.get("name", "unknown"))] = {"error": str(exc)}

    # 3. Optional config-driven prompt token budget checks
    for pchk in config.get("prompt_token_budgets") or []:
        try:
            fn = _import_attr(str(pchk["callable"]), repo_root)
            budget = int(pchk.get("max_tokens", thresholds["max_prompt_tokens"]))
            results = fn(repo_root, db_path) if pchk.get("batch_helper") else {}
            if not pchk.get("batch_helper"):
                # Standard single-item check: pass loaded kwargs or call with db_path
                text = fn(db_path=db_path)
                results = {str(pchk["name"]): _estimate_tokens(str(text))}
            for label, tok in results.items():
                metrics["prompts"][label] = {"est_tokens": tok, "budget": budget}
                if tok > budget:
                    findings.append(
                        _finding(
                            "WARN",
                            "token_efficiency",
                            "PROMPT_TOKEN_BLOAT",
                            f"Rendered prompt `{label}` is ~{tok} tokens (budget <= {budget}).",
                            location=str(pchk["callable"]),
                            recommendation="Project underlying DB records with a compact `view=` before prompt serialization.",
                            evidence={"label": label, "tokens": tok, "budget": budget},
                        )
                    )
        except Exception as exc:
            metrics["prompts"][str(pchk.get("name", "prompt"))] = {"error": str(exc)}

    # 4. Generic generated-docs staleness check (`docs/generated/<subdir>.md`)
    gen_dir = repo_root / "docs" / "generated"
    if gen_dir.is_dir():
        stale_by_doc: dict[str, list[str]] = {}
        for subdir_name, ids in entity_ids_by_dir.items():
            doc_path = gen_dir / f"{subdir_name}.md"
            if not doc_path.is_file():
                continue
            doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
            missing = sorted(
                eid for eid in ids if not eid.startswith("mock_") and f"`{eid}`" not in doc_text and eid not in doc_text
            )
            if missing:
                stale_by_doc[doc_path.name] = missing
        metrics["generated_docs"] = stale_by_doc
        if stale_by_doc:
            findings.append(
                _finding(
                    "WARN",
                    "databank_health",
                    "GENERATED_DOCS_STALE",
                    f"`docs/generated/` is missing records present in `data/`: {stale_by_doc}.",
                    location="docs/generated/",
                    recommendation="Re-render generated Markdown views (e.g. `python3 -m kb render`).",
                    evidence=stale_by_doc,
                )
            )

    return metrics


def _audit_kb_code_efficiency(
    repo_root: Path,
    kb_dir: Path | None,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "kb_dir": str(kb_dir) if kb_dir else None,
        "query_functions": [],
        "cli_subcommands": [],
        "unexposed_queries": [],
    }
    if kb_dir is None or not kb_dir.is_dir():
        return report

    tools_py = kb_dir / "tools.py"
    cli_py = kb_dir / "cli.py"
    db_py = kb_dir / "db.py"

    if tools_py.is_file():
        tools_text = tools_py.read_text(encoding="utf-8")
        all_funcs = sorted(_parse_def_names(tools_py))
        query_funcs = [f for f in all_funcs if f.startswith(("get_", "query_", "search_", "list_", "log_"))]
        report["query_functions"] = query_funcs

        # Check view/field projection support on JSON-blob getters
        blob_getters = re.findall(r"def (get_\w+)\(([^)]*)\).*?json_blob", tools_text, re.DOTALL)
        has_view_param = any(re.search(r"\b(?:view|fields|projection|compact)\b", sig) for _, sig in blob_getters)
        report["has_view_projection"] = has_view_param
        if blob_getters and not has_view_param:
            findings.append(
                _finding(
                    "WARN",
                    "token_efficiency",
                    "NO_VIEW_PROJECTION_IN_KB_TOOLS",
                    f"`{tools_py.relative_to(repo_root)}` returns full `json_blob` payloads with no `view=` / `fields=` projection.",
                    location=str(tools_py.relative_to(repo_root)),
                    recommendation="Add `view='summary'|'header'|'full'` projections so callers avoid loading entire blobs.",
                )
            )

        # Check JSON LIKE full-table scans
        like_hits = re.findall(r"([A-Za-z0-9_]+)\s+LIKE\s+\?", tools_text)
        json_like = [col for col in set(like_hits) if any(tok in col.lower() for tok in ("tag", "class", "label", "list", "json"))]
        report["json_like_scans"] = sorted(json_like)
        if json_like:
            findings.append(
                _finding(
                    "WARN",
                    "retrieval_semantics",
                    "JSON_LIKE_TABLE_SCAN",
                    f"`{tools_py.relative_to(repo_root)}` filters JSON/tag columns via substring `LIKE`: {', '.join(sorted(json_like))}.",
                    location=str(tools_py.relative_to(repo_root)),
                    recommendation="Normalize multi-value tags into indexed SQLite junction tables instead of `LIKE` scans.",
                )
            )

        # Generic outcome-filter check on any `get_best_*` function
        for m_best in re.finditer(r"def (get_best_\w+)\b.*?(?=\ndef |\Z)", tools_text, re.DOTALL):
            fn_name = m_best.group(1)
            fn_body = m_best.group(0)
            if "FROM " in fn_body and "outcome" not in fn_body:
                findings.append(
                    _finding(
                        "ERROR",
                        "retrieval_semantics",
                        "BEST_QUERY_MISSING_OUTCOME_FILTER",
                        f"`{fn_name}()` ranks records without filtering `outcome` (regressed/failed rows can leak into best results).",
                        location=str(tools_py.relative_to(repo_root)),
                        recommendation="Filter passing outcomes explicitly (e.g. `outcome IN ('improved', 'neutral')`) and scope by regime keys.",
                    )
                )

    if cli_py.is_file():
        cli_text = cli_py.read_text(encoding="utf-8")
        subcmds = sorted(set(re.findall(r'add_parser\(\s*["\']([a-z0-9_-]+)["\']', cli_text)))
        report["cli_subcommands"] = subcmds
        referenced = set(re.findall(r"\b((?:get|query|search|list|log)_[a-z_]+)\b", cli_text))
        unexposed = sorted(f for f in report["query_functions"] if f not in referenced)
        report["unexposed_queries"] = unexposed
        if unexposed:
            findings.append(
                _finding(
                    "WARN",
                    "retrieval_semantics",
                    "KB_TOOLS_UNEXPOSED_IN_CLI",
                    f"Query functions in `{tools_py.relative_to(repo_root)}` not exposed in CLI: {', '.join(unexposed)}.",
                    location=str(cli_py.relative_to(repo_root)),
                    recommendation="Expose these query/write functions as CLI subcommands so agents never need inline SQL/Python.",
                    evidence={"unexposed": unexposed, "cli_subcommands": subcmds},
                )
            )

    if db_py.is_file():
        db_text = db_py.read_text(encoding="utf-8")
        db_funcs = _parse_def_names(db_py)
        has_upserts = any(f.startswith(("upsert_", "insert_")) for f in db_funcs)
        report["has_incremental_upserts"] = has_upserts
        if not has_upserts:
            findings.append(
                _finding(
                    "WARN",
                    "token_efficiency",
                    "NO_INCREMENTAL_UPSERTS",
                    f"`{db_py.relative_to(repo_root)}` only supports full DB rebuilds; no incremental `upsert_*` API exists.",
                    location=str(db_py.relative_to(repo_root)),
                    recommendation="Add WAL-mode incremental `upsert_*` helpers for O(1) consistent updates.",
                )
            )
        m_build = re.search(r"def build_database\b.*?(?=\ndef |\Z)", db_text, re.DOTALL)
        if m_build and re.search(r"^\s+export_json_schemas\(", m_build.group(0), re.MULTILINE):
            if "if export_schemas" not in m_build.group(0):
                findings.append(
                    _finding(
                        "WARN",
                        "databank_health",
                        "BUILD_DB_SIDE_EFFECT_SCHEMA_WRITE",
                        "`build_database()` unconditionally rewrites JSON Schema files on every runtime DB build.",
                        location=str(db_py.relative_to(repo_root)),
                        recommendation="Gate schema export behind `export_schemas: bool = False` and expose an explicit CLI command.",
                    )
                )

    return report


def _audit_mechanical_population_and_contracts(
    repo_root: Path,
    scripts_dir: Path,
    skills_dir: Path,
    kb_dir: Path | None,
    config: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generic Pillar 4 + Pillar 6 auditor: mechanical auto-population, schema gaps, and skill contracts."""
    out: dict[str, Any] = {
        "producer_scripts": {},
        "persister_functions": {},
        "regex_scraping_sites": [],
        "skills_audited": {},
    }

    # Collect all Python source files across the repo (excluding .git/.venv/tests/runs/skills) for phantom-file & persister scans
    code_files: list[Path] = []
    for scan_dir in (scripts_dir, kb_dir, repo_root / "loop", repo_root / "src"):
        if scan_dir and scan_dir.is_dir():
            for p in sorted(scan_dir.rglob("*.py")):
                if "__pycache__" not in p.parts and "tests" not in p.parts:
                    code_files.append(p)
    combined_code_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in code_files)

    # 1. Classify every script in scripts_dir on the 4-tier Mechanical Population Ladder
    if scripts_dir.is_dir():
        for sp in sorted(scripts_dir.glob("*.py")):
            if sp.name.startswith("_"):
                continue
            text = sp.read_text(encoding="utf-8", errors="replace")
            flags = sorted(set(re.findall(r'add_argument\(\s*["\'](--[a-zA-Z0-9_-]+)["\']', text)))
            writers = sorted(set(DB_WRITER_PATTERNS.findall(text)))
            # Exclude read-only bootstrap `if not db_path.is_file(): build_database(...)`
            non_bootstrap_writers: list[str] = []
            for w in writers:
                if w == "build_database":
                    # Check if build_database is called outside an `if not ...is_file():` guard
                    if re.search(r"def (?:save_|persist_|write_|update_)\w+.*?build_database\(", text, re.DOTALL):
                        non_bootstrap_writers.append(w)
                else:
                    non_bootstrap_writers.append(w)

            has_opt_in = any(f in flags for f in PERSIST_OPT_IN_FLAGS)
            has_opt_out = any(f in flags for f in PERSIST_OPT_OUT_FLAGS)
            has_file_out = any(f in flags for f in FILE_OUT_FLAGS)

            # Determine if this script is a measurement/evaluation/benchmark/report producer
            stem = sp.stem.lower()
            is_non_producer = stem.startswith(NON_PRODUCER_PREFIXES) or any(h in stem for h in READ_ONLY_SCRIPT_HINTS)
            # Exception: report/bench/probe/profile/calibrate/eval/sweep scripts that output structured JSON ARE producers
            is_producer_name = any(
                k in stem for k in ("bench", "probe", "profile", "sweep", "calibrate", "roofline", "eval", "measure", "train", "score")
            )
            is_producer = is_producer_name or (has_file_out and not is_non_producer)
            if not is_producer:
                continue

            if non_bootstrap_writers and (has_opt_out or not has_opt_in):
                tier = "A_auto_default_on"
            elif non_bootstrap_writers and has_opt_in:
                tier = "B_opt_in_only"
            else:
                tier = "C_ephemeral_producer"

            uses_full_rebuild_writer = "build_database" in non_bootstrap_writers and not any(
                w.startswith("upsert_") for w in non_bootstrap_writers
            )

            rel_s = str(sp.relative_to(repo_root))
            out["producer_scripts"][sp.name] = {
                "path": rel_s,
                "tier": tier,
                "writers": non_bootstrap_writers,
                "opt_in_flags": [f for f in flags if f in PERSIST_OPT_IN_FLAGS],
                "opt_out_flags": [f for f in flags if f in PERSIST_OPT_OUT_FLAGS],
                "file_out_flags": [f for f in flags if f in FILE_OUT_FLAGS],
                "uses_full_rebuild_writer": uses_full_rebuild_writer,
            }

            if tier == "B_opt_in_only":
                findings.append(
                    _finding(
                        "WARN",
                        "mechanical_auto_population",
                        "SCRIPT_OPT_IN_PERSISTENCE",
                        f"Producer script `{rel_s}` only persists to DB when opt-in flag ({', '.join(out['producer_scripts'][sp.name]['opt_in_flags'])}) is passed; default runs drop verified results.",
                        location=rel_s,
                        recommendation="Make mechanical persistence default-on with an explicit `--no-save` / `--no-persist` opt-out for dry-runs.",
                        evidence=out["producer_scripts"][sp.name],
                    )
                )
            elif tier == "C_ephemeral_producer":
                findings.append(
                    _finding(
                        "WARN",
                        "mechanical_auto_population",
                        "PRODUCER_SCRIPT_NO_AUTO_POPULATE",
                        f"Producer script `{rel_s}` computes structured outputs ({', '.join(out['producer_scripts'][sp.name]['file_out_flags']) or 'stdout'}) with 0 DB/memory write paths.",
                        location=rel_s,
                        recommendation="Wire `{rel}` into an existing WAL `upsert_*` writer (or add a schema table) with default-on persistence + `--no-save`.".format(rel=rel_s),
                        evidence=out["producer_scripts"][sp.name],
                    )
                )
            if uses_full_rebuild_writer:
                findings.append(
                    _finding(
                        "WARN",
                        "mechanical_auto_population",
                        "NON_INCREMENTAL_PERSISTER",
                        f"Script `{rel_s}` persists updates via full `build_database()` instead of an incremental WAL `upsert_*`.",
                        location=rel_s,
                        recommendation="Replace full `build_database()` calls inside persistence helpers with WAL `upsert_*`.",
                    )
                )

    # 2. Scan core modules (`loop/`, `src/`) for non-incremental persisters and free-text regex scraping
    for cf in code_files:
        if kb_dir and kb_dir in cf.parents:
            continue
        text = cf.read_text(encoding="utf-8", errors="replace")
        rel_c = str(cf.relative_to(repo_root))

        # Check `def persist_*` / `def save_*` calling full `build_database(`
        for m in re.finditer(r"def ((?:persist|save)_\w+)\b.*?(?=\ndef |\nclass |\Z)", text, re.DOTALL):
            fn_name, body = m.group(1), m.group(0)
            calls_full = "build_database(" in body
            calls_upsert = bool(re.search(r"\bupsert_\w+\(", body))
            out["persister_functions"][f"{rel_c}:{fn_name}"] = {
                "calls_build_database": calls_full,
                "calls_upsert": calls_upsert,
            }
            if calls_full and not calls_upsert and (cf.parent != scripts_dir or cf.name not in out["producer_scripts"]):
                findings.append(
                    _finding(
                        "WARN",
                        "mechanical_auto_population",
                        "NON_INCREMENTAL_PERSISTER",
                        f"Persister `{rel_c}:{fn_name}()` invokes full `build_database()` instead of incremental WAL `upsert_*`.",
                        location=rel_c,
                        recommendation=f"Add/use a WAL `upsert_*` helper inside `{fn_name}()`.",
                    )
                )

        # Generic schema-gap detector: regex scraping key="value" out of free-text DB columns (`reason`, `notes`, etc.)
        # without reading a typed structured attribute first.
        scrape_re = re.compile(r"""re\.(?:search|findall)\(r?['"][a-zA-Z_]+=.*?['"],\s*(reason|notes|message|summary)\b""")
        if scrape_re.search(text):
            # Ignore when the file already reads structured `hypothesis` / `diff_summary` first as primary path
            reads_typed_first = bool(re.search(r"""\.get\(\s*['"](?:hypothesis|diff_summary)['"]\s*\)""", text))
            if not reads_typed_first:
                out["regex_scraping_sites"].append(rel_c)
                findings.append(
                    _finding(
                        "WARN",
                        "schema_gaps",
                        "REGEX_SCRAPING_FREE_TEXT_COLUMN",
                        f"`{rel_c}` scrapes structured key=value fields out of a free-text column via regex instead of reading typed schema columns.",
                        location=rel_c,
                        recommendation="Promote scraped attributes into typed columns on the DB table/schema.",
                    )
                )

    # 3. Optional config-driven partial auto-sync & domain code checks
    for srule in config.get("partial_sync_rules") or []:
        fpath = repo_root / str(srule["file"])
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        m_fn = re.search(rf"def {re.escape(str(srule['function']))}\b.*?(?=\ndef |\Z)", txt, re.DOTALL)
        if not m_fn:
            continue
        body = m_fn.group(0)
        missing_synced = [fld for fld in srule.get("expected_synced_fields", []) if fld not in body]
        if missing_synced:
            findings.append(
                _finding(
                    "WARN",
                    "mechanical_auto_population",
                    "PARTIAL_AUTO_SYNC",
                    f"`{srule['file']}:{srule['function']}()` persists nested measurements but fails to mechanically sync top-level field(s): {', '.join(missing_synced)}.",
                    location=str(srule["file"]),
                    recommendation=f"Mechanically populate {', '.join(missing_synced)} inside `{srule['function']}()` so no manual JSON edit is needed.",
                    evidence={"function": srule["function"], "missing_synced_fields": missing_synced},
                )
            )

    for crule in config.get("code_invariant_checks") or []:
        fpath = repo_root / str(crule["file"])
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        if re.search(str(crule["forbidden_regex"]), txt):
            findings.append(
                _finding(
                    str(crule.get("severity", "ERROR")),
                    str(crule.get("pillar", "script_db_access")),
                    str(crule["code"]),
                    str(crule["message"]),
                    location=str(crule["file"]),
                    recommendation=crule.get("recommendation"),
                )
            )

    # 4. Generic Skill <-> DB contract audit across all workspace skills
    if skills_dir.is_dir():
        for sdir in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            skill_md = sdir / "SKILL.md"
            if not skill_md.is_file():
                continue
            md_files = [skill_md]
            if (sdir / "references").is_dir():
                md_files.extend(sorted((sdir / "references").glob("*.md")))
            combined = "\n".join(mf.read_text(encoding="utf-8", errors="replace") for mf in md_files)

            # A. Phantom manifest file check (generic across any domain!)
            phantom_files: list[str] = []
            if sdir.name != "memory-kb-audit":
                for fname in sorted(set(BACKTICK_FILE_RE.findall(combined))):
                    # Skip common generic example/output/config filenames that live outside code or are user-created
                    if fname in ("package.json", "tsconfig.json", "pyproject.toml", "plugin.json", "skills.json", "plugins.json", "hooks.json", "mcp_config.json", "reproducer.json"):
                        continue
                    if any(fname.startswith(pfx) for pfx in ("tmp", "out", "example", "sample", "algo_eval", "profile", "shootout", "pareto", "concept", "bw", "cases", "tiers", "microarch", "session")):
                        continue
                    # Check if the file exists anywhere in repo OR is referenced in any code file
                    exists_in_repo = any(repo_root.rglob(fname))
                    if not exists_in_repo and fname not in combined_code_text:
                        phantom_files.append(fname)

            # B. Manual DB/data update instructions for automatable measurements
            manual_update_hits: list[str] = []
            if sdir.name != "memory-kb-audit":
                for i, ln in enumerate(skill_md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if re.search(
                        r"(?:Update|Edit|Persist\s+any|Manually\s+(?:update|edit|copy))\s+[^`]*`data/[^`]+\.json`",
                        ln,
                        re.IGNORECASE,
                    ):
                        manual_update_hits.append(f"L{i}: {ln.strip()}")

            # C. Raw data JSON reading instruction
            raw_read_hits = bool(
                sdir.name != "memory-kb-audit"
                and re.search(r"\b(?:Read|cat)\s+`data/[a-zA-Z0-9_/-]+\.json`", combined)
                and not re.search(r"\*\*never\*\*\s+`?cat\s+data/", combined, re.IGNORECASE)
            )

            out["skills_audited"][sdir.name] = {
                "phantom_files": phantom_files,
                "manual_data_update_lines": manual_update_hits,
                "instructs_raw_data_read": raw_read_hits,
                "uses_kb_cli": bool(re.search(r"-m\s+kb\b|audit_specs\.py", combined)),
            }

            if phantom_files:
                findings.append(
                    _finding(
                        "ERROR",
                        "script_db_access",
                        "SKILL_PHANTOM_CONTRACT_FILE",
                        f"Skill `{sdir.name}` references manifest file(s) `{', '.join(phantom_files)}` that no script or module reads/writes.",
                        location=f".agents/skills/{sdir.name}/SKILL.md",
                        recommendation="Replace phantom manifest references with a live DB readiness/query CLI.",
                        evidence={"phantom_files": phantom_files},
                    )
                )
            if manual_update_hits:
                findings.append(
                    _finding(
                        "WARN",
                        "mechanical_auto_population",
                        "SKILL_MANUAL_DB_UPDATE_FOR_AUTOMATABLE_DATA",
                        f"Skill `{sdir.name}` instructs manual edits to `data/*.json` ({len(manual_update_hits)} line(s)) for measurements scripts can auto-populate.",
                        location=f".agents/skills/{sdir.name}/SKILL.md",
                        recommendation="Make the underlying measurement script auto-persist (default-on + `--no-save`) and remove manual JSON edit steps.",
                        evidence={"lines": manual_update_hits},
                    )
                )
            if raw_read_hits:
                findings.append(
                    _finding(
                        "WARN",
                        "token_efficiency",
                        "SKILL_READS_RAW_DATA_DIRECTLY",
                        f"Skill `{sdir.name}` instructs reading raw `data/*.json` files directly instead of querying projected CLI views.",
                        location=f".agents/skills/{sdir.name}/SKILL.md",
                        recommendation="Use compact projected CLI views (`--view roofline`/`summary`/`header`) to save input tokens.",
                    )
                )

    return out


def _audit_session_log(
    session_path: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    if not session_path.is_file():
        findings.append(
            _finding(
                "ERROR",
                "work_tracking",
                "SESSION_LOG_NOT_FOUND",
                f"Requested session log not found: {session_path}",
                location=str(session_path),
            )
        )
        return {"path": str(session_path), "exists": False}

    kb_cli_calls = 0
    raw_data_reads = 0
    log_attempt_calls = 0
    total_lines = 0

    for line in session_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        total_lines += 1
        if re.search(r"\b-m\s+kb\b|audit_specs\.py", line):
            kb_cli_calls += 1
        if re.search(r"data/[A-Za-z0-9_/-]+\.json", line) and ("read_file" in line or '"cat ' in line):
            raw_data_reads += 1
        if any(tok in line for tok in ("--log-attempt", "log-attempt", "--persist", "upsert_")):
            log_attempt_calls += 1

    res = {
        "path": str(session_path),
        "exists": True,
        "lines": total_lines,
        "kb_cli_calls": kb_cli_calls,
        "raw_data_reads": raw_data_reads,
        "db_write_calls": log_attempt_calls,
    }
    if kb_cli_calls == 0 and raw_data_reads > 0:
        findings.append(
            _finding(
                "WARN",
                "token_efficiency",
                "SESSION_READ_RAW_DATA_NO_KB_CLI",
                f"Session log read raw `data/*.json` {raw_data_reads}x with 0 compact KB CLI queries.",
                location=str(session_path),
                recommendation="Prefer projected CLI views (`--view summary`/`roofline`) over raw JSON reads.",
                evidence=res,
            )
        )
    if log_attempt_calls == 0 and total_lines >= 20:
        findings.append(
            _finding(
                "INFO",
                "work_tracking",
                "SESSION_ZERO_DB_WRITES",
                f"Session log ({total_lines} lines) had 0 persisted DB write / logging calls.",
                location=str(session_path),
                recommendation="Enable default-on auto-persistence in producer scripts so work persists automatically across compactions.",
            )
        )
    return res


def _load_checkpoints(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": "memory_audit_checkpoints_v1", "audits": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _record_checkpoint(
    path: Path,
    *,
    repo_root: Path,
    counts: dict[str, int],
    note: str,
    session_log: str | None = None,
) -> dict[str, Any]:
    data = _load_checkpoints(path)
    entry = {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "counts": counts,
        "session_log": session_log,
        "note": note,
    }
    data.setdefault("audits", []).append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return entry


def _infer_sql_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "TEXT"
    if all(isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "REAL"
    return "TEXT"


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}" if cleaned else "records"
    return cleaned


def _evaluate_greenfield_databank(
    repo_root: Path,
    data_dir: Path,
    scripts_dir: Path,
    session_log: Path | None,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically evaluate whether a repo with no DB should create one and propose schemas."""
    skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "runs", ".skill", "dist", "build"}
    candidate_roots = [
        p for p in (
            data_dir,
            repo_root / "results",
            repo_root / "benchmarks",
            repo_root / "datasets",
            repo_root / "configs",
            repo_root / "memory",
        )
        if p.is_dir()
    ]
    # Collect structured data files (bounded for speed)
    grouped_files: dict[str, list[Path]] = {}
    structured_files: list[Path] = []
    seen_paths: set[Path] = set()
    for base in candidate_roots:
        for p in sorted(base.rglob("*")):
            if len(structured_files) >= 120:
                break
            if not p.is_file() or p in seen_paths:
                continue
            rel_parts = set(p.relative_to(repo_root).parts)
            if rel_parts & skip_dirs:
                continue
            if p.suffix.lower() not in (".json", ".jsonl", ".csv", ".yaml", ".yml"):
                continue
            if p.name in ("package.json", "package-lock.json", "tsconfig.json", "audit_config.json"):
                continue
            seen_paths.add(p)
            structured_files.append(p)
            rel_parent = str(p.parent.relative_to(repo_root))
            grouped_files.setdefault(rel_parent, []).append(p)

    # Scan candidate producer / measurement scripts
    producer_candidates: list[dict[str, Any]] = []
    script_dirs = [d for d in (scripts_dir, repo_root / "tools") if d.is_dir()]
    for sdir in script_dirs:
        for sp in sorted(sdir.glob("*.py")):
            if sp.name.startswith(NON_PRODUCER_PREFIXES) or sp.name.startswith("test_"):
                continue
            txt = sp.read_text(encoding="utf-8", errors="replace")
            flags = [fl for fl in FILE_OUT_FLAGS if fl in txt]
            writes_struct = bool(re.search(r"\b(json\.dump|csv\.writer|write_text|jsonl)\b", txt))
            is_eval_or_bench = bool(re.search(r"(bench|eval|calibrat|profil|measur|sweep|collect|scrape|probe|score|metric)", sp.name + " " + txt[:600], re.I))
            if flags or writes_struct or is_eval_or_bench:
                producer_candidates.append(
                    {
                        "script": str(sp.relative_to(repo_root)),
                        "out_flags": flags,
                        "writes_structured": writes_struct,
                        "measurement_like": is_eval_or_bench,
                    }
                )

    # Scan optional session log for repeated data reads, ad-hoc reparsing, or iterative runs
    session_signals = {"repeated_data_reads": 0, "adhoc_reparse_calls": 0, "iterative_eval_calls": 0}
    if session_log is not None and session_log.is_file():
        for ln in session_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            if re.search(r"\.(?:json|jsonl|csv|ya?ml)\b", ln) and any(k in ln for k in ("read_file", "cat ", "open(", "json.load")):
                session_signals["repeated_data_reads"] += 1
            if re.search(r"\b(?:jq|python3?\s+-c|awk)\b", ln) and re.search(r"\.(?:json|jsonl|csv)\b", ln):
                session_signals["adhoc_reparse_calls"] += 1
            if re.search(r"\b(bench|eval|profile|calibrate|pytest|unittest|sweep)\b", ln, re.I):
                session_signals["iterative_eval_calls"] += 1

    # Infer candidate entity schemas from JSON/JSONL file groups
    id_hints = ("id", "name", "slug", "key", "arch", "env", "task", "model", "version", "sku", "service", "target")
    schema_possibilities: list[dict[str, Any]] = []
    total_records_sampled = 0

    for rel_parent, files in sorted(grouped_files.items()):
        records: list[dict[str, Any]] = []
        for fp in files[:15]:
            try:
                if fp.suffix.lower() == ".json":
                    raw = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(raw, dict):
                        records.append(raw)
                    elif isinstance(raw, list):
                        records.extend(r for r in raw[:25] if isinstance(r, dict))
                elif fp.suffix.lower() == ".jsonl":
                    for raw_ln in fp.read_text(encoding="utf-8", errors="replace").splitlines()[:25]:
                        if not raw_ln.strip():
                            continue
                        obj = json.loads(raw_ln)
                        if isinstance(obj, dict):
                            records.append(obj)
            except Exception:
                continue
        if not records:
            continue
        total_records_sampled += len(records)
        key_values: dict[str, list[Any]] = {}
        for rec in records:
            for k, v in rec.items():
                key_values.setdefault(str(k), []).append(v)

        tbl_name = _sanitize_ident(Path(rel_parent).name if rel_parent != "." else files[0].stem)
        pk_cols: list[str] = []
        typed_cols: list[dict[str, str]] = []
        fts_cols: list[str] = []

        for k, vals in sorted(key_values.items()):
            kl = k.lower()
            is_scalar = all(v is None or isinstance(v, (str, int, float, bool)) for v in vals)
            col_name = _sanitize_ident(k)
            if is_scalar and (kl == "id" or kl.endswith("_id") or kl in id_hints):
                if len(pk_cols) < 3 and col_name not in pk_cols:
                    pk_cols.append(col_name)
            if kl in PROSE_FIELD_NAMES or kl in FREE_TEXT_COLS or "hypothesis" in kl:
                if col_name not in fts_cols:
                    fts_cols.append(col_name)
            sql_t = _infer_sql_type(vals) if is_scalar else "TEXT"
            typed_cols.append({"name": col_name, "type": sql_t})

        if not pk_cols:
            pk_cols = ["record_id"]
            if all(c["name"] != "record_id" for c in typed_cols):
                typed_cols.insert(0, {"name": "record_id", "type": "TEXT"})

        col_defs = [f"{c['name']} {c['type']}" for c in typed_cols[:12]]
        col_defs.append("json_blob TEXT NOT NULL")
        col_defs.append(f"PRIMARY KEY ({', '.join(pk_cols)})")
        ddl = f"CREATE TABLE IF NOT EXISTS {tbl_name} ({', '.join(col_defs)});"
        schema_possibilities.append(
            {
                "table": tbl_name,
                "kind": "entity_spec",
                "source_dir": rel_parent,
                "sample_files": len(files),
                "records_sampled": len(records),
                "candidate_pk": pk_cols,
                "typed_columns": typed_cols[:12],
                "fts_columns": fts_cols,
                "ddl_sketch": ddl,
            }
        )

    # Propose episodic runs/experiments table whenever iterative producers or runs exist
    has_episodic_need = bool(producer_candidates) or session_signals["iterative_eval_calls"] >= 3
    if has_episodic_need:
        schema_possibilities.append(
            {
                "table": "episodes",
                "kind": "episodic_log",
                "source_dir": "memory/playbook.jsonl",
                "sample_files": 0,
                "records_sampled": 0,
                "candidate_pk": ["episode_id"],
                "typed_columns": [
                    {"name": "episode_id", "type": "TEXT"},
                    {"name": "task_id", "type": "TEXT"},
                    {"name": "scope_key", "type": "TEXT"},
                    {"name": "parent_id", "type": "TEXT"},
                    {"name": "artifact_hash", "type": "TEXT"},
                    {"name": "outcome", "type": "TEXT"},
                    {"name": "primary_metric", "type": "REAL"},
                    {"name": "hypothesis", "type": "TEXT"},
                    {"name": "reason", "type": "TEXT"},
                    {"name": "created_at", "type": "TEXT"},
                ],
                "fts_columns": ["hypothesis", "reason"],
                "ddl_sketch": (
                    "CREATE TABLE IF NOT EXISTS episodes ("
                    "episode_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, scope_key TEXT, "
                    "parent_id TEXT, artifact_hash TEXT, outcome TEXT NOT NULL, "
                    "primary_metric REAL, hypothesis TEXT, reason TEXT, created_at TEXT NOT NULL);"
                ),
            }
        )

    # Transparent scoring for worth_creating
    score = 0
    reasons: list[str] = []
    if len(structured_files) >= 2 or total_records_sampled >= 3:
        score += 2
        reasons.append(f"{len(structured_files)} structured data file(s) ({total_records_sampled} sampled record(s)) can be indexed for compact CLI projections.")
    elif len(structured_files) == 1:
        score += 1
        reasons.append("1 structured data file detected; watch for growth into multi-record specs.")
    if producer_candidates:
        score += 2
        reasons.append(f"{len(producer_candidates)} producer/measurement script(s) can auto-persist verified outputs via Tier-A WAL upserts (--no-save opt-out).")
    if session_signals["repeated_data_reads"] >= 2 or session_signals["adhoc_reparse_calls"] >= 1:
        score += 2
        reasons.append(
            f"Session log shows repeated structured data reads ({session_signals['repeated_data_reads']}x) "
            f"or ad-hoc reparsing ({session_signals['adhoc_reparse_calls']}x)."
        )
    if session_signals["iterative_eval_calls"] >= 3:
        score += 1
        reasons.append(f"Session log shows {session_signals['iterative_eval_calls']} iterative eval/benchmark calls that benefit from episodic lineage tracking.")

    if score >= 4:
        worth = "high"
        findings.append(
            _finding(
                "INFO",
                "greenfield_databank",
                "GREENFIELD_DATABANK_RECOMMENDED",
                f"No SQLite databank detected, but greenfield evaluation recommends creating one (score={score}/7, {len(schema_possibilities)} candidate table(s), {len(producer_candidates)} auto-population script(s)).",
                recommendation="Scaffold memory/knowledge.db + compact query CLI + Tier-A WAL upserts using references/new-flow-setup.md.",
                evidence={"score": score, "worth_creating": worth, "tables": [s["table"] for s in schema_possibilities]},
            )
        )
    elif score >= 2:
        worth = "medium"
        findings.append(
            _finding(
                "INFO",
                "greenfield_databank",
                "GREENFIELD_DATABANK_OPTIONAL",
                f"No SQLite databank detected; creating a lightweight databank is optional (score={score}/7, {len(schema_possibilities)} candidate table(s)).",
                recommendation="Adopt a minimal SQLite+FTS5 index if runs/specs will accumulate across multiple sessions (see references/new-flow-setup.md).",
                evidence={"score": score, "worth_creating": worth, "tables": [s["table"] for s in schema_possibilities]},
            )
        )
    else:
        worth = "low"
        findings.append(
            _finding(
                "INFO",
                "greenfield_databank",
                "GREENFIELD_DATABANK_NOT_NEEDED",
                f"No SQLite databank detected and low persistence signal (score={score}/7); a dedicated databank is likely unnecessary overhead right now.",
                recommendation="Keep task stateless until repeated multi-session artifacts or measurement scripts emerge.",
                evidence={"score": score, "worth_creating": worth},
            )
        )

    return {
        "worth_creating": worth,
        "score": score,
        "max_score": 7,
        "reasons": reasons,
        "structured_files_count": len(structured_files),
        "records_sampled": total_records_sampled,
        "producer_candidates": producer_candidates,
        "session_signals": session_signals,
        "schema_possibilities": schema_possibilities,
    }


def run_audit(
    repo_root: Path,
    *,
    db_path: Path | None = None,
    data_dir: Path | None = None,
    kb_dir: Path | None = None,
    skills_dir: Path | None = None,
    scripts_dir: Path | None = None,
    config_path: Path | None = None,
    session_log: Path | None = None,
) -> dict[str, Any]:
    root = repo_root.resolve()
    config, loaded_cfg_path = _load_config(root, config_path)
    thresholds = {**DEFAULT_THRESHOLDS, **(config.get("thresholds") or {})}

    eff_db = _discover_db_path(root, db_path)
    eff_data = (data_dir if data_dir is not None else root / "data").resolve()
    eff_kb = _discover_kb_dir(root, kb_dir)
    eff_skills = (skills_dir if skills_dir is not None else root / ".agents" / "skills").resolve()
    eff_scripts = (scripts_dir if scripts_dir is not None else root / "scripts").resolve()

    db_expected = bool(
        db_path is not None
        or eff_kb is not None
        or loaded_cfg_path is not None
        or (config.get("required_tables") or [])
    )
    if eff_db.is_file():
        databank_mode = "existing_db"
    elif db_expected:
        databank_mode = "missing_expected_db"
    else:
        databank_mode = "greenfield_evaluation"

    findings: list[dict[str, Any]] = []
    db_summary = _audit_database(root, eff_db, config, findings, db_expected=db_expected)
    data_summary = _audit_data_and_tokens(root, eff_db, eff_data, config, thresholds, findings)
    kb_code_summary = _audit_kb_code_efficiency(root, eff_kb, findings)
    mech_summary: dict[str, Any] = {"producer_scripts": {}, "skills": {}}
    greenfield_eval: dict[str, Any] | None = None

    if databank_mode == "greenfield_evaluation":
        greenfield_eval = _evaluate_greenfield_databank(root, eff_data, eff_scripts, session_log, findings)
    else:
        mech_summary = _audit_mechanical_population_and_contracts(
            root, eff_scripts, eff_skills, eff_kb, config, findings
        )
    session_summary = (
        _audit_session_log(session_log, findings)
        if (session_log is not None and databank_mode != "greenfield_evaluation")
        else (
            {"path": str(session_log), "exists": session_log.is_file(), "mode": "greenfield_signal_scan"}
            if session_log is not None
            else None
        )
    )

    sev_counts = {"ERROR": 0, "WARN": 0, "INFO": 0}
    for f in findings:
        sev = f["severity"]
        sev_counts[sev] = sev_counts.get(sev, 0) + 1

    return {
        "schema": "memory_kb_audit_v2",
        "databank_mode": databank_mode,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(root),
        "config_path": loaded_cfg_path,
        "ok": sev_counts["ERROR"] == 0,
        "counts": sev_counts,
        "findings": findings,
        "database": db_summary,
        "data_and_tokens": data_summary,
        "kb_code": kb_code_summary,
        "mechanical_population_and_contracts": mech_summary,
        "greenfield_evaluation": greenfield_eval,
        "session_log": session_summary,
    }


def format_audit_one_liner(report: dict[str, Any]) -> str:
    """Compact one-line summary for orchestrators such as `distill.py evidence`."""
    mode = report.get("databank_mode") or ("existing_db" if (report.get("database") or {}).get("exists") else "greenfield_evaluation")
    if mode == "greenfield_evaluation":
        gf = report.get("greenfield_evaluation") or {}
        worth = gf.get("worth_creating", "n/a")
        n_tbl = len(gf.get("schema_possibilities") or [])
        n_prod = len(gf.get("producer_candidates") or [])
        return f"kb=greenfield(worth={worth}, schemas={n_tbl}, producers={n_prod})"
    c = report.get("counts") or {}
    return f"kb={mode}(E={c.get('ERROR', 0)} W={c.get('WARN', 0)} I={c.get('INFO', 0)})"


def render_markdown(report: dict[str, Any], *, for_agent: bool = False) -> str:
    c = report["counts"]
    status = "PASS" if report["ok"] else "FAIL"
    mode = report.get("databank_mode", "existing_db")
    lines = [
        f"# Memory Databank, Token-Efficiency & Auto-Population Audit — **{status}**",
        "",
        f"- **Audited at:** `{report['audited_at']}`",
        f"- **Mode:** `{mode}`",
        f"- **DB path:** `{report['database']['db_path']}` (exists=`{report['database']['exists']}`)",
        f"- **Config:** `{report.get('config_path') or 'none (pure generic mode)'}`",
        f"- **Findings:** `{c['ERROR']}` ERROR | `{c['WARN']}` WARN | `{c['INFO']}` INFO",
        "",
    ]

    gf = report.get("greenfield_evaluation")
    if gf:
        lines.extend([
            "## 1. Greenfield Databank Opportunity Evaluation (No Existing DB)",
            "",
            f"- **Worth Creating:** **`{gf['worth_creating'].upper()}`** (score `{gf['score']}/{gf['max_score']}`)",
            f"- **Signals:** `{gf['structured_files_count']}` structured data file(s), `{gf['records_sampled']}` sampled record(s), `{len(gf['producer_candidates'])}` producer script candidate(s)",
        ])
        for r in gf.get("reasons") or []:
            lines.append(f"  - {r}")
        lines.append("")
        schemas = gf.get("schema_possibilities") or []
        if schemas:
            lines.extend([
                "### Candidate Schema Possibilities",
                "",
                "| Table | Kind | Source | Candidate PK | FTS5 Columns |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for s in schemas:
                pk_s = ", ".join(s.get("candidate_pk") or []) or "—"
                fts_s = ", ".join(s.get("fts_columns") or []) or "—"
                lines.append(f"| `{s['table']}` | `{s['kind']}` | `{s['source_dir']}` | `{pk_s}` | `{fts_s}` |")
            lines.append("")
            lines.append("```sql")
            for s in schemas:
                lines.append(s["ddl_sketch"])
            lines.append("```")
            lines.append("")
        prods = gf.get("producer_candidates") or []
        if prods:
            lines.extend([
                "### Candidate Tier-A Auto-Population Scripts",
                "",
            ])
            for p in prods[:12]:
                fl = ", ".join(p.get("out_flags") or []) or "none"
                lines.append(f"- `{p['script']}` (out_flags=`{fl}`, structured_writes=`{p['writes_structured']}`)")
            lines.append("")

    tables = report["database"].get("tables") or {}
    if tables:
        lines.extend([
            "## 1. Databank Table Snapshot",
            "",
            "| Table | Rows | Primary Key | Secondary Indexes |",
            "| :--- | ---: | :--- | :--- |",
        ])
        for tname, info in sorted(tables.items()):
            pk_s = ", ".join(info["pk"]) or "—"
            idxs = report["database"].get("indexes", {}).get(tname, [])
            idx_s = "; ".join(f"{ix['name']}({','.join(ix['columns'])})" for ix in idxs) or "—"
            lines.append(f"| `{tname}` | {info['rows']} | `{pk_s}` | `{idx_s}` |")
        lines.append("")

    producers = report["mechanical_population_and_contracts"].get("producer_scripts") or {}
    if producers:
        lines.extend([
            "## 2. Mechanical Auto-Population Ladder (Producer Scripts)",
            "",
            "| Script | Tier | DB/Data Writers | Persistence Flags |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for sname, pinfo in sorted(producers.items()):
            w_s = ", ".join(pinfo["writers"]) or "none"
            fl_s = ", ".join(pinfo["opt_out_flags"] or pinfo["opt_in_flags"] or pinfo["file_out_flags"]) or "—"
            lines.append(f"| `{sname}` | `{pinfo['tier']}` | `{w_s}` | `{fl_s}` |")
        lines.append("")

    prompts = report["data_and_tokens"].get("prompts") or {}
    if prompts:
        lines.extend([
            "## 3. Prompt Token Budgets",
            "",
            "| Prompt | Est. Tokens | Budget | Status |",
            "| :--- | ---: | ---: | :---: |",
        ])
        for label, pinfo in sorted(prompts.items()):
            if "est_tokens" in pinfo:
                st = "PASS" if pinfo["est_tokens"] <= pinfo["budget"] else "OVER"
                lines.append(f"| `{label}` | {pinfo['est_tokens']} | {pinfo['budget']} | `{st}` |")
        lines.append("")

    lines.extend(["## 4. Findings (Prioritized)", ""])
    if not report["findings"]:
        lines.append("- No issues found across schema, token efficiency, retrieval, mechanical population, or skill contracts.")
    else:
        order = {"ERROR": 0, "WARN": 1, "INFO": 2}
        for f in sorted(report["findings"], key=lambda x: (order.get(x["severity"], 9), x["pillar"], x["code"])):
            loc = f" (`{f['location']}`)" if f.get("location") else ""
            rec = f" — **Fix:** {f['recommendation']}" if f.get("recommendation") else ""
            lines.append(f"- **[{f['severity']}] `{f['code']}`** ({f['pillar']}){loc}: {f['message']}{rec}")
    if for_agent:
        lines.extend(["", "## Teacher Agent Next Action", ""])
        if mode == "greenfield_evaluation":
            worth = (gf or {}).get("worth_creating", "low")
            if worth in ("high", "medium"):
                lines.append(
                    f"Greenfield databank opportunity is `{worth}`. Review the candidate SQLite/FTS5 schema sketches above "
                    "and follow `memory-kb-audit/references/new-flow-setup.md` to decide whether to add a lightweight databank "
                    "plus Tier-A auto-population before finalizing the distilled workflow."
                )
            else:
                lines.append("Greenfield databank opportunity is `low`; keep the workflow stateless and skip DB scaffolding.")
        else:
            lines.append(
                "Fix all ERROR findings first, then promote Tier B/C producer scripts to Tier A default-on WAL upserts "
                "(`--no-save` opt-out) and eliminate raw `data/*.json` reads in skills before scaling trials."
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root (auto-detected if omitted).")
    parser.add_argument("--db", type=Path, default=None, help="Override path to SQLite databank.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override declarative JSON data directory (default: data/).")
    parser.add_argument("--kb-dir", type=Path, default=None, help="Override KB Python package directory (auto-detected if omitted).")
    parser.add_argument("--skills", type=Path, default=None, help="Override workspace skills directory (default: .agents/skills).")
    parser.add_argument("--scripts-dir", type=Path, default=None, help="Override scripts directory (default: scripts/).")
    parser.add_argument("--config", type=Path, default=None, help="Optional declarative audit_config.json for domain-specific invariants.")
    parser.add_argument("--session-log", type=Path, default=None, help="Optional session transcript JSONL to audit live DB access.")
    parser.add_argument("--checkpoint-file", type=Path, default=None, help="Path to audit checkpoint JSON file.")
    parser.add_argument("--show-checkpoints", action="store_true", help="Print recorded memory audit checkpoints and exit.")
    parser.add_argument("--record-checkpoint", action="store_true", help="Append this audit result to the checkpoint log.")
    parser.add_argument("--note", default="", help="Short note saved when --record-checkpoint is passed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional file path to write Markdown/JSON report.")
    parser.add_argument("--for-agent", action="store_true", help="Append concise teacher-agent next-action routing.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")
    parser.add_argument("--fail-on-error", action="store_true", help="Exit 1 if any ERROR-severity finding is present.")
    args = parser.parse_args(argv)

    repo_root = (args.repo_root.resolve() if args.repo_root else find_repo_root())
    ckpt_path = (args.checkpoint_file.resolve() if args.checkpoint_file else (repo_root / DEFAULT_CHECKPOINT_REL))

    if args.show_checkpoints:
        data = _load_checkpoints(ckpt_path)
        sys.stdout.write(json.dumps(data, indent=2) + "\n")
        return 0

    report = run_audit(
        repo_root,
        db_path=args.db,
        data_dir=args.data_dir,
        kb_dir=args.kb_dir,
        skills_dir=args.skills,
        scripts_dir=args.scripts_dir,
        config_path=args.config,
        session_log=args.session_log,
    )

    if args.record_checkpoint:
        _record_checkpoint(
            ckpt_path,
            repo_root=repo_root,
            counts=report["counts"],
            note=args.note or "memory-kb-audit run",
            session_log=str(args.session_log) if args.session_log else None,
        )

    rendered = (json.dumps(report, indent=2) + "\n") if args.json else render_markdown(report, for_agent=bool(args.for_agent))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)

    if args.fail_on_error and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
