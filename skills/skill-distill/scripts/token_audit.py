#!/usr/bin/env python3
"""Compatibility shim delegating to the standalone `token-audit` mini-skill script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TARGET = Path(__file__).resolve().parent.parent.parent / "token-audit" / "scripts" / "token_audit.py"
_SPEC = importlib.util.spec_from_file_location("_token_audit_impl", _TARGET)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

audit_session = _MOD.audit_session
format_audit_one_liner = _MOD.format_audit_one_liner
render_audit_markdown = _MOD.render_audit_markdown
main = _MOD.main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
