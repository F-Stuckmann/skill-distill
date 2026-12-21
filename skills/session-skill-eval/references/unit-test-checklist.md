# Mandatory Unit-Testing Checklist for Skill & Script Updates

Every update produced by `session-skill-eval` must pass all three verification
layers before you report completion.

---

## Layer 1: Static & Live-CLI Skill Contract Gate (`validate_skill.py`)

Run the bundled validator against the updated skill directory:

```bash
python3 ./scripts/validate_skill.py \
  <target_skill_dir> \
  --max-lines 220
```

Pass `--forbid <token>` for any domain-specific leak tokens that must never
appear in the skill (for example, SKU-specific constants or task-specific
filenames in an empty-start skill).

`validate_skill.py` enforces:
1. Valid YAML frontmatter (`name` matches directory slug; `description` >= 40
   chars and specifies when to activate).
2. `SKILL.md` length `<= --max-lines` (default `220`).
3. Every relative Markdown link `./...` in `SKILL.md` and `references/*.md`
   resolves inside the skill directory to an existing, non-empty file.
4. Every script and `-m <module>` referenced in `SKILL.md` bash blocks exists,
   exits `0` on `--help`, and accepts **every `--flag` documented in `SKILL.md`**.
5. Zero leaked home paths (`/Users/<user>/`, `/home/<user>/`, `C:\Users\<user>\`),
   API keys, or `--forbid` tokens (ignoring archived `conversations/`).

---

## Layer 2: Deterministic Script & Core Unit Tests (`tests/test_*.py`)

For every script or core module you created or upgraded from session findings,
write deterministic offline `unittest` tests:

| Change Type | Required Unit Tests |
| :--- | :--- |
| **New CLI script** | 1. `--help` exits `0` and exposes all documented flags.<br>2. Happy-path end-to-end execution with mocked driver/runner or temporary fixture files (both Markdown and `--json` output).<br>3. Fail-clear error handling on missing files, malformed inputs, or invalid flags (non-zero exit code + clear message, no silent fallback). |
| **Upgraded existing script** | 1. Backwards-compatible behavior on existing flags.<br>2. Regression test reproducing the **exact session failure** (e.g., timeout triggers per-item triage, spill gate fails closed yet still renders diagnostics, single-run extraction avoids duplicate dispatch). |
| **Derived metrics / reporting** | 1. Exact numeric check with transparent formula fields.<br>2. Honest `None`/`n/a` check when optional counters, denominators, or token fields are missing (`0` denominators or absent fields MUST yield `None`, never `0.0` or `1.0`). |
| **Skill-specific contract test** | Keep or add `tests/test_<skill_slug>_skill.py` calling `validate_skill()` plus any skill-specific invariants (required workflow sections, forbidden leaks, mocked end-to-end CLI chain). |

### Minimal `unittest` Skill Contract Skeleton

```python
import unittest
from pathlib import Path
import importlib.util

SKILL_DIR = Path(__file__).resolve().parent.parent
VALIDATOR = SKILL_DIR.parent / "session-skill-eval" / "scripts" / "validate_skill.py"
spec = importlib.util.spec_from_file_location("validate_skill", VALIDATOR)
validate_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validate_mod)


class MySkillContractTest(unittest.TestCase):
    def test_skill_passes_contract_validator(self) -> None:
        res = validate_mod.validate_skill(
            REPO_ROOT / ".agents/skills/<target_skill>",
            repo_root=REPO_ROOT,
            max_lines=220,
        )
        self.assertTrue(res["ok"], res["errors"])
```

---

## Layer 3: Full Suite Execution & Honest Reporting

1. Run the new/updated unit tests and the target skill's contract tests:
   ```bash
   python3 -m unittest tests/test_<updated_area>.py tests/test_<target_skill>_skill.py
   ```
2. Run affected generic core and target-driver contract tests (per `AGENTS.md`).
3. Inspect `git status` and `git diff --stat` to ensure no stray temporary
   files or private logs were left in the repository.
4. Report exact commands run and exact pass/fail counts. Never claim "all tests
   pass" if any test failed or was skipped; distinguish new regressions (must
   be fixed) from verified pre-existing environment issues.
