# Codex OAuth Persona Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone local MatrAIx lab that uses the current host Codex OAuth session for pinned `persona-codex` Docker runs and blind-tests matched personas against shuffled and no-persona controls.

**Architecture:** Keep the pinned MatrAIx/Harbor runtime unchanged and add a small `tools.persona_backtest` control plane. `prepare` commits to separate labels and emits label-free shared-survey tasks plus three pinned Harbor arms; `run` launches those jobs through the upstream Codex adapter; `score` reads decision artifacts only after execution and produces calibrated metrics and a policy gate.

**Tech Stack:** Python 3.12, `uv`, PyYAML, Harbor, Docker, Codex CLI 0.145.0, pytest, POSIX shell, Hugging Face `hf` CLI.

## Global Constraints

- Work only in `/Users/ted/matraix-lab`; add no Komission import, service, database, deployment, or configuration.
- Preserve upstream base `3202a0bf6134776735c4ab4d50de79be8c6a5e8b` as an ancestor of the implementation branch.
- Pin Persona 1M to `74f1edf9c9d024e6d3e412c3fda0efccfb2029c7`.
- Use `CODEX_FORCE_AUTH_JSON=1` and absolute `CODEX_AUTH_JSON_PATH=$HOME/.codex/auth.json`; do not add OpenClaw.
- Use `persona-codex` for matched/shuffled arms and upstream `codex` for the no-persona arm.
- Every trial uses `openai/gpt-5.6-sol`, `reasoning_effort: ultra`, and Codex `version: 0.145.0`.
- Install the root, `packages/playground`, `packages/harbor-langsmith`, and `packages/rewardkit` as editable packages under Python 3.12.
- The run phase must have no label path, label value, or answer-bearing environment variable.
- Never coerce a missing or malformed response to any option; record it as invalid.
- `score` returns `0` for PASS, `2` for HOLD, and `3` for FAIL and always writes `allowed_use` and `blocked_use`.
- Implement tests before production code and commit each green task with `--no-verify`.

---

### Task 1: Pin and install the standalone lab

**Files:**
- Create: `configs/persona-backtest/lock.json`
- Create: `scripts/setup_persona_lab.sh`
- Modify: `.gitignore`
- Test: `tests/persona_backtest/test_setup_contract.py`

**Interfaces:**
- Consumes: current Git checkout, Docker, `uv`, `codex`, `$HOME/.codex/auth.json`.
- Produces: `.venv`, pinned Persona 1M release, and `configs/persona-backtest/lock.json` consumed by `prepare`, `run`, and the OAuth smoke.

- [ ] **Step 1: Write the failing setup-contract test**

```python
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_lab_lock_and_setup_commands_are_exact() -> None:
    lock = json.loads((ROOT / "configs/persona-backtest/lock.json").read_text())
    assert lock == {
        "schema_version": "1.0",
        "upstream_base_sha": "3202a0bf6134776735c4ab4d50de79be8c6a5e8b",
        "persona_1m_repo": "MatrAIx2026/MatrAIx_Persona_1M",
        "persona_1m_revision": "74f1edf9c9d024e6d3e412c3fda0efccfb2029c7",
        "python": "3.12",
        "codex_cli": "0.145.0",
        "model": "openai/gpt-5.6-sol",
        "reasoning_effort": "ultra",
    }
    script = (ROOT / "scripts/setup_persona_lab.sh").read_text()
    for required in (
        "uv venv --python 3.12",
        "uv pip install --python .venv/bin/python -e .",
        "-e packages/playground",
        "-e packages/harbor-langsmith",
        "-e packages/rewardkit",
        "--revision \"$PERSONA_REVISION\"",
        "scripts/smoke_codex_oauth.sh",
    ):
        assert required in script
```

- [ ] **Step 2: Run the test and observe the missing files**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_setup_contract.py -q`
Expected: FAIL because the lock and setup script do not exist.

- [ ] **Step 3: Add the exact lock and setup flow**

Write `lock.json` exactly as asserted. Implement `setup_persona_lab.sh` with this ordered core:

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
UPSTREAM_SHA="3202a0bf6134776735c4ab4d50de79be8c6a5e8b"
PERSONA_REVISION="74f1edf9c9d024e6d3e412c3fda0efccfb2029c7"
test "$(git merge-base "$UPSTREAM_SHA" HEAD)" = "$UPSTREAM_SHA"
docker info >/dev/null
test "$(codex --version)" = "codex-cli 0.145.0"
test -s "$HOME/.codex/auth.json"
uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python pytest pytest-asyncio httpx \
  -e packages/playground -e packages/harbor-langsmith -e packages/rewardkit
uvx --from huggingface-hub==0.36.0 hf download \
  MatrAIx2026/MatrAIx_Persona_1M \
  --repo-type dataset --revision "$PERSONA_REVISION" \
  --local-dir persona/datasets/matraix-persona-1m/release
printf '%s\n' "$PERSONA_REVISION" > \
  persona/datasets/matraix-persona-1m/release/.lab-revision
test -f persona/datasets/matraix-persona-1m/release/persona_codes.schema.json
find persona/datasets/matraix-persona-1m/release/data \
  -name 'persona-1m-*.parquet' -print -quit | grep -q .
bash scripts/smoke_codex_oauth.sh
```

Add `/persona-backtest-runs/` and `/sealed-labels/` to `.gitignore`.

- [ ] **Step 4: Run contract and shell syntax tests**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_setup_contract.py -q`
Expected: `1 passed`.  
Run: `bash -n scripts/setup_persona_lab.sh`  
Expected: exit `0`.

- [ ] **Step 5: Commit the green setup contract**

```bash
git add .gitignore configs/persona-backtest/lock.json \
  scripts/setup_persona_lab.sh tests/persona_backtest/test_setup_contract.py
git commit --no-verify -m "build: pin standalone persona lab runtime"
```

### Task 2: Define strict inputs, manifests, reports, and CLI

**Files:**
- Create: `tools/__init__.py`
- Create: `tools/persona_backtest/__init__.py`
- Create: `tools/persona_backtest/__main__.py`
- Create: `tools/persona_backtest/cli.py`
- Create: `tools/persona_backtest/models.py`
- Test: `tests/persona_backtest/test_cli.py`
- Test: `tests/persona_backtest/test_models.py`
- Test data: `tests/persona_backtest/fixtures/cases.yaml`
- Test data: `tests/persona_backtest/fixtures/labels.json`
- Test data: `tests/persona_backtest/fixtures/personas/*.yaml`

**Interfaces:**
- Consumes: cases YAML and labels JSON defined in the design spec.
- Produces: `CasesSpec`, `LabelsSpec`, `RunManifest`, `DecisionReport`, `load_cases(Path)`, `load_labels(Path)`, and `main(argv: list[str] | None) -> int`.

- [ ] **Step 1: Write schema and command-dispatch tests**

```python
from pathlib import Path
import pytest
from tools.persona_backtest.cli import build_parser
from tools.persona_backtest.models import load_cases, load_labels

FIXTURES = Path(__file__).parent / "fixtures"


def test_fixture_contracts_join_on_experiment_case_and_options() -> None:
    cases = load_cases(FIXTURES / "cases.yaml")
    labels = load_labels(FIXTURES / "labels.json", cases)
    assert cases.experiment_id == labels.experiment_id == "fixture-v1"
    assert [case.case_id for case in cases.cases] == ["case-a", "case-b"]
    assert all(len(case.matched_personas) == 4 for case in cases.cases)


@pytest.mark.parametrize("command", ["prepare", "run", "score"])
def test_cli_exposes_only_three_phases(command: str) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args([command, "--help"])
    assert raised.value.code == 0
```

Use four minimal valid persona YAML files per case. Use the label-only count
`987654321` as the isolation sentinel, never in cases or personas.

- [ ] **Step 2: Run focused tests and observe import failures**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_models.py tests/persona_backtest/test_cli.py -q`
Expected: FAIL because `tools.persona_backtest` does not exist.

- [ ] **Step 3: Implement immutable dataclasses and strict loaders**

Use these exact public shapes in `models.py`:

```python
@dataclass(frozen=True)
class OptionSpec:
    option_id: str
    label: str


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    context: str
    question: str
    options: tuple[OptionSpec, ...]
    matched_personas: tuple[Path, ...]


@dataclass(frozen=True)
class CasesSpec:
    schema_version: str
    experiment_id: str
    cases: tuple[CaseSpec, ...]


@dataclass(frozen=True)
class CaseLabels:
    case_id: str
    counts: dict[str, int]


@dataclass(frozen=True)
class LabelsSpec:
    schema_version: str
    experiment_id: str
    cases: tuple[CaseLabels, ...]
```

Reject unknown top-level/per-case keys, duplicate IDs, fewer than two cases or
options, non-positive label totals, unknown label options, unequal cohort sizes,
missing persona paths, and any case key in
`{"label", "labels", "outcome", "outcomes", "actual", "ground_truth"}`.

- [ ] **Step 4: Implement an argparse boundary without business logic**

`__main__.py` must contain:

```python
from tools.persona_backtest.cli import main

raise SystemExit(main())
```

`build_parser()` defines `prepare`, `run`, and `score`; `main()` imports each
handler only inside its selected branch and returns the handler's integer.

- [ ] **Step 5: Run schema and CLI tests**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_models.py tests/persona_backtest/test_cli.py -q`
Expected: all tests pass with at least `5 passed`.

- [ ] **Step 6: Commit the stable data interfaces**

```bash
git add tools tests/persona_backtest/fixtures tests/persona_backtest/test_cli.py \
  tests/persona_backtest/test_models.py
git commit --no-verify -m "feat: define blind backtest contracts"
```

### Task 3: Prepare label-free tasks and three pinned arms

**Files:**
- Create: `tools/persona_backtest/prepare.py`
- Test: `tests/persona_backtest/test_prepare.py`

**Interfaces:**
- Consumes: `CasesSpec`, `LabelsSpec`, lock JSON, `seed: int`, `concurrency: int`, `run_dir: Path`.
- Produces: `prepare_run(...) -> RunManifest`, `run_dir/tasks/<case_id>/`, `run_dir/configs/<case_id>.<arm>.yaml`, and `run_dir/manifest.json`.

- [ ] **Step 1: Write generation, derangement, pin, and isolation tests**

```python
def test_prepare_builds_equal_pinned_arms_without_labels(tmp_path: Path) -> None:
    manifest = prepare_run(
        cases_path=FIXTURES / "cases.yaml",
        labels_path=FIXTURES / "labels.json",
        run_dir=tmp_path / "run",
        seed=20260813,
        concurrency=2,
    )
    assert len(manifest.jobs) == 6
    assert {job.arm for job in manifest.jobs} == {"matched", "shuffled", "none"}
    assert all(job.expected_trials == 4 for job in manifest.jobs)
    for job in manifest.jobs:
        raw = yaml.safe_load(job.config_path.read_text())
        assert raw["environment"] == {"type": "docker", "delete": False}
        for agent in raw["agents"]:
            assert agent["model_name"] == "openai/gpt-5.6-sol"
            assert agent["kwargs"]["version"] == "0.145.0"
            assert agent["kwargs"]["reasoning_effort"] == "ultra"
    generated = "\n".join(
        path.read_text(errors="ignore")
        for path in (tmp_path / "run").rglob("*")
        if path.is_file()
    )
    assert "987654321" not in generated
```

Add assertions that every shuffled donor differs from the target case, the none
arm uses `codex` with `n_attempts: 4`, matched/shuffled use `persona-codex` with
one attempt, and no task contains `solution/`.

- [ ] **Step 2: Run the test and observe the missing preparer**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_prepare.py -q`
Expected: FAIL importing `prepare_run`.

- [ ] **Step 3: Materialize one shared-survey task per case**

Generate `instruction.md`, `input/context.md`, and a questionnaire with this
exact core:

```yaml
schemaVersion: "1.0"
id: persona_backtest_decision
title: Historical decision simulation
questions:
  - id: decision
    prompt: "<case question>"
    type: single_choice
    required: true
    options:
      - id: "<declared option id>"
        label: "<declared option label>"
```

Generate `task.toml` with `artifacts = ["/app/output"]`, a unique task name,
`[environment] definition = "application/shared-survey-form"`, and copy only
the three generic verifier files from
`application/tasks/example-survey_product-feedback/tests/`.

- [ ] **Step 4: Generate deterministic matched, shuffled, and none job YAML**

Shuffle case IDs with `random.Random(seed)`, rotate by one, and record the donor
case. Every persona agent contains:

```python
{
    "name": "persona-codex",
    "model_name": lock.model,
    "kwargs": {
        "version": lock.codex_cli,
        "reasoning_effort": lock.reasoning_effort,
        "persona_path": str(persona_path),
    },
}
```

The none config contains one `codex` agent with the same model/version/reasoning
and `n_attempts=cohort_size`. Store the SHA-256 of the original labels bytes but
no label path or count in the manifest.

- [ ] **Step 5: Run preparation tests and an inspectable fixture prepare**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_prepare.py -q`
Expected: all tests pass.  
Run:

```bash
uv run --no-sync python -m tools.persona_backtest prepare \
  --cases tests/persona_backtest/fixtures/cases.yaml \
  --labels tests/persona_backtest/fixtures/labels.json \
  --run-dir /tmp/persona-backtest-prepare-check \
  --seed 20260813 --concurrency 2
```

Expected: exit `0`, six configs, and a manifest reporting four expected trials
per arm/case.

- [ ] **Step 6: Commit the preparer**

```bash
git add tools/persona_backtest/prepare.py tools/persona_backtest/cli.py \
  tests/persona_backtest/test_prepare.py
git commit --no-verify -m "feat: prepare isolated persona backtest arms"
```

### Task 4: Run Harbor jobs and prove real OAuth consumption

**Files:**
- Create: `tools/persona_backtest/runner.py`
- Create: `configs/jobs/persona-backtest/oauth-smoke.yaml`
- Create: `scripts/smoke_codex_oauth.sh`
- Test: `tests/persona_backtest/test_runner.py`

**Interfaces:**
- Consumes: `run_dir/manifest.json`, generated job configs, OAuth environment.
- Produces: `run_jobs(run_dir: Path, resume: bool) -> int`, `run-state.json`, Harbor trial directories, and a repeatable real smoke command.

- [ ] **Step 1: Write fake-Harbor runner tests**

```python
def test_runner_forces_oauth_and_never_passes_labels(tmp_path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command, *, cwd, env, check):
        calls.append((list(command), dict(env)))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_jobs(FIXTURE_RUN, resume=False) == 0
    assert calls
    for command, env in calls:
        assert command[:4] == ["uv", "run", "harbor", "run"]
        assert env["CODEX_FORCE_AUTH_JSON"] == "1"
        assert env["CODEX_AUTH_JSON_PATH"] == str(Path.home() / ".codex/auth.json")
        assert "OPENAI_API_KEY" not in env
        assert "labels" not in " ".join(command).lower()
```

Also test first-failure stop and `--resume` skipping only a job whose expected
trial result files all exist.

- [ ] **Step 2: Run tests and observe the missing runner**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_runner.py -q`
Expected: FAIL importing `run_jobs`.

- [ ] **Step 3: Implement sequential job execution and atomic run state**

For each manifest job call:

```python
env = os.environ.copy()
env.pop("OPENAI_API_KEY", None)
env["CODEX_FORCE_AUTH_JSON"] = "1"
env["CODEX_AUTH_JSON_PATH"] = str(Path.home() / ".codex" / "auth.json")
command = ["uv", "run", "harbor", "run", "-c", str(config_path), "--yes"]
completed = subprocess.run(command, cwd=repo_root, env=env, check=False)
```

Write `run-state.json.tmp`, `fsync`, then replace `run-state.json` after each job.
Return the first non-zero Harbor status; return zero only when every expected
job is complete.

- [ ] **Step 4: Add the exact OAuth smoke config and assertion script**

Use the YAML from the design spec with `jobs_dir:
persona-backtest-runs/oauth-smoke/jobs`, `n_concurrent_trials: 1`, and
`job_name: codex-oauth-persona-smoke`. The script runs in a subshell, unsets
`OPENAI_API_KEY`, exports both OAuth variables, deletes only the prior smoke job
directory, launches Harbor, then runs a Python assertion over the single
`config.json`, `result.json`, `agent/trajectory.json`, and
`artifacts/app/output/survey_result.json`.

- [ ] **Step 5: Run unit tests and shell syntax**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_runner.py -q`
Expected: all tests pass.  
Run: `bash -n scripts/smoke_codex_oauth.sh`  
Expected: exit `0`.

- [ ] **Step 6: Run the real OAuth smoke**

Run: `bash scripts/smoke_codex_oauth.sh`  
Expected: one completed Docker trial using model `gpt-5.6-sol`, reasoning
`ultra`, Codex `0.145.0`, and a valid survey result.

- [ ] **Step 7: Commit the runner and smoke**

```bash
git add tools/persona_backtest/runner.py tools/persona_backtest/cli.py \
  configs/jobs/persona-backtest/oauth-smoke.yaml scripts/smoke_codex_oauth.sh \
  tests/persona_backtest/test_runner.py
git commit --no-verify -m "feat: run persona trials through Codex OAuth"
```

### Task 5: Implement diversity, loss, and paired-bootstrap metrics

**Files:**
- Create: `tools/persona_backtest/metrics.py`
- Test: `tests/persona_backtest/test_metrics.py`

**Interfaces:**
- Produces: `entropy(probabilities)`, `icc_one_hot(case_choices)`, `effective_sample_size(n, icc)`, `brier(predicted, target)`, `log_loss(predicted, target)`, and `paired_bootstrap(improvements, resamples, confidence, seed)`.

- [ ] **Step 1: Write hand-calculated metric tests**

```python
def test_entropy_and_effective_sample_size_detect_collapse() -> None:
    assert entropy([1.0, 0.0]).normalized == 0.0
    assert effective_sample_size(200, 1.0) == 1.0
    assert effective_sample_size(200, -0.2) == 200.0


def test_losses_reward_the_known_distribution() -> None:
    assert brier([0.75, 0.25], [0.75, 0.25]) == 0.0
    assert brier([0.25, 0.75], [0.75, 0.25]) == 0.5
    assert log_loss([0.75, 0.25], [0.75, 0.25]) < log_loss(
        [0.25, 0.75], [0.75, 0.25]
    )


def test_bootstrap_is_paired_and_deterministic() -> None:
    first = paired_bootstrap([0.2, 0.4, 0.1, 0.3], 10000, 0.95, 20260813)
    second = paired_bootstrap([0.2, 0.4, 0.1, 0.3], 10000, 0.95, 20260813)
    assert first == second
    assert first.lower > 0.0
```

Add a one-hot matrix where every response within each case is identical and
assert ICC is `1.0`, plus a balanced matrix whose ICC is non-positive.

- [ ] **Step 2: Run tests and observe missing functions**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_metrics.py -q`
Expected: FAIL importing metric functions.

- [ ] **Step 3: Implement metrics with only the standard library**

Use natural logarithms, `1e-15` probability clipping only inside log loss, the
unscaled multiclass Brier definition, the one-way random-effects formula from
the design, `rho=max(0, icc)` for ESS, and percentile indices
`floor((1-confidence)/2 * (resamples-1))` and
`ceil((1-(1-confidence)/2) * (resamples-1))` for bootstrap bounds.

- [ ] **Step 4: Run metric tests**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_metrics.py -q`
Expected: all tests pass with deterministic bounds.

- [ ] **Step 5: Commit the metric kernel**

```bash
git add tools/persona_backtest/metrics.py tests/persona_backtest/test_metrics.py
git commit --no-verify -m "feat: measure persona diversity and calibration"
```

### Task 6: Score artifacts and enforce PASS/HOLD/FAIL

**Files:**
- Create: `configs/persona-backtest/gates.yaml`
- Create: `tools/persona_backtest/scoring.py`
- Test: `tests/persona_backtest/test_scoring.py`

**Interfaces:**
- Consumes: complete manifest/jobs, committed labels bytes, gates YAML.
- Produces: `score_run(run_dir, labels_path, report_path) -> DecisionReport`, JSON report, and exit code `0`, `2`, or `3`.

- [ ] **Step 1: Write parser and three-status tests**

```python
def test_invalid_decision_is_counted_not_coerced(tmp_path: Path) -> None:
    write_trial(tmp_path, answers=[])
    parsed = parse_decision(tmp_path, {"adopt", "decline"})
    assert parsed.option_id is None
    assert parsed.invalid_reason == "missing_decision"


@pytest.mark.parametrize(
    ("fixture_name", "status", "exit_code"),
    [
        ("matched_wins", "PASS", 0),
        ("inconclusive", "HOLD", 2),
        ("incomplete", "FAIL", 3),
    ],
)
def test_score_status_and_exit_contract(fixture_name, status, exit_code, tmp_path):
    report = score_run(materialize_scoring_fixture(fixture_name, tmp_path))
    assert report.status == status
    assert report.exit_code == exit_code
```

Add cases for a changed label digest, clearly worse matched arm, collapsed
responses, unknown option, duplicate decision, and the four usage-policy rows
in the design.

- [ ] **Step 2: Run tests and observe the missing scorer**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_scoring.py -q`
Expected: FAIL importing scoring functions.

- [ ] **Step 3: Implement exact gates and report keys**

Write gates:

```yaml
min_cases: 8
min_valid_response_rate: 0.95
min_median_effective_sample_ratio: 0.10
min_median_normalized_entropy: 0.10
bootstrap_resamples: 10000
bootstrap_confidence: 0.95
bootstrap_seed: 20260813
```

Parse exactly one `decision` from each
`artifacts/app/output/survey_result.json`. Report top-level keys
`schema_version`, `experiment_id`, `status`, `exit_code`, `reasons`,
`allowed_use`, `blocked_use`, `pins`, `completeness`, `diversity`, `losses`,
`bootstrap`, `thresholds`, and `cases`. Write the report before returning its
exit code for all status paths.

- [ ] **Step 4: Implement decision ordering without fall-through ambiguity**

Apply in order: integrity/incomplete FAIL; clearly-worse FAIL; all-positive and
diverse PASS; otherwise HOLD. A matched improvement is positive only when
`control_loss - matched_loss > 0`. PASS requires lower 95% bounds above zero
against both controls for both losses.

- [ ] **Step 5: Run scoring and combined unit tests**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_scoring.py -q`
Expected: all tests pass.  
Run: `uv run --no-sync python -m pytest tests/persona_backtest -q`
Expected: all tests pass and zero are skipped.

- [ ] **Step 6: Commit scoring and gates**

```bash
git add configs/persona-backtest/gates.yaml tools/persona_backtest/scoring.py \
  tools/persona_backtest/cli.py tests/persona_backtest/test_scoring.py
git commit --no-verify -m "feat: gate persona prediction claims"
```

### Task 7: Add the operator wrapper, documentation, and final verification

**Files:**
- Create: `scripts/run_persona_backtest.sh`
- Create: `docs/persona-backtest.md`
- Modify: `README.md`
- Test: `tests/persona_backtest/test_operator_contract.py`

**Interfaces:**
- Consumes: required `--cases`, `--labels`, and `--run-dir`; optional `--seed`,
  `--concurrency`, and `--resume`.
- Produces: one copy-paste end-to-end command, `report.json`, and the score status as the wrapper's process exit.

- [ ] **Step 1: Write documentation and wrapper contract tests**

```python
def test_operator_docs_contain_all_real_commands() -> None:
    text = (ROOT / "docs/persona-backtest.md").read_text()
    for required in (
        "scripts/setup_persona_lab.sh",
        "scripts/smoke_codex_oauth.sh",
        "tools.persona_backtest prepare",
        "tools.persona_backtest run",
        "tools.persona_backtest score",
        "PASS (0)",
        "HOLD (2)",
        "FAIL (3)",
    ):
        assert required in text


def test_wrapper_preserves_score_exit_code() -> None:
    text = (ROOT / "scripts/run_persona_backtest.sh").read_text()
    assert 'status=$?' in text
    assert 'exit "$status"' in text
```

- [ ] **Step 2: Run tests and observe missing artifacts**

Run: `uv run --no-sync python -m pytest tests/persona_backtest/test_operator_contract.py -q`
Expected: FAIL because the guide and wrapper do not exist.

- [ ] **Step 3: Implement the end-to-end wrapper**

```bash
#!/usr/bin/env bash
set -euo pipefail
# Parse --cases, --labels, --run-dir, --seed, --concurrency, and --resume.
if ((RESUME == 0)) || [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  uv run --no-sync python -m tools.persona_backtest prepare \
    --cases "$CASES" --labels "$LABELS" --run-dir "$RUN_DIR" \
    --seed "$SEED" --concurrency "$CONCURRENCY"
fi
run_command=(uv run --no-sync python -m tools.persona_backtest run \
  --run-dir "$RUN_DIR")
if ((RESUME)); then
  run_command+=(--resume)
fi
"${run_command[@]}"
set +e
uv run --no-sync python -m tools.persona_backtest score \
  --run-dir "$RUN_DIR" --labels "$LABELS" --report "$RUN_DIR/report.json"
status=$?
set -e
exit "$status"
```

- [ ] **Step 4: Write the operator guide and README link**

Document prerequisites, exact pins, full setup, repeatable OAuth smoke, input
schemas, separate phase commands, wrapper command, generated layout, metrics,
gate interpretation, resume behavior, and the difference between response
diversity and predictive calibration. Link it once from the README installation
section.

- [ ] **Step 5: Run documentation, unit, upstream adapter, and syntax gates**

Run: `uv run --no-sync python -m pytest tests/persona_backtest -q`
Expected: all tests pass and zero are skipped.  
Run:

```bash
uv run --no-sync python -m pytest tests/environment/test_persona_agents.py \
  tests/environment/test_job_recipes.py -q
```

Expected: all selected upstream tests pass.  
Run:

```bash
bash -n scripts/setup_persona_lab.sh
bash -n scripts/smoke_codex_oauth.sh
bash -n scripts/run_persona_backtest.sh
uv run --no-sync ruff check tools/persona_backtest tests/persona_backtest
```

Expected: every command exits `0`.

- [ ] **Step 6: Re-run the real consumer and inspect generated evidence**

Run: `bash scripts/smoke_codex_oauth.sh`  
Expected: a fresh valid OAuth-backed `persona-codex` Docker trial.  
Run:

```bash
git diff --check
git status --short
find persona-backtest-runs/oauth-smoke -name result.json -print
```

Expected: no whitespace errors, only intended source/docs changes, and exactly
one current smoke trial result.

- [ ] **Step 7: Commit the operator surface**

```bash
git add README.md docs/persona-backtest.md scripts/run_persona_backtest.sh \
  tests/persona_backtest/test_docs_and_scripts.py
git commit --no-verify -m "docs: add persona lab operating workflow"
```

- [ ] **Step 8: Inspect the final range without pushing**

```bash
git diff --stat 3202a0bf6134776735c4ab4d50de79be8c6a5e8b..HEAD
git diff --name-only 3202a0bf6134776735c4ab4d50de79be8c6a5e8b..HEAD
git log --oneline 3202a0bf6134776735c4ab4d50de79be8c6a5e8b..HEAD
```

Expected: only the standalone lab files named by this plan; no Komission or
OpenClaw path and no generated dataset/run/label artifact.
