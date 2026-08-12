# Codex OAuth Persona Lab Design

**Status:** Approved for implementation
**Date:** 2026-08-13
**Repository:** `/Users/ted/matraix-lab`
**Upstream base:** `MatrAIx-ai/MatrAIx-Persona-8B@3202a0bf6134776735c4ab4d50de79be8c6a5e8b`

## 1. Purpose

Build a standalone local MatrAIx laboratory, outside Komission, that runs
persona-conditioned trials with the host's current Codex OAuth session. The lab
must support ordinary MatrAIx Playground and Harbor workflows and add a compact
blind backtest that answers a narrower question: does a matched persona cohort
predict known historical outcomes better than a shuffled-persona cohort and a
no-persona control?

The lab is useful immediately for persona-driven wording and response-diversity
experiments. It may label user-response prediction as allowed only after the
backtest gate passes.

## 2. Fixed decisions

The following decisions are not configurable in the first implementation:

| Concern | Decision |
|---|---|
| Product boundary | Standalone checkout at `/Users/ted/matraix-lab`; no Komission code, database, service, or deployment integration |
| MatrAIx base | `3202a0bf6134776735c4ab4d50de79be8c6a5e8b` |
| Authentication | Upstream Codex `auth.json` injection using both `CODEX_FORCE_AUTH_JSON=1` and `CODEX_AUTH_JSON_PATH=$HOME/.codex/auth.json` |
| Agent path | `persona-codex` in Docker for matched and shuffled arms; upstream `codex` in Docker for the no-persona arm because `PersonaMixin` rejects an empty `persona_path` |
| OpenClaw | Not installed, configured, or used |
| Model | Harbor model name `openai/gpt-5.6-sol`, passed by the upstream adapter to Codex as `gpt-5.6-sol` |
| Reasoning | `reasoning_effort: ultra` |
| Codex CLI | `0.145.0` inside every trial container |
| Persona dataset | `MatrAIx2026/MatrAIx_Persona_1M@74f1edf9c9d024e6d3e412c3fda0efccfb2029c7` |
| Python | 3.12 through `uv` |
| Packages | Editable root package plus `packages/playground`, `packages/harbor-langsmith`, and `packages/rewardkit` |

The upstream behavior supporting these decisions is present at the pinned base:

- `environment/agents/matraix/agents/persona/codex.py` layers persona rendering
  over Harbor's installed Codex agent.
- `environment/runtime/harbor/agents/installed/codex.py` resolves
  `CODEX_AUTH_JSON_PATH` first, falls back to `CODEX_FORCE_AUTH_JSON`, uploads
  that file to the Docker trial, sets `CODEX_HOME`, installs an exact requested
  Codex version, and invokes `codex exec`.
- The same adapter strips the provider prefix from `openai/gpt-5.6-sol` and maps
  `reasoning_effort` to `-c model_reasoning_effort=ultra`.

## 3. Scope

### Included

- Reproducible dependency and Persona 1M setup.
- A real one-persona OAuth smoke run through Docker and `persona-codex`.
- A command-line backtest with `prepare`, `run`, and `score` phases.
- Matched, shuffled, and no-persona arms with equal trial counts.
- A label commitment and a generated task tree that contains no label values.
- Categorical response distributions, entropy, effective choice count,
  multiclass Brier score, log loss, and paired case bootstrap intervals.
- A machine-readable report with `PASS`, `HOLD`, or `FAIL`, corresponding exit
  codes `0`, `2`, and `3`, and explicit `allowed_use` and `blocked_use` arrays.
- Shell entry points for setup, OAuth smoke, and an end-to-end backtest.
- Unit, contract, integration, and real OAuth verification commands.

### Excluded

- Komission imports, API routes, workers, database tables, dashboards, or
  deployment changes.
- OpenClaw installation or token routing.
- A new web interface for the backtest.
- Free-form qualitative grading or a second judge model.
- Claims that the Persona 1M population itself is representative of a specific
  customer population.
- Automatic promotion of backtest output into a production prediction feature.

## 4. Repository layout

Implementation adds the following focused units:

```text
configs/persona-backtest/
├── gates.yaml                 # Fixed statistical and completeness thresholds
└── lock.json                  # Upstream, dataset, model, Codex, and Python pins
configs/jobs/persona-backtest/
└── oauth-smoke.yaml           # One real persona-codex Docker trial
docs/
└── persona-backtest.md        # Operator guide and input/report contracts
scripts/
├── setup_persona_lab.sh       # Dependencies, Persona 1M, and real OAuth smoke
├── smoke_codex_oauth.sh       # Repeatable OAuth consumer check
└── run_persona_backtest.sh    # prepare -> run -> score wrapper
tools/persona_backtest/
├── __init__.py
├── __main__.py                # `python -m tools.persona_backtest`
├── cli.py                     # Argument parsing and exit-code boundary
├── models.py                  # Strict case, label, manifest, and report models
├── prepare.py                 # Label commitment, task and job materialization
├── runner.py                  # Harbor job execution and resume behavior
├── metrics.py                 # Entropy, choice concentration, losses, paired bootstrap
└── scoring.py                 # Artifact parsing, gates, and report writing
tests/persona_backtest/
├── fixtures/                  # Tiny deterministic unlabeled/label/persona data
├── test_cli.py
├── test_metrics.py
├── test_operator_contract.py
├── test_prepare.py
├── test_runner.py
├── test_scoring.py
└── test_setup_contract.py
```

Generated data lives under `persona-backtest-runs/` and known outcomes live
under `sealed-labels/`; both paths are ignored by Git. Persona 1M remains at the
upstream expected path
`persona/datasets/matraix-persona-1m/release/`, which is already ignored.

## 5. Setup and OAuth execution

`scripts/setup_persona_lab.sh` performs one ordered flow:

1. Resolve the repository root and confirm the pinned upstream base is an
   ancestor of the checkout.
2. Create a Python 3.12 virtual environment.
3. install the root, Playground, Harbor LangSmith, RewardKit, and test packages
   as editable packages.
4. Download Persona 1M with `hf download --revision
   74f1edf9c9d024e6d3e412c3fda0efccfb2029c7` into the upstream release path.
5. Record the dataset revision in the ignored release directory and verify that
   the expected Parquet shards and schema file exist.
6. Verify Docker is responding, the host Codex CLI reports `0.145.0`, and
   `$HOME/.codex/auth.json` is a non-empty file.
7. Call `scripts/smoke_codex_oauth.sh`.

The smoke script runs in a subshell that removes `OPENAI_API_KEY`, exports
`CODEX_FORCE_AUTH_JSON=1` and the absolute `CODEX_AUTH_JSON_PATH`, then launches
`configs/jobs/persona-backtest/oauth-smoke.yaml`. The job uses:

```yaml
environment:
  type: docker
  delete: false
agents:
  - name: persona-codex
    model_name: openai/gpt-5.6-sol
    kwargs:
      version: "0.145.0"
      reasoning_effort: ultra
      persona_path: persona/datasets/matraix-persona-dev-sample/persona_0042.yaml
tasks:
  - path: application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land
```

A smoke is green only when Harbor completes a real trial, the survey artifact is
valid, the saved trial configuration contains the exact model/version/reasoning
tuple, and the trajectory identifies Codex `0.145.0`.

## 6. Backtest inputs

### 6.1 Unlabeled cases

The cases file contains everything the agents may see and nothing about the
historical answer:

```yaml
schema_version: "1.0"
experiment_id: historical-launches-v1
cases:
  - case_id: launch-a
    context: |-
      A concise description of what users knew before deciding.
    question: Which action would you take?
    options:
      - id: adopt
        label: Adopt the product
      - id: decline
        label: Decline the product
    matched_personas:
      - persona/datasets/matraix-persona-1m/cohorts/launch-a/persona_0001.yaml
      - persona/datasets/matraix-persona-1m/cohorts/launch-a/persona_0002.yaml
  - case_id: launch-b
    context: |-
      A second description written without its known result.
    question: Which action would you take?
    options:
      - id: adopt
        label: Adopt the product
      - id: decline
        label: Decline the product
    matched_personas:
      - persona/datasets/matraix-persona-1m/cohorts/launch-b/persona_0001.yaml
      - persona/datasets/matraix-persona-1m/cohorts/launch-b/persona_0002.yaml
```

Preparation requires at least two cases, at least two options per case, a
non-empty cohort, and the same cohort size for every case. Persona paths must be
inside the checkout and load successfully through MatrAIx's persona loader.
Option identifiers must be unique within a case.

### 6.2 Sealed labels

The separate label file uses aggregate historical counts. A single observed
outcome is represented by one count:

```json
{
  "schema_version": "1.0",
  "experiment_id": "historical-launches-v1",
  "cases": [
    {"case_id": "launch-a", "counts": {"adopt": 63, "decline": 37}},
    {"case_id": "launch-b", "counts": {"adopt": 18, "decline": 82}}
  ]
}
```

`prepare` reads this file only to validate case/option coverage and calculate
its SHA-256 commitment. It writes the digest, never the counts, to
`manifest.json`. `run` has no labels option and receives only the run directory.
`score` receives the label path after the Harbor jobs are finished and refuses
to score if the digest differs from the commitment.

Preparation also rejects answer-bearing fields in the unlabeled schema and
performs a byte-for-byte sentinel test in the automated fixture: a unique count
string present only in labels must not occur anywhere under generated tasks,
job configurations, or the manifest.

## 7. Prepare phase

The interface is:

```bash
uv run --no-sync python -m tools.persona_backtest prepare \
  --cases examples/persona-backtest/cases.yaml \
  --labels sealed-labels/historical-launches-v1.json \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --seed 20260813 \
  --concurrency 4
```

For every case, preparation creates one shared-survey task containing:

- `input/context.md` with only the supplied context;
- `input/questionnaire.yaml` with one required `single_choice` question named
  `decision` and the supplied options in supplied order;
- an instruction requiring exactly one listed option;
- a `task.toml` using `application/shared-survey-form` and collecting
  `/app/output`;
- the pinned upstream generic survey verifier files, copied without the example
  task's solution directory.

It then creates three Harbor job configurations per case:

- **matched:** one `persona-codex` agent for every matched persona, one attempt;
- **shuffled:** one `persona-codex` agent for every persona in a different
  case's cohort, one attempt;
- **none:** one upstream `codex` agent with no persona, with `n_attempts` equal
  to the cohort size.

The shuffled mapping is reproducible. The seed shuffles case order once, and
each case receives the next case's entire cohort in a cyclic derangement. The
manifest records only case identifiers, donor case identifiers, persona paths
and their ordered `persona_sha256` values, configuration hashes, a `task_sha256`
over the generated task tree, the fixed predictive-v1 `gates_sha256`, pins,
expected trial counts, and the label commitment.

No parser or verifier substitutes the first option, a neutral option, or any
other answer when output is absent or malformed.

## 8. Run phase

The interface is:

```bash
uv run --no-sync python -m tools.persona_backtest run \
  --run-dir persona-backtest-runs/historical-launches-v1
```

The runner:

1. Validates the manifest, exact pins, fixed predictive-v1 gate digest,
   configuration hashes, generated task trees, and persona file digests before
   launching anything.
2. Starts each case/arm job with `uv run --no-sync harbor run -c <config> --yes`.
3. Exports both Codex auth-selection variables and removes `OPENAI_API_KEY` from
   the child environment.
4. Runs one Harbor job at a time; each job applies its configured trial
   concurrency. This avoids multiplying concurrency at both job and trial
   layers.
5. Verifies each completed trial's agent/model/version/reasoning/persona mapping,
   task checksum, exact verifier reward, and semantic agreement between the
   survey decision, trajectory decision, and structured verifier response.
6. Immediately creates a path-bound, create-once `receipts/<job>.json` after each
   job. Existing receipts are validated rather than replaced, including on
   resume.
7. Requires every receipt to still match current artifacts before writing the
   terminal SHA-256 `prediction-commitment.json`, then binds each run-state job
   row to its receipt and the terminal state to the commitment root.
8. Stops on the first failed job. `--resume` skips only jobs whose saved Harbor
   result, expected trial count, and receipt all agree.

The labels file path and label contents are never arguments, environment
variables, task inputs, Harbor configurations, or child-process inputs during
this phase.

## 9. Score phase

The interface is:

```bash
uv run --no-sync python -m tools.persona_backtest score \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --labels sealed-labels/historical-launches-v1.json \
  --report persona-backtest-runs/historical-launches-v1/report.json
```

Before opening labels, the scorer revalidates the task/config/trial provenance,
the path-bound `prediction-commitment.json`, and the terminal run-state digest.
Any error is an integrity FAIL and labels remain unread. The scorer then joins
trials to case and arm using the prepared job manifest and Harbor `config.json`, then reads
`artifacts/app/output/survey_result.json`. A response is valid only when there
is exactly one `decision` answer and its value exactly matches a declared option
identifier. Missing, duplicated, malformed, and unknown-option responses are
counted as invalid and are never imputed.

For each case and arm, valid choice counts are normalized into a probability
vector. The report includes valid/expected counts and invalid-reason counts so
that a distribution cannot hide failed trials.

## 10. Metrics

### 10.1 Diversity diagnostics

For each case and arm:

- Shannon entropy: `H = -sum(p_k * ln(p_k))` over non-zero probabilities.
- Normalized entropy: `H / ln(K)` for `K` options.

The scorer reports effective choice count `exp(H)`, the Hill number implied by
the observed choice entropy. Identical choices yield one; a uniform distribution
over `K` options yields `K`. It is a concentration diagnostic only. One
categorical draw per persona cannot identify individual-response dependence, so
the report does not claim ICC or effective human sample size.

### 10.2 Predictive metrics

Historical counts are normalized to the target vector `q`; simulated choice
counts are normalized to `p`.

- Multiclass Brier: `sum((p_k - q_k) ** 2)`.
- Log loss: `-sum(q_k * ln(max(p_k, 1e-15)))`.

Every metric is computed per case and arm. Improvement is
`control_loss - matched_loss`, so positive values favor matched personas.
Paired case bootstrap resamples case identifiers with replacement 10,000 times
using seed `20260813` and reports the mean improvement with a 95% percentile
interval, separately for matched versus shuffled and matched versus none.

## 11. Decision gate and exit codes

`configs/persona-backtest/gates.yaml` fixes these defaults:

```yaml
stage_a_min_cases: 8
stage_a_max_cases: 12
stage_b_min_cases: 30
min_valid_response_rate: 0.95
min_median_normalized_entropy: 0.10
min_brier_improvement: 0.02
max_matched_mean_brier: 0.25
max_matched_mean_calibration_error: 0.15
bootstrap_resamples: 10000
bootstrap_confidence: 0.95
bootstrap_seed: 20260813
```

The decision order is deterministic:

1. **FAIL / exit 3** when execution provenance or its prediction commitment is
   invalid, the label commitment differs, any required arm is absent, any job is
   incomplete, any case×arm valid-response rate is below
   `0.95`, or matched personas are clearly worse than either control (the 95%
   upper bound of Brier or log-loss improvement is below zero).
2. **PASS / exit 0** only at Stage B with at least 30 cases, all completeness
   gates pass, matched beats both controls with full case coverage and positive
   95% lower bounds for both Brier and log loss, each Brier lower bound is at
   least `0.02`, mean matched Brier is at most `0.25`, mean absolute calibration
   error is at most `0.15`, and the entropy threshold passes.
3. **HOLD / exit 2** for a complete and scoreable experiment that is neither a
   PASS nor a FAIL, including too few cases, indistinguishable controls, or
   response collapse.

Reports always include the status, exit code, threshold values, observed values,
case metrics, bootstrap intervals, reasons, and usage policy:

| Status | `allowed_use` | `blocked_use` |
|---|---|---|
| PASS | `style_variation`, `hypothesis_generation`, `user_response_prediction` | empty |
| HOLD | `style_variation`, `hypothesis_generation` | `user_response_prediction` |
| FAIL caused by empirical underperformance | `style_variation`, `hypothesis_generation` | `user_response_prediction` |
| FAIL caused by integrity or incomplete execution | empty | `style_variation`, `hypothesis_generation`, `user_response_prediction` |

## 12. Testing strategy

Tests are layered so a green claim names its consumer:

1. **Schema tests:** reject mismatched experiment IDs, labels with unknown
   options, unequal cohort sizes, duplicate identifiers, missing persona files,
   and answer-bearing case fields.
2. **Preparation tests:** inspect every generated task/job/manifest, verify the
   exact Codex tuple, prove cyclic shuffling, and prove the label sentinel is
   absent.
3. **Runner tests:** use a fake Harbor executable to assert environment and
   command shape, stopping and resume behavior, and absence of label inputs.
4. **Metric tests:** use hand-calculated balanced, collapsed, perfect-prediction,
   and clearly-worse matrices; bootstrap tests are deterministic.
5. **Scoring tests:** malformed decisions remain invalid, thresholds map to the
   three statuses and exit codes, report usage arrays match status cause, and
   task/agent/reward/arm-artifact tampering fails before labels are opened.
6. **Upstream tests:** run the targeted existing persona and Codex adapter tests.
7. **Real consumer smoke:** run one Docker `persona-codex` trial using the host's
   current OAuth session, `gpt-5.6-sol`, `ultra`, and Codex `0.145.0`.

## 13. Acceptance criteria

Implementation is complete when all of the following are freshly observed:

- Setup installs all four requested packages and the exact Persona 1M revision.
- The OAuth smoke completes through upstream `persona-codex` in Docker without
  an API key in the child environment.
- `prepare` creates three arms and the label sentinel is absent from every
  runtime-visible artifact.
- `run` consumes the manifest and creates the expected number of Harbor trials.
- `score` emits deterministic metrics and maps PASS/HOLD/FAIL to `0/2/3`.
- A collapse fixture reports effective choice count exactly one and cannot PASS;
  it makes no individual independence or effective-sample-size claim.
- A fixture where matched is genuinely better than both controls PASSes; a
  complete but inconclusive fixture HOLDs; an incomplete or clearly worse run
  FAILs.
- The operator guide provides copy-paste setup, smoke, prepare, run, score, and
  interpretation commands using the fixed pins above.
