#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONFIG="configs/jobs/persona-backtest/oauth-smoke.yaml"
DEFAULT_JOB_DIR="$ROOT/persona-backtest-runs/oauth-smoke/jobs/codex-oauth-persona-smoke"

usage() {
  printf 'usage: %s [--check-only [job-dir]]\n' "$0" >&2
}

MODE="run"
JOB_DIR="$DEFAULT_JOB_DIR"
if [[ $# -gt 0 ]]; then
  if [[ "$1" != "--check-only" || $# -gt 2 ]]; then
    usage
    exit 64
  fi
  MODE="check"
  JOB_DIR="${2:-$DEFAULT_JOB_DIR}"
fi

cd "$ROOT"

if [[ "$MODE" == "run" ]]; then
  AUTH_DIR="$HOME/.codex"
  if [[ ! -s "$AUTH_DIR/auth.json" ]]; then
    printf 'Codex auth file is missing or empty: %s\n' "$AUTH_DIR/auth.json" >&2
    exit 1
  fi
  AUTH_JSON="$(cd "$AUTH_DIR" && pwd -P)/auth.json"

  unset OPENAI_API_KEY
  export CODEX_FORCE_AUTH_JSON=1
  export CODEX_AUTH_JSON_PATH="$AUTH_JSON"

  if [[ -e "$JOB_DIR" ]]; then
    ARCHIVE="${JOB_DIR}.previous-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    if [[ -e "$ARCHIVE" ]]; then
      printf 'Refusing to overwrite prior smoke archive: %s\n' "$ARCHIVE" >&2
      exit 1
    fi
    mv "$JOB_DIR" "$ARCHIVE"
    printf 'Archived prior OAuth smoke: %s\n' "$ARCHIVE"
  fi

  uv run --no-sync harbor run -c "$CONFIG" --yes
fi

if [[ ! -d "$JOB_DIR" ]]; then
  printf 'OAuth smoke job directory is missing: %s\n' "$JOB_DIR" >&2
  exit 64
fi

python3 - "$JOB_DIR" <<'PY'
import json
from pathlib import Path
import sys


EXPECTED_AGENT = "persona-codex"
EXPECTED_MODEL = "openai/gpt-5.6-sol"
EXPECTED_MODEL_NAME = "gpt-5.6-sol"
EXPECTED_VERSION = "0.145.0"
EXPECTED_REASONING = "ultra"
EXPECTED_PERSONA = (
    "persona/datasets/matraix-persona-dev-sample/persona_0042.yaml"
)
EXPECTED_TASK = (
    "application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def load_object(path: Path) -> dict:
    require(path.is_file(), f"missing required JSON: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid JSON at {path}: {exc}") from exc
    require(isinstance(payload, dict), f"expected a JSON object at {path}")
    return payload


job_dir = Path(sys.argv[1]).expanduser().resolve()
require(job_dir.is_dir(), f"smoke job directory does not exist: {job_dir}")

job_result = load_object(job_dir / "result.json")
require(bool(job_result.get("finished_at")), "smoke job is not finished")
require(job_result.get("n_total_trials") == 1, "smoke job must contain one trial")
job_stats = job_result.get("stats")
require(isinstance(job_stats, dict), "smoke job has no stats object")
require(job_stats.get("n_completed_trials") == 1, "smoke trial is not completed")
for counter in (
    "n_errored_trials",
    "n_running_trials",
    "n_pending_trials",
    "n_cancelled_trials",
):
    require(job_stats.get(counter) == 0, f"smoke job {counter} must be zero")

trials = sorted(
    child
    for child in job_dir.iterdir()
    if child.is_dir() and (child / "result.json").is_file()
)
require(
    len(trials) == 1,
    f"expected exactly one completed trial in {job_dir}, found {len(trials)}",
)
trial = trials[0]

config = load_object(trial / "config.json")
task = config.get("task")
require(isinstance(task, dict), "trial config has no task object")
require(task.get("path") == EXPECTED_TASK, "trial used the wrong survey task")
environment = config.get("environment")
require(isinstance(environment, dict), "trial config has no environment object")
require(environment.get("type") == "docker", "trial did not use Docker")
require(environment.get("delete") is False, "smoke Docker environment must be retained")
agent = config.get("agent")
require(isinstance(agent, dict), "trial config has no agent object")
require(agent.get("name") == EXPECTED_AGENT, "trial did not use persona-codex")
require(agent.get("model_name") == EXPECTED_MODEL, "trial used the wrong model")
kwargs = agent.get("kwargs")
require(isinstance(kwargs, dict), "trial config has no agent kwargs")
require(kwargs.get("persona_path") == EXPECTED_PERSONA, "trial used the wrong persona")
require(str(kwargs.get("version")) == EXPECTED_VERSION, "trial used the wrong Codex version")
require(
    kwargs.get("reasoning_effort") == EXPECTED_REASONING,
    "trial used the wrong reasoning effort",
)

result = load_object(trial / "result.json")
require(bool(result.get("finished_at")), "trial result is not finished")
require(result.get("exception_info") is None, "trial result contains an exception")
require(not (trial / "exception.txt").exists(), "trial wrote exception.txt")
agent_info = result.get("agent_info")
require(isinstance(agent_info, dict), "trial result has no agent_info")
require(agent_info.get("name") == EXPECTED_AGENT, "saved agent name is wrong")
require(str(agent_info.get("version")) == EXPECTED_VERSION, "saved Codex version is wrong")
model_info = agent_info.get("model_info")
require(isinstance(model_info, dict), "trial result has no model_info")
require(model_info.get("name") == EXPECTED_MODEL_NAME, "saved model name is wrong")
require(model_info.get("provider") == "openai", "saved model provider is wrong")
verifier_result = result.get("verifier_result")
require(isinstance(verifier_result, dict), "trial result has no verifier_result")
rewards = verifier_result.get("rewards")
require(isinstance(rewards, dict), "trial result has no rewards")
reward = rewards.get("reward")
require(
    not isinstance(reward, bool) and isinstance(reward, (int, float)) and reward == 1,
    "trial reward is not 1",
)

persona_meta = load_object(trial / "persona_meta.json")
require(persona_meta.get("persona_id") == "0042", "persona_meta has the wrong persona")
require(persona_meta.get("agent") == EXPECTED_AGENT, "persona_meta has the wrong agent")

codex_output = trial / "agent/codex.txt"
require(codex_output.is_file(), f"missing Codex output: {codex_output}")
require(codex_output.stat().st_size > 0, "codex.txt is empty")

trajectory = load_object(trial / "agent/trajectory.json")
trajectory_agent = trajectory.get("agent")
require(isinstance(trajectory_agent, dict), "agent trajectory has no agent object")
require(trajectory_agent.get("name") == "codex", "trajectory is not from Codex")
require(
    str(trajectory_agent.get("version")) == EXPECTED_VERSION,
    "trajectory has the wrong Codex version",
)
require(
    trajectory_agent.get("model_name") == EXPECTED_MODEL_NAME,
    "trajectory has the wrong model",
)
require(
    isinstance(trajectory.get("steps"), list) and bool(trajectory["steps"]),
    "agent trajectory has no steps",
)

survey = load_object(trial / "artifacts/app/output/survey_result.json")
require(
    isinstance(survey.get("answers"), list) and bool(survey["answers"]),
    "survey answers are empty",
)
require(
    isinstance(survey.get("trajectory"), list) and bool(survey["trajectory"]),
    "survey trajectory is empty",
)

print(f"OAuth smoke verified: {trial}")
PY
