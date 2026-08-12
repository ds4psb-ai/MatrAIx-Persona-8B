#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: scripts/run_persona_backtest.sh \
  --cases <cases.yaml> --labels <labels.json> --run-dir <directory> \
  [--seed <integer>] [--concurrency <positive-integer>] [--resume]
EOF
}

CASES=""
LABELS=""
RUN_DIR=""
SEED="20260813"
CONCURRENCY="4"
RESUME=0

while (($#)); do
  case "$1" in
    --cases | --labels | --run-dir | --seed | --concurrency)
      if (($# < 2)); then
        usage
        exit 64
      fi
      case "$1" in
        --cases) CASES="$2" ;;
        --labels) LABELS="$2" ;;
        --run-dir) RUN_DIR="$2" ;;
        --seed) SEED="$2" ;;
        --concurrency) CONCURRENCY="$2" ;;
      esac
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage
      exit 64
      ;;
  esac
done

if [[ -z "$CASES" || -z "$LABELS" || -z "$RUN_DIR" ]]; then
  usage
  exit 64
fi
if [[ ! "$SEED" =~ ^-?[0-9]+$ ]]; then
  printf 'seed must be an integer: %s\n' "$SEED" >&2
  exit 64
fi
if [[ ! "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  printf 'concurrency must be a positive integer: %s\n' "$CONCURRENCY" >&2
  exit 64
fi

CALLER_ROOT="$(pwd -P)"
absolute_from_caller() {
  if [[ "$1" == /* ]]; then
    printf '%s\n' "$1"
  else
    printf '%s/%s\n' "$CALLER_ROOT" "$1"
  fi
}

CASES="$(absolute_from_caller "$CASES")"
LABELS="$(absolute_from_caller "$LABELS")"
RUN_DIR="$(absolute_from_caller "$RUN_DIR")"

if [[ ! -f "$CASES" ]]; then
  printf 'cases file does not exist: %s\n' "$CASES" >&2
  exit 66
fi
if [[ ! -f "$LABELS" ]]; then
  printf 'labels file does not exist: %s\n' "$LABELS" >&2
  exit 66
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"

# A prepared manifest is immutable input to a resumed run. Re-preparing the
# directory would destroy the very completion state that --resume must inspect.
if ((RESUME == 0)) || [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  uv run --no-sync python -m tools.persona_backtest prepare \
    --cases "$CASES" \
    --labels "$LABELS" \
    --run-dir "$RUN_DIR" \
    --seed "$SEED" \
    --concurrency "$CONCURRENCY"
fi

run_command=(
  uv run --no-sync python -m tools.persona_backtest run
  --run-dir "$RUN_DIR"
)
if ((RESUME)); then
  run_command+=(--resume)
fi
"${run_command[@]}"

set +e
uv run --no-sync python -m tools.persona_backtest score \
  --run-dir "$RUN_DIR" \
  --labels "$LABELS" \
  --report "$RUN_DIR/report.json"
status=$?
set -e

exit "$status"
