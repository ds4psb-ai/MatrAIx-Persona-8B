#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UPSTREAM_SHA="3202a0bf6134776735c4ab4d50de79be8c6a5e8b"
PERSONA_REPO="MatrAIx2026/MatrAIx_Persona_1M"
PERSONA_REVISION="74f1edf9c9d024e6d3e412c3fda0efccfb2029c7"
RELEASE_ROOT="persona/datasets/matraix-persona-1m/release"

print_plan() {
  cat <<EOF
git merge-base --is-ancestor $UPSTREAM_SHA HEAD
uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python pytest pytest-asyncio httpx -e packages/playground -e packages/harbor-langsmith -e packages/rewardkit
uvx --from huggingface-hub==0.36.0 hf download $PERSONA_REPO --repo-type dataset --revision $PERSONA_REVISION --local-dir $RELEASE_ROOT
uv run --no-sync python - $RELEASE_ROOT configs/persona-backtest/lock.json
docker info
codex --version
test -s $HOME/.codex/auth.json
bash scripts/smoke_codex_oauth.sh
EOF
}

case "${1:-}" in
  --print-plan)
    print_plan
    exit 0
    ;;
  "") ;;
  *)
    printf 'usage: %s [--print-plan]\n' "$0" >&2
    exit 64
    ;;
esac

git merge-base --is-ancestor "$UPSTREAM_SHA" HEAD

uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python pytest pytest-asyncio httpx \
  -e packages/playground \
  -e packages/harbor-langsmith \
  -e packages/rewardkit

uvx --from huggingface-hub==0.36.0 hf download \
  "$PERSONA_REPO" \
  --repo-type dataset \
  --revision "$PERSONA_REVISION" \
  --local-dir "$RELEASE_ROOT"
printf '%s\n' "$PERSONA_REVISION" >"$RELEASE_ROOT/.lab-revision"

uv run --no-sync python - "$RELEASE_ROOT" \
  "configs/persona-backtest/lock.json" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path


release = Path(sys.argv[1])
lock = json.loads(Path(sys.argv[2]).read_text())
manifest = json.loads((release / "manifest.json").read_text())
index_manifest = json.loads((release / "indexes/manifest.json").read_text())

expected_rows = lock["persona_1m_expected_rows"]
expected_data_bytes = lock["persona_1m_expected_data_bytes"]
expected_index_bytes = lock["persona_1m_expected_index_bytes"]

if manifest.get("rows") != expected_rows:
    raise SystemExit(
        f"Persona row count mismatch: {manifest.get('rows')} != {expected_rows}"
    )
if manifest.get("bytes") != expected_data_bytes:
    raise SystemExit(
        "Persona data-byte manifest mismatch: "
        f"{manifest.get('bytes')} != {expected_data_bytes}"
    )
if index_manifest.get("rows") != expected_rows:
    raise SystemExit(
        f"Persona index row count mismatch: {index_manifest.get('rows')} != {expected_rows}"
    )

files = manifest.get("files")
if not isinstance(files, list) or len(files) != 10:
    raise SystemExit(f"Expected 10 Persona parquet shards, found {len(files or [])}")

actual_data_bytes = 0
for entry in files:
    shard = release / entry["path"]
    if not shard.is_file():
        raise SystemExit(f"Missing Persona parquet shard: {shard}")
    actual_bytes = shard.stat().st_size
    if actual_bytes != entry["bytes"]:
        raise SystemExit(
            f"Persona shard size mismatch for {shard}: "
            f"{actual_bytes} != {entry['bytes']}"
        )
    actual_data_bytes += actual_bytes

if actual_data_bytes != expected_data_bytes:
    raise SystemExit(
        f"Persona data size mismatch: {actual_data_bytes} != {expected_data_bytes}"
    )

schema = release / "persona_codes.schema.json"
if not schema.is_file():
    raise SystemExit(f"Missing Persona schema: {schema}")

index = release / "indexes/postings.sqlite"
if not index.is_file():
    raise SystemExit(f"Missing Persona index: {index}")
actual_index_bytes = index.stat().st_size
if actual_index_bytes != expected_index_bytes:
    raise SystemExit(
        f"Persona index size mismatch: {actual_index_bytes} != {expected_index_bytes}"
    )
PY

docker info >/dev/null
test "$(codex --version)" = "codex-cli 0.145.0"
test -s "$HOME/.codex/auth.json"

bash scripts/smoke_codex_oauth.sh
