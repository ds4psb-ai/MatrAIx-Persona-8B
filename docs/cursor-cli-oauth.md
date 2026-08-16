# Cursor CLI subscription persona lab

This is the Cursor analogue of the Codex OAuth lab. It does **not** use an
xAI API key. It injects the host Cursor login into Docker the same way Codex
injects `~/.codex/auth.json`.

## Mapping

| Codex | Cursor |
|---|---|
| `codex login` → `~/.codex/auth.json` | `agent login` → `~/.cursor/auth.json` |
| `CODEX_FORCE_AUTH_JSON=1` | `CURSOR_FORCE_AUTH_JSON=1` |
| `CODEX_AUTH_JSON_PATH` | `CURSOR_AUTH_JSON_PATH` |
| `persona-codex` | `persona-cursor-cli` |
| `openai/gpt-5.6-sol` | `cursor/grok-4.6` |
| `codex exec` in Docker | `cursor-agent --print --yolo` in Docker |

`agent login` on macOS stores the subscription in the login keychain
(`cursor-access-token` / `cursor-refresh-token` for account `cursor-user`),
not a file. Harbor exports that into `~/.cursor/auth.json` and uploads the
file into the trial at both Linux lookup paths
(`~/.cursor/auth.json` and `~/.config/cursor/auth.json`). It **drops
`CURSOR_API_KEY`** so the CLI bills the Cursor subscription.

Linux hosts (and Docker) read `~/.config/cursor/auth.json` directly.

## One-time host login

```bash
# CLI is already present with Cursor.app; put it on PATH:
ln -sf "$HOME/Library/Application Support/Cursor/User/globalStorage/anysphere.cursor-agent-worker/agent-cli/.local/bin/cursor-agent" "$HOME/.local/bin/cursor-agent"
ln -sf "$HOME/.local/bin/cursor-agent" "$HOME/.local/bin/agent"

agent login          # browser OAuth; same Cursor account this IDE uses
agent status         # must print the logged-in account, not "Not logged in"
agent --list-models  # confirm cursor-grok-4.6-xhigh is in the list
```

## Smoke

```bash
cd /Users/ted/matraix-lab
bash scripts/smoke_cursor_oauth.sh
```

The checker requires `apiKeySource: "login"` in the CLI stream. `env` means the
trial used `CURSOR_API_KEY` and is not the subscription path.

`--check-only` re-validates an existing job directory without calling the model.

## Cloud

Cursor Cloud Agents already run Grok on this same Cursor subscription. That is
the cloud **operator**. It is not Harbor.

To run **Harbor persona trials** in a Cursor Cloud VM you still need Docker plus
the same `CURSOR_FORCE_AUTH_JSON=1` injection. Put `~/.cursor/auth.json` in the
cloud environment as a secret file (`CURSOR_AUTH_JSON_PATH`), or set
`CURSOR_AUTH_TOKEN`. Do not push the login file to git.

A cloud agent cannot see this machine's keychain or `~/.cursor/auth.json`
unless you copy the exported file into that environment. The Codex lab has
the same constraint: cloud VMs do not inherit `~/.codex/auth.json`.

Harbor `cursor/grok-4.6` is sent to the CLI as `--model=cursor-grok-4.6-xhigh`
(the Extra High SKU on `agent --list-models`).

## Playground

Uncomment the Cursor block in `application/playground/.env.local` after copying
`.env.local.example`. Choose agent `persona-cursor-cli` and model
`cursor/grok-4.6`.
