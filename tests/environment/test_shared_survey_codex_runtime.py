from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (
    ROOT
    / "environment"
    / "task-environments"
    / "application"
    / "shared-survey-form"
    / "Dockerfile"
)


def test_shared_survey_image_bakes_the_exact_codex_runtime() -> None:
    """Catch a regression to per-trial Node/npm/Codex installation."""
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")

    required = (
        "ARG NODE_VERSION=22.23.2",
        "ARG CODEX_CLI_VERSION=0.145.0",
        "FROM node:${NODE_VERSION}-bookworm-slim AS codex-runtime",
        'npm install -g "@openai/codex@${CODEX_CLI_VERSION}"',
        'test "$(codex --version)" = "codex-cli ${CODEX_CLI_VERSION}"',
        "COPY --from=codex-runtime /usr/local/bin/node /usr/local/bin/node",
        "COPY --from=codex-runtime /usr/local/lib/node_modules "
        "/usr/local/lib/node_modules",
        "ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm",
        "ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx",
        "ln -s ../lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex",
    )
    for instruction in required:
        assert instruction in dockerfile

    claude_copy = "COPY install-claude-code.sh /tmp/install-claude-code.sh"
    claude_install = (
        "RUN bash /tmp/install-claude-code.sh && rm /tmp/install-claude-code.sh"
    )
    assert claude_copy in dockerfile
    assert claude_install in dockerfile
    assert dockerfile.index("AS codex-runtime") < dockerfile.index("FROM python:")
    assert dockerfile.index(claude_install) < dockerfile.rindex("codex --version")
