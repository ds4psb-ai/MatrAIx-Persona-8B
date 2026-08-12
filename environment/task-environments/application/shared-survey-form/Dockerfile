ARG NODE_VERSION=22.23.2
ARG CODEX_CLI_VERSION=0.145.0

FROM node:${NODE_VERSION}-bookworm-slim AS codex-runtime
ARG NODE_VERSION
ARG CODEX_CLI_VERSION
RUN set -eux; \
    test "$(node --version)" = "v${NODE_VERSION}"; \
    npm install -g "@openai/codex@${CODEX_CLI_VERSION}" --no-audit --no-fund; \
    test "$(codex --version)" = "codex-cli ${CODEX_CLI_VERSION}"

FROM python:3.12-bookworm
ARG NODE_VERSION
ARG CODEX_CLI_VERSION

COPY install-claude-code.sh /tmp/install-claude-code.sh
RUN bash /tmp/install-claude-code.sh && rm /tmp/install-claude-code.sh

COPY --from=codex-runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=codex-runtime /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN set -eux; \
    ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm; \
    ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx; \
    ln -s ../lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex; \
    test "$(node --version)" = "v${NODE_VERSION}"; \
    test "$(codex --version)" = "codex-cli ${CODEX_CLI_VERSION}"

ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /app
