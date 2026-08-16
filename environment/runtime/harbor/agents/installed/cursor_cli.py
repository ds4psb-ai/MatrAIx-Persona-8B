import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from harbor.agents.installed.base import (
    BaseInstalledAgent,
    CliFlag,
    with_prompt_template,
)
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.agent.name import AgentName
from harbor.utils.env import parse_bool_env_value
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from harbor.utils.trajectory_utils import format_trajectory_json


class CursorSystemEvent(BaseModel):
    type: Literal["system"]
    subtype: Literal["init"]
    apiKeySource: Literal["env", "flag", "login"]
    cwd: str
    session_id: str
    model: str
    permissionMode: str


class CursorMessageContent(BaseModel):
    type: Literal["text"]
    text: str


class CursorMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: list[CursorMessageContent]


class CursorUserMessage(BaseModel):
    type: Literal["user"]
    message: CursorMessage
    session_id: str


class CursorAssistantMessage(BaseModel):
    type: Literal["assistant"]
    message: CursorMessage
    session_id: str
    model_call_id: str | None = None
    timestamp_ms: int | None = None


class CursorThinkingBlock(BaseModel):
    type: Literal["thinking"]
    subtype: Literal["delta", "completed"]
    text: str | None = None
    session_id: str
    timestamp_ms: int


class CursorToolCall(BaseModel):
    type: Literal["tool_call"]
    subtype: Literal["started", "completed"]
    call_id: str
    tool_call: dict[str, Any]
    session_id: str
    model_call_id: str
    timestamp_ms: int


class CursorUsage(BaseModel):
    inputTokens: int
    outputTokens: int
    cacheReadTokens: int
    cacheWriteTokens: int
    totalCost: float | None = None
    cost: float | None = None

    def reported_cost_usd(self) -> float | None:
        """Return authoritative USD cost when the CLI includes it on usage."""
        if self.totalCost is not None:
            return self.totalCost
        if self.cost is not None:
            return self.cost
        return None


class CursorResult(BaseModel):
    type: Literal["result"]
    subtype: str
    duration_ms: int
    duration_api_ms: int
    is_error: bool
    result: str
    usage: CursorUsage | None = None
    session_id: str
    request_id: str | None = None


class CursorInteractionQuery(BaseModel):
    type: Literal["interaction_query"]
    subtype: str | None = None
    query_type: str | None = None
    session_id: str
    timestamp_ms: int | None = None
    query: dict[str, Any] | None = None
    response: dict[str, Any] | None = None


Event = TypeAdapter(
    Annotated[
        Union[
            CursorSystemEvent,
            CursorUserMessage,
            CursorAssistantMessage,
            CursorThinkingBlock,
            CursorToolCall,
            CursorResult,
            CursorInteractionQuery,
        ],
        Field(discriminator="type"),
    ]
)


class CursorCli(BaseInstalledAgent):
    """
    The Cursor CLI agent uses the Cursor AI command-line tool to solve tasks.

    Parses the JSON lines emitted by ``cursor-agent --output-format=stream-json`` (captured
    to ``cursor-cli.txt``) into an ATIF trajectory.
    See https://cursor.com/docs/cli/reference/output-format.

    Stdout JSON line types and subtypes handled here:
        system        - system event
            init        - initialization
        user          - user message
        assistant     - assistant message
        thinking      - model thinking block (subtypes: delta, completed)
        tool_call     - tool call (subtypes: started, completed)
        interaction_query - permission-prompt request/response events
        result        - final result / completion (errors indicated via is_error)
    """

    SUPPORTS_ATIF: bool = True

    _OUTPUT_FILENAME = "cursor-cli.txt"
    _REMOTE_CURSOR_SECRETS_DIR = PurePosixPath("/tmp/cursor-secrets")

    # Per-million-token USD rates from https://cursor.com/docs/models-and-pricing
    # (API pool table for Composer; Auto pool for auto). Converted to per-token below.
    _CURSOR_PRICING_PER_MILLION: dict[str, dict[str, float]] = {
        "composer-2.5": {
            "input": 0.5,
            "output": 2.5,
            "cache_read": 0.2,
            "cache_write": 0.5,
        },
        "composer-2": {
            "input": 0.5,
            "output": 2.5,
            "cache_read": 0.2,
            "cache_write": 0.5,
        },
        "composer-2-fast": {
            "input": 3.0,
            "output": 15.0,
            "cache_read": 0.6,
            "cache_write": 3.0,
        },
        "composer-1.5": {
            "input": 3.5,
            "output": 17.5,
            "cache_read": 0.35,
            "cache_write": 3.5,
        },
        "composer-1": {
            "input": 1.25,
            "output": 10.0,
            "cache_read": 0.125,
            "cache_write": 1.25,
        },
        "auto": {
            "input": 1.25,
            "output": 6.0,
            "cache_read": 0.25,
            "cache_write": 1.25,
        },
    }
    _CURSOR_MODEL_ALIASES: dict[str, str] = {
        "composer-2-5": "composer-2.5",
        "composer2.5": "composer-2.5",
        "composer2": "composer-2",
        "composer-2-fast-mode": "composer-2-fast",
        "grok-4-6": "grok-4.6",
        "grok-4.6-xhigh": "grok-4.6",
        "cursor-grok-4.6": "grok-4.6",
        "cursor-grok-4.6-xhigh": "grok-4.6",
    }
    # `agent --list-models` ids. Harbor keeps cursor/grok-4.6; the CLI flag
    # is the Extra High SKU (Codex ultra analogue).
    _CURSOR_CLI_MODEL_IDS: dict[str, str] = {
        "grok-4.6": "cursor-grok-4.6-xhigh",
        "grok-4-6": "cursor-grok-4.6-xhigh",
        "grok-4.6-xhigh": "cursor-grok-4.6-xhigh",
        "cursor-grok-4.6": "cursor-grok-4.6-xhigh",
        "cursor-grok-4.6-xhigh": "cursor-grok-4.6-xhigh",
    }
    _CURSOR_LOGIN_DOMAIN = "cursor"

    CLI_FLAGS = [
        CliFlag(
            "mode",
            cli="--mode",
            type="enum",
            choices=["plan", "ask"],
        ),
    ]

    @staticmethod
    def name() -> str:
        return AgentName.CURSOR_CLI.value

    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; cursor-agent --version'

    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(
            environment,
            command="apt-get update && apt-get install -y curl",
            env={"DEBIAN_FRONTEND": "noninteractive"},
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "curl https://cursor.com/install -fsS | bash && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                "cursor-agent --version"
            ),
        )
        skills_command = self._build_register_skills_command()
        if skills_command:
            await self.exec_as_agent(environment, command=skills_command)

    def _parse_stdout(self) -> list[dict[str, Any]]:
        """Read and parse JSON lines from the cursor-cli stdout file."""
        output_path = self.logs_dir / self._OUTPUT_FILENAME
        if not output_path.exists():
            return []

        events: list[dict[str, Any]] = []
        for line in output_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    @staticmethod
    def _build_agent_step(
        event: CursorAssistantMessage,
        step_id: int,
        thinking: list[CursorThinkingBlock],
    ) -> Step:
        """Build an agent Step from an assistant message and accumulated thinking blocks."""
        timestamp = (
            datetime.fromtimestamp(
                event.timestamp_ms / 1000, tz=timezone.utc
            ).isoformat()
            if event.timestamp_ms is not None
            else None
        )
        reasoning_content = "".join(content.text or "" for content in thinking).strip()
        return Step(
            step_id=step_id,
            timestamp=timestamp,
            source="agent",
            message="".join(content.text for content in event.message.content).strip(),
            reasoning_content=reasoning_content or None,
        )

    def _apply_result_event(
        self, event: CursorResult, final_metrics: FinalMetrics
    ) -> None:
        """Accumulate final metrics from result events (multiple per session)."""
        extra: dict[str, Any] = dict(final_metrics.extra or {})
        extra["duration_ms"] = extra.get("duration_ms", 0) + event.duration_ms
        extra["duration_api_ms"] = (
            extra.get("duration_api_ms", 0) + event.duration_api_ms
        )
        if event.request_id is not None:
            extra["request_id"] = event.request_id
        if event.usage is not None:
            usage_totals: dict[str, int] = dict(
                extra.get(
                    "usage_totals",
                    {
                        "inputTokens": 0,
                        "outputTokens": 0,
                        "cacheReadTokens": 0,
                        "cacheWriteTokens": 0,
                    },
                )
            )
            usage_totals["inputTokens"] += event.usage.inputTokens
            usage_totals["outputTokens"] += event.usage.outputTokens
            usage_totals["cacheReadTokens"] += event.usage.cacheReadTokens
            usage_totals["cacheWriteTokens"] += event.usage.cacheWriteTokens
            extra["usage_totals"] = usage_totals

            final_metrics.total_prompt_tokens = (
                (final_metrics.total_prompt_tokens or 0)
                + event.usage.inputTokens
                + event.usage.cacheReadTokens
                + event.usage.cacheWriteTokens
            )
            final_metrics.total_completion_tokens = (
                final_metrics.total_completion_tokens or 0
            ) + event.usage.outputTokens
            final_metrics.total_cached_tokens = (
                final_metrics.total_cached_tokens or 0
            ) + event.usage.cacheReadTokens

            reported_cost = event.usage.reported_cost_usd()
            if reported_cost is not None:
                final_metrics.total_cost_usd = (
                    final_metrics.total_cost_usd or 0.0
                ) + reported_cost
                extra["cost_source"] = "cursor_cli"
        final_metrics.extra = extra

    @classmethod
    def _model_slug(cls, model_name: str) -> str:
        slug = model_name.split("/", 1)[-1].lower()
        return cls._CURSOR_MODEL_ALIASES.get(slug, slug)

    @classmethod
    def _cursor_builtin_pricing(cls, model_name: str) -> dict[str, float] | None:
        """Return per-token rates for known Cursor/Composer models, if any."""
        rates = cls._CURSOR_PRICING_PER_MILLION.get(cls._model_slug(model_name))
        if rates is None:
            return None
        return {key: value / 1_000_000 for key, value in rates.items()}

    @staticmethod
    def _cost_from_token_rates(
        usage_totals: dict[str, int], rates: dict[str, float]
    ) -> float:
        input_rate = rates["input"]
        output_rate = rates["output"]
        cache_read_rate = rates.get("cache_read", input_rate)
        cache_write_rate = rates.get("cache_write", input_rate)
        return (
            usage_totals.get("inputTokens", 0) * input_rate
            + usage_totals.get("cacheReadTokens", 0) * cache_read_rate
            + usage_totals.get("cacheWriteTokens", 0) * cache_write_rate
            + usage_totals.get("outputTokens", 0) * output_rate
        )

    def _resolve_pricing_rates(self) -> tuple[dict[str, float], str] | None:
        """Resolve per-token rates from built-in Cursor pricing or LiteLLM."""
        if not self.model_name:
            return None

        builtin = self._cursor_builtin_pricing(self.model_name)
        if builtin is not None:
            return builtin, "cursor_pricing"

        try:
            import litellm
        except ImportError:
            self.logger.debug(
                "litellm not available and no built-in pricing for model '%s'; "
                "leaving cursor-cli cost_usd as None",
                self.model_name,
            )
            return None

        pricing: dict[str, Any] | None = None
        for key in (self.model_name, self.model_name.split("/", 1)[-1]):
            entry = litellm.model_cost.get(key)
            if entry:
                pricing = entry
                break

        if pricing is None:
            self.logger.debug(
                "No pricing entry for model '%s'; leaving cursor-cli cost_usd as None",
                self.model_name,
            )
            return None

        input_rate = pricing.get("input_cost_per_token") or 0.0
        output_rate = pricing.get("output_cost_per_token") or 0.0
        cache_read_rate = pricing.get("cache_read_input_token_cost", input_rate)
        if cache_read_rate is None:
            cache_read_rate = input_rate
        cache_write_rate = pricing.get("cache_creation_input_token_cost", input_rate)
        if cache_write_rate is None:
            cache_write_rate = input_rate

        return (
            {
                "input": input_rate,
                "output": output_rate,
                "cache_read": cache_read_rate,
                "cache_write": cache_write_rate,
            },
            "litellm",
        )

    def _compute_cost_from_usage_totals(
        self, usage_totals: dict[str, int]
    ) -> tuple[float, str] | None:
        """Estimate USD cost from token usage when the CLI omits dollar cost.

        Uses built-in Cursor/Composer rates first, then LiteLLM's pricing table.
        Returns None rather than $0 when pricing is unavailable.
        """
        resolved = self._resolve_pricing_rates()
        if resolved is None:
            return None
        rates, source = resolved
        return self._cost_from_token_rates(usage_totals, rates), source

    def _finalize_cost_metrics(self, final_metrics: FinalMetrics) -> None:
        """Fill total_cost_usd from token usage when the CLI did not report cost."""
        if final_metrics.total_cost_usd is not None:
            return

        extra = final_metrics.extra or {}
        usage_totals = extra.get("usage_totals")
        if not isinstance(usage_totals, dict):
            return

        estimated = self._compute_cost_from_usage_totals(usage_totals)
        if estimated is None:
            return

        cost, source = estimated
        final_metrics.total_cost_usd = cost
        extra = dict(extra)
        extra["cost_source"] = source
        final_metrics.extra = extra

    @staticmethod
    def _normalize_tool_result_content(result: Any) -> str | None:
        """Normalize Cursor tool results into ATIF observation content."""
        if result is None:
            return None
        if isinstance(result, str):
            return result
        return json.dumps(result)

    @staticmethod
    def _apply_tool_call_event(event: CursorToolCall, step: Step) -> None:
        """Attach a completed tool call and its result to an existing agent step.

        Started events are skipped because the completed event carries both
        arguments and result, making the started event redundant.
        """
        if event.subtype != "completed":
            return
        if step.tool_calls is None:
            step.tool_calls = []
            step.observation = Observation(results=[])
        for tool_name, tool_call in event.tool_call.items():
            if not isinstance(tool_call, dict):
                continue
            args = tool_call.get("args")
            if not isinstance(args, dict):
                args = {}
            step.tool_calls.append(
                ToolCall(
                    tool_call_id=event.call_id,
                    function_name=tool_name,
                    arguments=args,
                )
            )
            step.observation.results.append(  # type: ignore[union-attr]
                ObservationResult(
                    source_call_id=event.call_id,
                    content=CursorCli._normalize_tool_result_content(
                        tool_call.get("result")
                    ),
                )
            )

    def _convert_events_to_trajectory(self, events: list[dict[str, Any]]) -> Trajectory:
        """Convert cursor-cli events to an ATIF trajectory."""
        session_id: str | None = None
        final_metrics = FinalMetrics()

        step_id = 1
        steps = []
        call_id_map: dict[str, Step] = {}
        thinking: list[CursorThinkingBlock] = []

        for event_dict in events:
            try:
                event = Event.validate_python(event_dict)
            except ValidationError as exc:
                self.logger.debug(
                    "Skipping unsupported cursor-cli event type %r: %s",
                    event_dict.get("type"),
                    exc,
                )
                continue
            # Use match statement to handle the different event types
            match event:
                case CursorSystemEvent():
                    session_id = event.session_id
                case CursorUserMessage():
                    steps.append(
                        Step(
                            step_id=step_id,
                            source="user",
                            message="".join(
                                content.text for content in event.message.content
                            ).strip(),
                        )
                    )
                    step_id += 1
                case CursorAssistantMessage():
                    step = self._build_agent_step(event, step_id, thinking)
                    thinking = []
                    steps.append(step)
                    step_id += 1
                    if event.model_call_id is not None:
                        call_id_map[event.model_call_id] = step

                case CursorThinkingBlock():
                    if event.text:
                        thinking.append(event)
                case CursorToolCall():
                    step = call_id_map.get(event.model_call_id)
                    if step is None:
                        # Tool call with no preceding assistant message — create an implicit agent step.
                        step = Step(step_id=step_id, source="agent", message="")
                        steps.append(step)
                        step_id += 1
                        call_id_map[event.model_call_id] = step
                    self._apply_tool_call_event(event, step)
                case CursorResult():
                    self._apply_result_event(event, final_metrics)
                case CursorInteractionQuery():
                    continue
                case _:
                    raise ValueError(f"Unsupported event type: {event.type}")

        self._finalize_cost_metrics(final_metrics)
        final_metrics.total_steps = len(steps)

        return Trajectory(
            schema_version="ATIF-v1.6",
            session_id=session_id or "unknown",
            agent=Agent(
                name="cursor-cli",
                version=self.version() or "unknown",
                model_name=self.model_name,
            ),
            steps=steps,
            final_metrics=final_metrics,
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        events = self._parse_stdout()
        if not events:
            return

        try:
            trajectory = self._convert_events_to_trajectory(events)
        except Exception:
            self.logger.exception("Failed to convert cursor-cli events to trajectory")
            return

        trajectory_path = self.logs_dir / "trajectory.json"
        try:
            trajectory_path.write_text(
                format_trajectory_json(trajectory.to_json_dict())
            )
            self.logger.debug(f"Wrote cursor-cli trajectory to {trajectory_path}")
        except OSError as exc:
            self.logger.debug(
                f"Failed to write trajectory file {trajectory_path}: {exc}"
            )

        if trajectory.final_metrics:
            fm = trajectory.final_metrics
            context.cost_usd = fm.total_cost_usd
            context.n_input_tokens = fm.total_prompt_tokens or 0
            context.n_output_tokens = fm.total_completion_tokens or 0
            context.n_cache_tokens = fm.total_cached_tokens or 0

    def _build_register_mcp_servers_command(self) -> str | None:
        """Return a shell command that writes MCP config to ~/.cursor/mcp.json."""
        if not self.mcp_servers:
            return None
        servers: dict[str, dict[str, Any]] = {}
        for server in self.mcp_servers:
            if server.transport == "stdio":
                servers[server.name] = {"command": server.command, "args": server.args}
            else:  # sse or streamable-http
                servers[server.name] = {"url": server.url}
        config = json.dumps({"mcpServers": servers}, indent=2)
        escaped = shlex.quote(config)
        return f"mkdir -p ~/.cursor && echo {escaped} > ~/.cursor/mcp.json"

    @staticmethod
    def host_auth_json_candidates() -> tuple[Path, ...]:
        """Login store locations used by `cursor-agent` on Linux/Docker.

        Darwin ``agent login`` stores tokens in the macOS keychain, not a file.
        Harbor exports that keychain into ``~/.cursor/auth.json`` so Linux
        trials can read the login store. Linux/Docker reads
        ``$XDG_CONFIG_HOME/cursor/auth.json`` (default ``~/.config/cursor``).
        """
        home = Path.home()
        xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
        return (
            home / ".cursor" / "auth.json",
            xdg / "cursor" / "auth.json",
        )

    @classmethod
    def darwin_keychain_ids(
        cls, domain: str = _CURSOR_LOGIN_DOMAIN
    ) -> tuple[str, str, str]:
        """Return (account, access-token service, refresh-token service)."""
        name = domain.strip() or cls._CURSOR_LOGIN_DOMAIN
        return f"{name}-user", f"{name}-access-token", f"{name}-refresh-token"

    @staticmethod
    def _read_macos_keychain_password(*, account: str, service: str) -> str:
        result = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-a",
                account,
                "-s",
                service,
                "-w",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip().splitlines()
            hint = detail[0][:160] if detail else f"exit {result.returncode}"
            raise ValueError(
                f"macOS keychain item {service!r} for {account!r} is missing "
                f"({hint}). Run `agent login`."
            )
        secret = result.stdout.rstrip("\n")
        if not secret:
            raise ValueError(
                f"macOS keychain item {service!r} for {account!r} is empty. "
                "Run `agent login`."
            )
        return secret

    @classmethod
    def _write_auth_json_from_darwin_keychain(cls, dest: Path) -> Path:
        """Export `agent login` keychain tokens into a Linux-readable auth.json."""
        account, access_service, refresh_service = cls.darwin_keychain_ids()
        access_token = cls._read_macos_keychain_password(
            account=account, service=access_service
        )
        refresh_token = cls._read_macos_keychain_password(
            account=account, service=refresh_service
        )
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(
                {"accessToken": access_token, "refreshToken": refresh_token},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        dest.chmod(0o600)
        return dest

    @classmethod
    def export_host_login_store(cls, dest: Path | None = None) -> Path:
        """Materialize a host auth.json for Docker injection.

        On Darwin, `agent login` writes the macOS keychain. Export that into
        ``~/.cursor/auth.json`` (or ``dest``). On Linux, return an existing
        login file.
        """
        target = Path(dest) if dest is not None else cls.host_auth_json_candidates()[0]
        if sys.platform == "darwin":
            return cls._write_auth_json_from_darwin_keychain(target)
        if target.is_file() and target.stat().st_size > 0:
            return target
        for candidate in cls.host_auth_json_candidates():
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        raise ValueError(
            "Cursor login store is missing. Run `agent login`. Expected "
            "~/.cursor/auth.json (macOS export) or ~/.config/cursor/auth.json "
            "(Linux)."
        )

    @classmethod
    def cli_model_id(cls, model_name: str) -> str:
        """Map Harbor ``provider/model`` to a `cursor-agent --model` id."""
        slug = model_name.split("/", 1)[-1]
        return cls._CURSOR_CLI_MODEL_IDS.get(slug, slug)

    def _resolve_auth_json_path(self) -> Path | None:
        """Resolve which Cursor auth.json to inject, if any.

        Defaults to None (CURSOR_API_KEY auth). Opt into login-store auth via:
          - CURSOR_AUTH_JSON_PATH=<path> → use that specific file
          - CURSOR_FORCE_AUTH_JSON=<truthy> → use ~/.cursor/auth.json
            (or ~/.config/cursor/auth.json); on Darwin, export the keychain
            login into that file when it is missing
        """
        explicit = self._get_env("CURSOR_AUTH_JSON_PATH")
        if explicit:
            path = Path(explicit).expanduser()
            if not path.is_file():
                raise ValueError(
                    f"CURSOR_AUTH_JSON_PATH points to non-existent file: {explicit}"
                )
            return path

        if parse_bool_env_value(
            self._get_env("CURSOR_FORCE_AUTH_JSON"),
            name="CURSOR_FORCE_AUTH_JSON",
            default=False,
        ):
            for candidate in self.host_auth_json_candidates():
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate
            if sys.platform == "darwin":
                dest = self.host_auth_json_candidates()[0]
                return self._write_auth_json_from_darwin_keychain(dest)
            raise ValueError(
                "CURSOR_FORCE_AUTH_JSON is set but no Cursor login store was found. "
                "Run `agent login`, then retry. On macOS the login lives in the "
                "keychain and is exported to ~/.cursor/auth.json; on Linux it is "
                "~/.config/cursor/auth.json."
            )

        return None

    def _should_force_login(self) -> bool:
        """Whether to drop CURSOR_API_KEY so the CLI bills the Cursor subscription."""
        return parse_bool_env_value(
            self._get_env("CURSOR_FORCE_AUTH_JSON"),
            name="CURSOR_FORCE_AUTH_JSON",
            default=False,
        ) or bool(self._get_env("CURSOR_AUTH_JSON_PATH"))

    async def _inject_auth_json(
        self,
        environment: BaseEnvironment,
        auth_json_path: Path,
        env: dict[str, str],
    ) -> None:
        """Upload host auth.json into the trial at both Cursor CLI lookup paths."""
        remote_secrets_dir = self._REMOTE_CURSOR_SECRETS_DIR.as_posix()
        remote_tmp = (self._REMOTE_CURSOR_SECRETS_DIR / "auth.json").as_posix()
        await self.exec_as_agent(
            environment,
            command=(
                f"mkdir -p {shlex.quote(remote_secrets_dir)} "
                "~/.cursor ~/.config/cursor"
            ),
            env=env,
        )
        await environment.upload_file(str(auth_json_path), remote_tmp)
        if environment.default_user is not None:
            await self.exec_as_root(
                environment,
                command=f"chown {environment.default_user} {shlex.quote(remote_tmp)}",
            )
        await self.exec_as_agent(
            environment,
            command=(
                f"cp {shlex.quote(remote_tmp)} ~/.cursor/auth.json\n"
                f"cp {shlex.quote(remote_tmp)} ~/.config/cursor/auth.json\n"
                "chmod 600 ~/.cursor/auth.json ~/.config/cursor/auth.json"
            ),
            env=env,
        )
        self.logger.debug("Cursor auth: using auth.json from %s", auth_json_path)

    def _build_register_skills_command(self) -> str | None:
        """Return a shell command that copies Harbor skills to Cursor's skills dir."""
        if not self.skills_dir:
            return None
        skills_dir = shlex.quote(self.skills_dir)
        return (
            f"if [ -d {skills_dir} ]; then "
            "mkdir -p ~/.cursor/skills && "
            f"cp -r {skills_dir}/* ~/.cursor/skills/ 2>/dev/null || true; "
            "fi"
        )

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        escaped_instruction = shlex.quote(instruction)

        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")

        model = self.cli_model_id(self.model_name)

        # Auth resolution mirrors Codex:
        #   1. CURSOR_AUTH_JSON_PATH=<path> → upload that auth.json
        #   2. CURSOR_FORCE_AUTH_JSON=<truthy> → upload ~/.cursor/auth.json
        #   3. CURSOR_AUTH_TOKEN → subscription token env (no API key)
        #   4. Default: CURSOR_API_KEY
        force_login = self._should_force_login()
        auth_json_path = self._resolve_auth_json_path()
        auth_token = (self._get_env("CURSOR_AUTH_TOKEN") or "").strip()
        api_key = (self._get_env("CURSOR_API_KEY") or "").strip()

        if force_login and auth_json_path is None and not auth_token:
            raise ValueError(
                "CURSOR_FORCE_AUTH_JSON is set but no Cursor login store or "
                "CURSOR_AUTH_TOKEN was found. Run `agent login`."
            )

        env: dict[str, str] = {}
        if auth_json_path is not None:
            self.logger.debug("Cursor auth: using auth.json from %s", auth_json_path)
            await self._inject_auth_json(environment, auth_json_path, env)
        elif auth_token and (force_login or not api_key):
            self.logger.debug("Cursor auth: using CURSOR_AUTH_TOKEN")
            env["CURSOR_AUTH_TOKEN"] = auth_token
        elif api_key and not force_login:
            self.logger.debug("Cursor auth: using CURSOR_API_KEY")
            env["CURSOR_API_KEY"] = api_key
        else:
            raise ValueError(
                "Cursor CLI auth is required. Use one of:\n"
                "  - Subscription: `agent login`, then "
                "CURSOR_FORCE_AUTH_JSON=1 (injects ~/.cursor/auth.json)\n"
                "  - Subscription token: CURSOR_AUTH_TOKEN\n"
                "  - API key: CURSOR_API_KEY"
            )

        mcp_command = self._build_register_mcp_servers_command()
        if mcp_command:
            await self.exec_as_agent(environment, command=mcp_command, env=env)

        cli_flags = self.build_cli_flags()
        extra_flags = (cli_flags + " ") if cli_flags else ""

        await self.exec_as_agent(
            environment,
            command=(
                'export PATH="$HOME/.local/bin:$PATH"; '
                f"cursor-agent --yolo --print --output-format=stream-json {extra_flags}--model={model} -- {escaped_instruction} "
                f"2>&1 | stdbuf -oL tee /logs/agent/{self._OUTPUT_FILENAME}"
            ),
            env=env,
        )
