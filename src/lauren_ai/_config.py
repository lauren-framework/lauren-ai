"""Configuration dataclasses for ``lauren-ai``.

This module provides two frozen dataclasses:

* :class:`LLMConfig` — provider connection details and per-call defaults.
* :class:`AgentConfig` — agentic loop behaviour and safety limits.

Both are immutable (``frozen=True``).  Use the ``replace()`` helper from
:mod:`dataclasses` or the provider-specific classmethods to create modified
copies.

Example usage::

    from lauren_ai import LLMConfig, AgentConfig

    cfg = LLMConfig.for_anthropic(model="claude-opus-4-6")
    agent_cfg = AgentConfig(max_turns=5, max_cost_usd=0.10)
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from lauren_ai._transport._options import RequestOptions

__all__ = [
    "ApiKeyProvider",
    "ResponsesOptions",
    "LLMConfig",
    "AgentConfig",
    "MODEL_CONTEXT_WINDOWS",
    "DEFAULT_CONTEXT_WINDOW",
    "context_window_for",
]

if TYPE_CHECKING:
    from lauren_ai._transport._mock import MockTransport


#: A source of an API key that is asked for a fresh value before **every**
#: provider request, so a short-lived token (an OAuth access token, a vault
#: lease) can be refreshed without rebuilding the config.  It may be a plain
#: callable or a coroutine function; it must return a non-empty ``str``.
#: Currently supported for ``provider="openai"`` and
#: ``provider="openai_responses"``, and requires ``openai>=1.106.0``.
ApiKeyProvider: TypeAlias = Callable[[], Awaitable[str] | str]


@dataclass(frozen=True)
class ResponsesOptions:
    """Mechanics of the OpenAI Responses transport that a deployment may need to adjust.

    Carried on :attr:`LLMConfig.responses_options` and read only by
    ``provider="openai_responses"``.  The options are generic hooks: they encode
    no policy for any one service.  A service that accepts only a subset of the
    Responses API (a gateway, a plan-based endpoint) states that subset here.

    :param store: When not ``None``, sent as the request's ``store`` field.
        ``None`` leaves it to the service default.  With ``store=False`` the
        service keeps no conversation state, so the transport always resends the
        whole history in ``input`` and never uses ``previous_response_id``.
    :param stream_only: Always send ``stream: true``.  A ``complete(stream=False)``
        call reads the stream to its end and assembles the
        :class:`~lauren_ai._transport.Completion` itself.  For endpoints that
        reject non-streaming requests.
    :param omit: Names of top-level request fields that are never sent, however
        they were set (for example ``{"temperature", "max_output_tokens"}``).
        Applied to the finished request body, including fields that arrived
        through ``RequestOptions.provider`` or ``extra_body``.
    :param request_transform: Called last, with the finished request body
        (the JSON the SDK will send) and returning the body to send.  It may
        remove or reshape fields, including the ``input`` items and ``tools``.
        It must not change ``stream`` (the transport relies on it).  It may
        return the same dict, mutated, or a new one.
    """

    store: bool | None = None
    stream_only: bool = False
    omit: frozenset[str] = frozenset()
    request_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.store is not None and not isinstance(self.store, bool):
            raise TypeError("ResponsesOptions.store must be a bool or None")
        if not isinstance(self.stream_only, bool):
            raise TypeError("ResponsesOptions.stream_only must be a bool")
        if isinstance(self.omit, (str, bytes)):
            # A bare string would silently become a set of single characters.
            raise TypeError("ResponsesOptions.omit must be a collection of field names, not a str")
        omit = frozenset(self.omit)
        if not all(isinstance(name, str) and name for name in omit):
            raise TypeError("ResponsesOptions.omit must contain non-empty str field names")
        object.__setattr__(self, "omit", omit)
        if self.request_transform is not None and not callable(self.request_transform):
            raise TypeError("ResponsesOptions.request_transform must be callable or None")


#: Providers whose ``api_key`` may be an :data:`ApiKeyProvider`.
_CALLABLE_API_KEY_PROVIDERS = frozenset({"openai", "openai_responses"})


# ---------------------------------------------------------------------------
# Model context windows
# ---------------------------------------------------------------------------
#
# Total token capacity (input + output) of each model.  Used to derive a hard
# pre-send budget so a request can never exceed the model's window — see
# :attr:`AgentConfig.usable_context_budget` and the runner's pre-send guard.
#
# Keys are matched as substrings of the (lower-cased) model id, longest key
# wins, so a family prefix (``"claude-opus-4"``) covers every point release
# (``"claude-opus-4-8"``).  Unknown / proxied models fall back to
# :data:`DEFAULT_CONTEXT_WINDOW`; callers that front a non-standard endpoint
# should set an explicit override instead of relying on the default.

DEFAULT_CONTEXT_WINDOW: int = 200_000

MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # Anthropic Claude — the 4.x Opus/Sonnet tiers expose a 1M-token window.
    "claude-opus-4": 1_000_000,
    "claude-sonnet-4": 1_000_000,
    "claude-haiku-4": 200_000,
    "claude-3-5": 200_000,
    "claude-3": 200_000,
    # OpenAI
    "gpt-4.1": 1_000_000,
    "gpt-4o": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5": 16_385,
    "o1": 200_000,
    "o3": 200_000,
    # Ollama / local (conservative defaults)
    "llama3.1": 128_000,
    "llama3.2": 128_000,
    "llama3": 8_192,
    "mistral": 32_768,
    "qwen": 32_768,
}


def context_window_for(model: str, default: int = DEFAULT_CONTEXT_WINDOW) -> int:
    """Return the total context-window size (in tokens) for *model*.

    Matches the longest :data:`MODEL_CONTEXT_WINDOWS` key contained in the
    lower-cased model id, so family prefixes cover point releases.  Returns
    *default* for unknown / proxied models — pass ``default=0`` to let callers
    distinguish "the registry knows this model" from "fell back" (e.g. so a
    user-supplied catch-all can take over only for genuinely-unknown models).

    :param model: The model identifier, e.g. ``"claude-opus-4-8"``.
    :type model: str
    :param default: Value returned when no registry key matches the model.
        Defaults to :data:`DEFAULT_CONTEXT_WINDOW`.
    :type default: int
    :return: Context-window size in tokens, or *default* when unknown.
    :rtype: int
    """
    needle = model.lower()
    best_key = ""
    for key in MODEL_CONTEXT_WINDOWS:
        if key in needle and len(key) > len(best_key):
            best_key = key
    return MODEL_CONTEXT_WINDOWS[best_key] if best_key else default


# Minimum head-room reserved on top of the requested completion size to absorb
# token-count inaccuracy (count_tokens vs. the real tokeniser) and per-request
# framing overhead.  The reserve scales with the window (see usable budget).
_CONTEXT_RESERVE_MIN: int = 4_000


# ---------------------------------------------------------------------------
# LLMConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    """Immutable configuration for an LLM provider connection.

    :param provider: The backend provider.  One of ``"anthropic"``,
        ``"openai"`` (Chat Completions), ``"openai_responses"`` (the OpenAI
        Responses API), ``"ollama"``, or ``"litellm"``.
    :type provider: Literal["anthropic", "openai", "openai_responses", "ollama", "litellm"]
    :param model: The model identifier, e.g. ``"claude-opus-4-6"`` or
        ``"gpt-4o"``.
    :type model: str
    :param api_key: Provider API key.  When *None* the provider-specific
        environment variable is used (e.g. ``ANTHROPIC_API_KEY``).  For
        ``provider="openai"`` and ``provider="openai_responses"`` it may
        instead be an :data:`ApiKeyProvider`: a
        callable (sync or async) that returns the key and is called before
        every request, which suits short-lived tokens that refresh.  Other
        providers reject a callable with :class:`ValueError`.  The OpenAI
        SDK must be ``>=1.106.0`` for this; older releases are refused when
        the client is built.
    :type api_key: str | ApiKeyProvider | None
    :param base_url: Override the provider's default base URL.  Useful for
        proxies, self-hosted deployments, or Ollama.
    :type base_url: str | None
    :param default_headers: Headers sent with every provider request.  Useful
        for gateways and OpenAI-compatible deployments with custom auth.
    :type default_headers: Mapping[str, str] | None
    :param default_query: Query parameters sent with every provider request.
    :type default_query: Mapping[str, Any] | None
    :param client_options: Additional validated options for the official async
        provider client, such as a custom HTTP client.
    :type client_options: Mapping[str, Any] | None
    :param request_options: Default per-request provider options.
    :type request_options: RequestOptions | None
    :param max_tokens: Maximum tokens to generate per completion call.
    :type max_tokens: int
    :param temperature: Sampling temperature (0.0–2.0 for most providers).
    :type temperature: float
    :param top_p: Optional nucleus-sampling value.
    :type top_p: float | None
    :param max_completion_tokens: Provider-native output limit where distinct
        from legacy max_tokens.
    :type max_completion_tokens: int | None
    :param timeout: HTTP request timeout in seconds.
    :type timeout: float
    :param max_retries: Maximum number of automatic retries on transient
        errors.
    :type max_retries: int
    :param cache_system_prompt: Enable Anthropic prompt caching for the
        system prompt.  No-op on other providers.
    :type cache_system_prompt: bool
    :param cache_tools: Enable Anthropic prompt caching for the tool
        definitions.  No-op on other providers.
    :type cache_tools: bool
    :param embed_model: Model to use for embedding calls.  Defaults to
        ``model`` when *None*.
    :type embed_model: str | None
    :param embed_dimensions: Desired embedding dimensionality.  Passed to
        providers that support truncated embeddings.
    :type embed_dimensions: int | None
    :param responses_options: Mechanics of the OpenAI Responses transport
        (``store``, ``stream_only``, ``omit``, ``request_transform``).  Valid
        only with ``provider="openai_responses"``.
    :type responses_options: ResponsesOptions | None
    """

    provider: Literal["anthropic", "openai", "openai_responses", "ollama", "litellm"]
    model: str
    api_key: str | ApiKeyProvider | None = field(default=None)
    base_url: str | None = field(default=None)
    default_headers: Mapping[str, str] | None = field(default=None)
    default_query: Mapping[str, Any] | None = field(default=None)
    client_options: Mapping[str, Any] | None = field(default=None)
    request_options: RequestOptions | None = field(default=None)
    max_tokens: int = field(default=4096)
    temperature: float = field(default=1.0)
    top_p: float | None = field(default=None)
    max_completion_tokens: int | None = field(default=None)
    timeout: float = field(default=60.0)
    max_retries: int = field(default=3)
    # Prompt caching (Anthropic only — silently ignored elsewhere)
    cache_system_prompt: bool = field(default=False)
    cache_tools: bool = field(default=False)
    # Incremental conversation caching: mark the last message as a cache
    # breakpoint each turn so the file-heavy history prefix is served from
    # cache instead of re-billed at full input price (PRD-132 L0).
    cache_conversation: bool = field(default=False)
    # Embeddings
    embed_model: str | None = field(default=None)
    embed_dimensions: int | None = field(default=None)
    # OpenAI Responses transport mechanics (``provider="openai_responses"`` only)
    responses_options: ResponsesOptions | None = field(default=None)

    def __post_init__(self) -> None:
        """Validate and snapshot mapping-valued configuration.

        Frozen dataclasses only protect attribute assignment; copying the
        mappings prevents a caller from mutating provider defaults after a
        module has been constructed.
        """
        defaults = RequestOptions(
            extra_headers=self.default_headers,
            extra_query=self.default_query,
        )
        object.__setattr__(self, "default_headers", defaults.extra_headers)
        object.__setattr__(self, "default_query", defaults.extra_query)
        if self.client_options is not None:
            managed = {"api_key", "base_url", "timeout", "max_retries", "default_headers", "default_query"}
            overlap = managed.intersection(self.client_options)
            if overlap:
                names = ", ".join(sorted(overlap))
                raise ValueError(f"client_options cannot override managed LLMConfig fields: {names}")
            object.__setattr__(self, "client_options", MappingProxyType(dict(self.client_options)))
        if self.request_options is not None and not isinstance(self.request_options, RequestOptions):
            raise TypeError("request_options must be a RequestOptions instance")
        if callable(self.api_key) and self.provider not in _CALLABLE_API_KEY_PROVIDERS:
            raise ValueError(
                "api_key may be a callable only for provider='openai' or provider='openai_responses' "
                f"(got provider={self.provider!r}); pass a str instead"
            )
        if self.responses_options is not None:
            if not isinstance(self.responses_options, ResponsesOptions):
                raise TypeError("responses_options must be a ResponsesOptions instance")
            if self.provider != "openai_responses":
                raise ValueError(
                    f"responses_options applies only to provider='openai_responses' (got provider={self.provider!r})"
                )

    # ------------------------------------------------------------------
    # Classmethods / factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def for_anthropic(
        cls,
        model: str = "claude-opus-4-6",
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create a config pre-wired for Anthropic.

        The API key is read from the ``ANTHROPIC_API_KEY`` environment
        variable when *api_key* is ``None``.

        :param model: Anthropic model identifier.
            Defaults to ``"claude-opus-4-6"``.
        :type model: str
        :param api_key: Anthropic API key.  Falls back to
            ``os.environ["ANTHROPIC_API_KEY"]``.
        :type api_key: str | None
        :param kwargs: Additional keyword arguments forwarded verbatim to
            the :class:`LLMConfig` constructor.
        :return: A fully-initialised :class:`LLMConfig` for Anthropic.
        :rtype: LLMConfig
        """
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        return cls(
            provider="anthropic",
            model=model,
            api_key=resolved_key,
            **kwargs,
        )

    @classmethod
    def for_openai(
        cls,
        model: str = "gpt-4o",
        *,
        api_key: str | ApiKeyProvider | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create a config pre-wired for OpenAI.

        The API key is read from the ``OPENAI_API_KEY`` environment
        variable when *api_key* is ``None``.

        :param model: OpenAI model identifier.  Defaults to ``"gpt-4o"``.
        :type model: str
        :param api_key: OpenAI API key, or an :data:`ApiKeyProvider` called
            before every request (requires ``openai>=1.106.0``).  Falls back
            to ``os.environ["OPENAI_API_KEY"]``.
        :type api_key: str | ApiKeyProvider | None
        :param kwargs: Additional keyword arguments forwarded verbatim to
            the :class:`LLMConfig` constructor.
        :return: A fully-initialised :class:`LLMConfig` for OpenAI.
        :rtype: LLMConfig
        """
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        return cls(
            provider="openai",
            model=model,
            api_key=resolved_key,
            **kwargs,
        )

    @classmethod
    def for_openai_responses(
        cls,
        model: str = "gpt-4o",
        *,
        api_key: str | ApiKeyProvider | None = None,
        responses_options: ResponsesOptions | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create a config pre-wired for the OpenAI Responses API.

        Uses ``provider="openai_responses"``, which talks to ``POST /v1/responses``
        instead of Chat Completions.  The API key is read from the
        ``OPENAI_API_KEY`` environment variable when *api_key* is ``None``.

        :param model: Model identifier.  Defaults to ``"gpt-4o"``.
        :type model: str
        :param api_key: API key, or an :data:`ApiKeyProvider` called before every
            request (requires ``openai>=1.106.0``).  Falls back to
            ``os.environ["OPENAI_API_KEY"]``.
        :type api_key: str | ApiKeyProvider | None
        :param responses_options: Transport mechanics such as ``store``,
            ``stream_only``, ``omit`` and ``request_transform``.
        :type responses_options: ResponsesOptions | None
        :param kwargs: Additional keyword arguments forwarded verbatim to
            the :class:`LLMConfig` constructor.
        :return: A fully-initialised :class:`LLMConfig` for the Responses API.
        :rtype: LLMConfig
        """
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        return cls(
            provider="openai_responses",
            model=model,
            api_key=resolved_key,
            responses_options=responses_options,
            **kwargs,
        )

    @classmethod
    def for_ollama(
        cls,
        model: str = "llama3.2",
        *,
        base_url: str = "http://localhost:11434",
        **kwargs: Any,
    ) -> LLMConfig:
        """Create a config pre-wired for a local Ollama server.

        No API key is required.  The default ``base_url`` points to a
        locally-running Ollama instance.

        :param model: Ollama model tag, e.g. ``"llama3.2"`` or
            ``"mistral"``.  Defaults to ``"llama3.2"``.
        :type model: str
        :param base_url: Ollama server URL.
            Defaults to ``"http://localhost:11434"``.
        :type base_url: str
        :param kwargs: Additional keyword arguments forwarded verbatim to
            the :class:`LLMConfig` constructor.
        :return: A fully-initialised :class:`LLMConfig` for Ollama.
        :rtype: LLMConfig
        """
        return cls(
            provider="ollama",
            model=model,
            base_url=base_url,
            **kwargs,
        )

    @classmethod
    def for_testing(cls) -> tuple[LLMConfig, MockTransport]:
        """Create a test config paired with a :class:`~lauren_ai._transport._mock.MockTransport`.

        No network calls will ever be made.  Queue deterministic responses on
        the returned :class:`~lauren_ai._transport._mock.MockTransport`
        instance before running your code under test.

        :return: A 2-tuple of ``(LLMConfig, MockTransport)``.
        :rtype: tuple[LLMConfig, MockTransport]

        Example::

            cfg, mock = LLMConfig.for_testing()
            mock.queue_response(
                Completion(
                    id="test-1",
                    model="mock-model",
                    content="Hello!",
                    tool_calls=[],
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                )
            )
        """
        # Lazy import to avoid circular dependency at module level.
        from lauren_ai._transport._mock import MockTransport  # noqa: PLC0415

        mock = MockTransport()
        config = cls(
            provider="anthropic",  # provider is nominal for MockTransport
            model="mock-model",
            api_key="mock-key",
        )
        return config, mock


# ---------------------------------------------------------------------------
# AgentConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentConfig:
    """Immutable configuration for an agent's runtime behaviour.

    :param system_prompt: The system prompt sent to the LLM at the start of
        every turn.
    :type system_prompt: str
    :param max_turns: Maximum number of agentic loop iterations before
        :class:`~lauren_ai._exceptions.AgentMaxTurnsError` is raised.
    :type max_turns: int
    :param max_tokens_per_turn: Maximum output tokens requested per turn.
    :type max_tokens_per_turn: int
    :param temperature: Sampling temperature for this agent.  Overrides the
        :class:`LLMConfig` temperature when set.
    :type temperature: float
    :param top_p: Optional nucleus-sampling value for this agent.
    :type top_p: float | None
    :param max_completion_tokens: Provider-native output limit.
    :type max_completion_tokens: int | None
    :param request_options: Provider-specific and transport-level request
        options for each model call.
    :type request_options: RequestOptions | None
    :param memory_window_tokens: Sliding-window size in tokens for
        conversation history passed to the model.
    :type memory_window_tokens: int
    :param max_cost_usd: Hard cost budget in USD.  The runner checks after
        each turn and raises
        :class:`~lauren_ai._exceptions.AgentBudgetExceededError` when
        exceeded.  ``None`` means unlimited.
    :type max_cost_usd: float | None
    :param parallel_tool_calls: When ``True`` all tool calls in a single
        model turn are executed concurrently.  Defaults to ``False`` to
        preserve deterministic ordering guarantees.
    :type parallel_tool_calls: bool
    :param tool_error_policy: How to handle a tool execution error:

        * ``"raise"`` — re-raise the exception immediately.
        * ``"return_error"`` — send the error message back to the model as
          a tool result so it can decide how to proceed.
        * ``"skip"`` — silently omit the failing tool result.
    :type tool_error_policy: Literal["raise", "return_error", "skip"]
    :param thinking: Enable extended thinking (Anthropic only).
    :type thinking: bool
    :param thinking_budget_tokens: Token budget for the thinking phase when
        ``thinking=True``.
    :type thinking_budget_tokens: int
    :param reasoning_effort: OpenAI reasoning effort for o1/o3 models
        (``"low"``, ``"medium"``, or ``"high"``).  ``None`` means the
        provider default.
    :type reasoning_effort: Literal["low", "medium", "high"] | None
    :param include_reasoning_in_response: When ``True`` thinking blocks are
        included in the :class:`~lauren_ai._transport.Completion` response.
    :type include_reasoning_in_response: bool
    :param summarize_at: Fraction of ``memory_window_tokens`` at which the
        runner triggers an automatic context-window summarisation.  For
        example, ``0.8`` means "summarise when 80 % of the token budget is
        consumed".  Older turns are compressed into a single block that is
        prepended to the system prompt so it is always preserved.  ``None``
        (the default) disables summarisation — older messages are silently
        dropped as before.
    :type summarize_at: float | None
    :param summary_model: Model identifier to use for the summarisation LLM
        call.  Set this to a cheaper / faster model (e.g.
        ``"claude-haiku-4-5"``) to reduce cost while keeping the agent's
        main model for reasoning.  ``None`` (the default) reuses the same
        model as the agent.
    :type summary_model: str | None
    :param context_window: Total context-window size of the model in tokens.
        Drives the hard pre-send guard (:attr:`usable_context_budget`): before
        every provider call the runner measures the assembled request and
        truncates it to fit.  ``0`` (the default) disables the guard — used
        when the window is unknown.  Callers normally populate this from
        :func:`context_window_for` or an explicit override.
    :type context_window: int
    :param transport_max_retries: Maximum retries for one streaming provider
        step. This is distinct from the provider client's
        ``LLMConfig.max_retries`` and never retries the whole agent run.
    :type transport_max_retries: int
    :param transport_retry_base_delay_s: Initial delay between streaming-step
        retries.
    :type transport_retry_base_delay_s: float
    :param transport_retry_max_total_s: Optional wall-clock budget for retries
        of one streaming provider step. Zero disables this additional cap.
    :type transport_retry_max_total_s: float
    """

    system_prompt: str = field(default="You are a helpful assistant.")
    max_turns: int = field(default=10)
    max_tokens_per_turn: int = field(default=4096)
    temperature: float = field(default=1.0)
    top_p: float | None = field(default=None)
    max_completion_tokens: int | None = field(default=None)
    request_options: RequestOptions | None = field(default=None)
    memory_window_tokens: int = field(default=40_000)
    max_cost_usd: float | None = field(default=None)
    parallel_tool_calls: bool = field(default=False)
    tool_error_policy: Literal["raise", "return_error", "skip"] = field(default="return_error")
    # Extended thinking (Anthropic)
    thinking: bool = field(default=False)
    thinking_budget_tokens: int = field(default=8_000)
    # OpenAI reasoning models
    reasoning_effort: str | None = field(default=None)
    include_reasoning_in_response: bool = field(default=False)
    # Context-window summarisation (opt-in)
    summarize_at: float | None = field(default=None)
    summary_model: str | None = field(default=None)
    # Hard pre-send context-window guard (0 → disabled / window unknown)
    context_window: int = field(default=0)
    # Streaming provider-step retry. The default is disabled for standalone
    # lauren-ai callers; agenthicc supplies its execution settings explicitly.
    transport_max_retries: int = field(default=0)
    transport_retry_base_delay_s: float = field(default=0.5)
    transport_retry_max_total_s: float = field(default=0.0)

    def __post_init__(self) -> None:
        """Reject invalid provider-step retry bounds early."""
        if self.transport_max_retries < 0:
            raise ValueError("transport_max_retries must be non-negative")
        if self.transport_retry_base_delay_s < 0:
            raise ValueError("transport_retry_base_delay_s must be non-negative")
        if self.transport_retry_max_total_s < 0:
            raise ValueError("transport_retry_max_total_s must be non-negative")

    @property
    def usable_context_budget(self) -> int:
        """Maximum input tokens a request may contain for this model.

        Derived from the full :attr:`context_window` minus the completion
        reservation (:attr:`max_tokens_per_turn`) and a window-scaled head-room
        reserve (``max(4_000, window // 25)``) that absorbs token-count
        inaccuracy and per-request framing overhead.  Returns ``0`` when
        :attr:`context_window` is ``0`` (guard disabled).

        :return: Input-token budget, or ``0`` when the guard is disabled.
        :rtype: int
        """
        if self.context_window <= 0:
            return 0
        reserve = max(_CONTEXT_RESERVE_MIN, self.context_window // 25)
        return max(0, self.context_window - self.max_tokens_per_turn - reserve)
