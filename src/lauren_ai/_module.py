"""Module factories for ``lauren-ai``.

:class:`LLMModule` and :class:`AgentModule` are factory classes whose
``for_root()`` classmethods return ``@module``-decorated classes that
integrate seamlessly with the ``lauren`` framework's DI and module system.

Typical usage::

    import os
    from lauren import module, LaurenFactory
    from lauren_ai import LLMConfig, AgentConfig
    from lauren_ai._module import LLMModule, AgentModule

    LLMProviderModule = LLMModule.for_root(
        LLMConfig.for_anthropic(
            model="claude-opus-4-6",
            api_key=os.environ["ANTHROPIC_API_KEY"],
        )
    )

    AIAgentModule = AgentModule.for_root(
        agents=[ResearchAgent, SummarizerAgent],
        tools=[WebSearchTool],
    )

    @module(
        controllers=[ChatController],
        imports=[LLMProviderModule, AIAgentModule],
    )
    class AppModule: ...

    app = LaurenFactory.create(AppModule)

Both module factories return a ``@module``-decorated class ready for use
with the ``lauren`` DI and module system.
"""

from __future__ import annotations

__all__ = [
    "LLMModule",
    "AgentModule",
    "LLMService",
    "EmbedService",
]

import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, TypeVar, cast, get_origin

if TYPE_CHECKING:
    from lauren_ai._transport._structured import StructuredLLM

from lauren import Scope, injectable, module, post_construct, use_class, use_factory, use_value

from lauren_ai._config import AgentConfig, LLMConfig
from lauren_ai._exceptions import AgentConfigError, DecoratorUsageError
from lauren_ai._knowledge import KnowledgeBase, KnowledgeSource
from lauren_ai._transport import (
    Completion,
    CompletionChunk,
    Embedding,
    Message,
    ProviderCapabilities,
    RequestOptions,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Transport builder
# ---------------------------------------------------------------------------


def _build_transport(
    config: LLMConfig,
    override: Any = None,
    *,
    client_override: Any | None = None,
    client_factory: Any | None = None,
) -> Any:
    """Build a transport instance from *config*, or return *override* directly.

    :param config: The LLM configuration.
    :type config: LLMConfig
    :param override: Pre-built transport to use instead (used in tests).
    :type override: Any | None
    :return: A :class:`~lauren_ai._transport.Transport`-compatible instance.
    :rtype: Any
    :raises AgentConfigError: When *config.provider* is not recognised or the
        required optional package is missing.
    """
    if override is not None:
        return override

    if config.provider == "anthropic":
        from lauren_ai._transport._anthropic import AnthropicTransport  # noqa: PLC0415

        return AnthropicTransport(config, client=client_override, client_factory=client_factory)

    if config.provider == "openai":
        try:
            from lauren_ai._transport._openai import OpenAITransport  # noqa: PLC0415

            return OpenAITransport(config, client=client_override, client_factory=client_factory)
        except ImportError as exc:
            raise AgentConfigError(
                "OpenAI transport requires the 'openai' package.  Install it with: pip install openai",
                cause=exc,
            ) from exc

    if config.provider == "openai_responses":
        try:
            from lauren_ai._transport._openai_responses import OpenAIResponsesTransport  # noqa: PLC0415

            return OpenAIResponsesTransport(config, client=client_override, client_factory=client_factory)
        except ImportError as exc:
            raise AgentConfigError(
                "OpenAI Responses transport requires the 'openai' package.  Install it with: pip install openai",
                cause=exc,
            ) from exc

    if config.provider == "ollama":
        try:
            from lauren_ai._transport._ollama import OllamaTransport  # noqa: PLC0415

            return OllamaTransport(config)
        except ImportError as exc:
            raise AgentConfigError(
                "Ollama transport requires the 'httpx' package.  Install it with: pip install httpx",
                cause=exc,
            ) from exc

    if config.provider == "litellm":
        try:
            from lauren_ai._transport._litellm import LiteLLMTransport  # noqa: PLC0415

            return LiteLLMTransport(config)
        except ImportError as exc:
            raise AgentConfigError(
                "LiteLLM transport requires the 'litellm' package.  Install it with: pip install litellm",
                cause=exc,
            ) from exc

    raise AgentConfigError(
        f"Unknown LLM provider: {config.provider!r}.  Supported providers: 'anthropic', 'openai', "
        "'openai_responses', 'ollama', 'litellm'."
    )


# ---------------------------------------------------------------------------
# LLMService
# ---------------------------------------------------------------------------


class LLMService:
    """High-level service wrapping a :class:`~lauren_ai._transport.Transport`
    with application-level defaults from :class:`~lauren_ai._config.LLMConfig`.

    Registered as a singleton provider by :class:`LLMModule`.  Inject it
    directly into controllers or agents::

        class AIController:
            def __init__(self, llm: LLMService) -> None:
                self._llm = llm

            @get("/complete")
            async def complete(self) -> dict:
                result = await self._llm.complete(
                    [Message.user("Say hello!")]
                )
                return {"content": result.content}

    :param transport: The underlying LLM transport.
    :type transport: Any
    :param config: The LLM configuration supplying defaults.
    :type config: LLMConfig
    """

    def __init__(self, transport: Any, config: LLMConfig) -> None:
        self._transport = transport
        self._config = config

    async def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[Any] | None = None,
        tool_choice: Any | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_completion_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        request_options: RequestOptions | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_query: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> Completion | AsyncIterator[CompletionChunk]:
        """Run a completion with merged per-call overrides and config defaults.

        :param messages: Conversation messages.
        :type messages: list[Message]
        :param system: Optional system prompt.
        :type system: str | None
        :param tools: Optional tool schema list.
        :type tools: list[Any] | None
        :param tool_choice: Optional tool choice specifier.
        :type tool_choice: Any | None
        :param model: Model override.  Uses ``config.model`` when ``None``.
        :type model: str | None
        :param max_tokens: Max tokens override.  Uses ``config.max_tokens``
            when ``None``.
        :type max_tokens: int | None
        :param temperature: Temperature override.  Uses ``config.temperature``
            when ``None``.
        :type temperature: float | None
        :param stream: When ``True`` returns an async iterator of chunks.
        :type stream: bool
        :return: A :class:`~lauren_ai._transport.Completion` or an async
            iterator of :class:`~lauren_ai._transport.CompletionChunk`.
        :rtype: Completion | AsyncIterator[CompletionChunk]
        """
        defaults = self._config.request_options or RequestOptions()
        if request_options is not None or extra_headers or extra_query or extra_body:
            request_options = defaults.merged(request_options).with_call_extras(
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
            )
        else:
            request_options = defaults if self._config.request_options is not None else None

        kwargs: dict[str, Any] = dict(
            model=model if model is not None else self._config.model,
            max_tokens=max_tokens if max_tokens is not None else self._config.max_tokens,
            temperature=temperature if temperature is not None else self._config.temperature,
            stream=stream,
        )
        effective_top_p = top_p if top_p is not None else self._config.top_p
        effective_max_completion_tokens = (
            max_completion_tokens if max_completion_tokens is not None else self._config.max_completion_tokens
        )
        if effective_top_p is not None:
            kwargs["top_p"] = effective_top_p
        if effective_max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = effective_max_completion_tokens
        if stop_sequences is not None:
            kwargs["stop_sequences"] = stop_sequences
        if request_options is not None:
            kwargs["request_options"] = request_options
        if system is not None:
            kwargs["system"] = system
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        return await self._transport.complete(messages, **kwargs)

    async def complete_stream(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> AsyncIterator[CompletionChunk]:
        """Run a streaming completion (convenience alias for ``complete(..., stream=True)``).

        :param messages: Conversation messages.
        :type messages: list[Message]
        :param kwargs: Additional keyword arguments forwarded to :meth:`complete`.
        :return: Async iterator of :class:`~lauren_ai._transport.CompletionChunk`.
        :rtype: AsyncIterator[CompletionChunk]
        """
        result = await self.complete(messages, stream=True, **kwargs)
        return result  # type: ignore[return-value]

    async def embed(
        self,
        inputs: list[str],
        *,
        model: str | None = None,
    ) -> list[Embedding]:
        """Compute embeddings for a list of input strings.

        :param inputs: Texts to embed.
        :type inputs: list[str]
        :param model: Embedding model override.  Uses ``config.embed_model``
            (or ``config.model``) when ``None``.
        :type model: str | None
        :return: One :class:`~lauren_ai._transport.Embedding` per input.
        :rtype: list[Embedding]
        """
        embed_model = model or self._config.embed_model or self._config.model
        return await self._transport.embed(
            inputs,
            model=embed_model,
            dimensions=self._config.embed_dimensions,
        )

    async def close(self) -> None:
        """Close the underlying provider transport when it owns its client."""

        close = getattr(self._transport, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result

    async def count_tokens(self, messages: list[Message]) -> int:
        """Count the tokens in *messages* for the configured model.

        Falls back to a heuristic (``total_chars / 4``) when the transport
        does not support ``count_tokens``.

        :param messages: The messages to count.
        :type messages: list[Message]
        :return: Estimated or exact token count.
        :rtype: int
        """
        if hasattr(self._transport, "count_tokens"):
            return await self._transport.count_tokens(
                messages,
                model=self._config.model,
            )
        total_chars = 0
        for m in messages:
            if isinstance(m.content, str):
                total_chars += len(m.content)
            else:
                for block in m.content:
                    total_chars += len(str(block))
        return total_chars // 4

    async def capabilities(self, *, model: str | None = None) -> ProviderCapabilities:
        """Return configured provider capabilities without a network call."""

        provider = self._config.provider
        resolved_model = model if model is not None else self._config.model
        if provider == "openai":
            return ProviderCapabilities(
                provider=provider,
                model=resolved_model,
                supports_tools=True,
                supports_streaming=True,
                supports_structured_output=True,
                supports_audio=True,
                supports_embeddings=True,
                supports_responses=True,
                supports_realtime=True,
            )
        if provider == "openai_responses":
            return ProviderCapabilities(
                provider=provider,
                model=resolved_model,
                supports_tools=True,
                supports_streaming=True,
                supports_responses=True,
            )
        if provider == "anthropic":
            return ProviderCapabilities(
                provider=provider,
                model=resolved_model,
                supports_tools=True,
                supports_streaming=True,
                supports_thinking=True,
                supports_structured_output=True,
                supports_documents=True,
            )
        if provider == "ollama":
            return ProviderCapabilities(
                provider=provider,
                model=resolved_model,
                supports_tools=True,
                supports_streaming=True,
                supports_embeddings=True,
            )
        return ProviderCapabilities(provider=provider, model=resolved_model)

    def with_structured_output(self, model_cls: type[T]) -> StructuredLLM[T]:
        """Return a StructuredLLM that forces schema-valid output.

        Uses native tool-calling to guarantee the model returns
        a valid instance of *model_cls*.

        Usage::

            structured = llm.with_structured_output(MyModel)
            result: MyModel = await structured.complete(messages)

        :param model_cls: A Pydantic ``BaseModel`` subclass whose schema
            the model must satisfy.
        :type model_cls: type[T]
        :return: A :class:`~lauren_ai._transport._structured.StructuredLLM`
            bound to this service.
        :rtype: StructuredLLM[T]
        """
        from lauren_ai._transport._structured import StructuredLLM  # noqa: PLC0415

        return StructuredLLM(self, model_cls)

    async def structured_complete(self, messages: list[Message], model_cls: type[T]) -> T:
        """Use a provider-native structured parser when available.

        ``StructuredLLM`` calls this method before falling back to its portable
        synthetic-tool strategy. A missing native parser is represented by
        ``NotImplementedError`` so provider/API errors are not hidden by a
        second request.
        """

        parser = getattr(self._transport, "structured_complete", None)
        if parser is None:
            raise NotImplementedError("The configured transport has no native structured parser")
        return await parser(messages, model=self._config.model, model_cls=model_cls)


# ---------------------------------------------------------------------------
# EmbedService
# ---------------------------------------------------------------------------


class EmbedService:
    """Embedding-only facade backed by :class:`LLMService`.

    Provided as a separate binding so consumers that only need embeddings
    can inject ``EmbedService`` rather than the full ``LLMService``.

    :param llm_service: The underlying :class:`LLMService`.
    :type llm_service: LLMService
    """

    def __init__(self, llm_service: LLMService) -> None:
        self._llm = llm_service

    async def embed(
        self,
        inputs: list[str],
        *,
        model: str | None = None,
    ) -> list[Embedding]:
        """Compute embeddings.

        :param inputs: Texts to embed.
        :type inputs: list[str]
        :param model: Optional embedding model override.
        :type model: str | None
        :return: One :class:`~lauren_ai._transport.Embedding` per input.
        :rtype: list[Embedding]
        """
        return await self._llm.embed(inputs, model=model)


# ---------------------------------------------------------------------------
# LLMModule
# ---------------------------------------------------------------------------


class LLMModule:
    """Factory that creates a ``@module`` providing LLM services.

    The returned module provides and exports:

    * :class:`LLMService` — completion + embedding + streaming
    * :class:`EmbedService` — embedding-only convenience wrapper

    When ``lauren`` is installed the factory also registers the raw
    ``Transport`` so other modules in the graph can depend on it.

    Usage::

        LLMProviderModule = LLMModule.for_root(
            LLMConfig.for_anthropic(model="claude-opus-4-6", api_key="sk-...")
        )

        # Tests (zero network calls):
        cfg, mock = LLMConfig.for_testing()
        TestLLMModule = LLMModule.for_root(cfg, transport_override=mock)
    """

    @classmethod
    def for_root(
        cls,
        config: LLMConfig,
        *,
        transport_override: Any | None = None,
        client_override: Any | None = None,
        client_factory: Any | None = None,
        signals: Any | None = None,
    ) -> type:
        """Create a ``@module`` that provides :class:`LLMService` and
        :class:`EmbedService`.

        :param config: The LLM configuration.
        :type config: LLMConfig
        :param transport_override: Pre-built transport to use instead of the
            one derived from *config*.  Pass a
            :class:`~lauren_ai._transport._mock.MockTransport` here in tests.
        :type transport_override: Any | None
        :param signals: Optional :class:`~lauren_ai._signals.SignalBus` used by
            native provider services for model-call lifecycle events.
        :type signals: Any | None
        :return: A ``@module``-decorated class.
        :rtype: type
        """
        transport = _build_transport(
            config,
            override=transport_override,
            client_override=client_override,
            client_factory=client_factory,
        )
        llm_service = LLMService(transport=transport, config=config)
        embed_service = EmbedService(llm_service=llm_service)

        # Register pre-built singletons via use_value providers so the DI
        # container hands out the same instances on every resolve.
        _llm_service_provider = use_value(provide=LLMService, value=llm_service)
        _embed_service_provider = use_value(provide=EmbedService, value=embed_service)
        _config_provider = use_value(provide=LLMConfig, value=config)

        providers = [
            _llm_service_provider,
            _embed_service_provider,
            _config_provider,
        ]
        exports = [LLMService, EmbedService, LLMConfig]

        # Native provider services share the transport's lazily-created async
        # client. They are registered only for the selected provider, so an
        # Anthropic-only application does not need the OpenAI SDK installed.
        native_instances: list[tuple[type, Any]] = []
        try:
            from lauren_ai._providers import (  # noqa: PLC0415
                AnthropicBatchService,
                AnthropicClient,
                AnthropicMessagesService,
                AnthropicModelsService,
                OpenAIClient,
                OpenAIRealtimeService,
                OpenAIResponsesService,
            )

            get_client = getattr(transport, "get_client", None)
            native_client: Any
            if config.provider == "openai":
                native_client = OpenAIClient(config, client_factory=get_client if callable(get_client) else None)
                native_instances.extend(
                    [
                        (OpenAIClient, native_client),
                        (OpenAIResponsesService, OpenAIResponsesService(native_client, signals=signals)),
                        (OpenAIRealtimeService, OpenAIRealtimeService(native_client)),
                    ]
                )
            elif config.provider == "openai_responses":
                # The same SDK client and credentials back the native Responses
                # facade.  The Realtime service is not registered: this provider
                # is about the Responses API only.
                native_client = OpenAIClient(config, client_factory=get_client if callable(get_client) else None)
                native_instances.extend(
                    [
                        (OpenAIClient, native_client),
                        (OpenAIResponsesService, OpenAIResponsesService(native_client, signals=signals)),
                    ]
                )
            elif config.provider == "anthropic":
                native_client = AnthropicClient(config, client_factory=get_client if callable(get_client) else None)
                messages_service = AnthropicMessagesService(native_client, signals=signals)
                native_instances.extend(
                    [
                        (AnthropicClient, native_client),
                        (AnthropicMessagesService, messages_service),
                        (AnthropicBatchService, AnthropicBatchService(native_client)),
                        (AnthropicModelsService, AnthropicModelsService(native_client)),
                    ]
                )
        except ImportError:
            # Native wrappers have no eager provider imports, but keep module
            # construction resilient if an optional dependency is unavailable.
            native_instances = []

        for token, instance in native_instances:
            providers.append(use_value(provide=token, value=instance))
            exports.append(token)

        # Also try to export the transport under the Transport protocol token
        try:
            from lauren_ai._transport import Transport as _Transport  # noqa: PLC0415

            _transport_provider = use_value(provide=_Transport, value=transport)
            providers.insert(0, _transport_provider)
            exports.insert(0, _Transport)
        except ImportError:
            pass

        @module(providers=providers, exports=exports)  # type: ignore[arg-type]
        class _LLMModule:
            """Auto-generated LLM provider module."""

            transport_instance: Any = transport
            llm_service_instance: LLMService = llm_service
            embed_service_instance: EmbedService = embed_service
            native_services: dict[str, Any] = {token.__name__: instance for token, instance in native_instances}

        for token, instance in native_instances:
            attr_name = token.__name__[0].lower() + token.__name__[1:] + "_instance"
            setattr(_LLMModule, attr_name, instance)

        _LLMModule.__name__ = "LLMModule"
        _LLMModule.__qualname__ = "LLMModule"
        return _LLMModule


# ---------------------------------------------------------------------------
# AgentModule helpers
# ---------------------------------------------------------------------------


def _make_kb_loader_class(
    *,
    kb: KnowledgeBase,
    loaders: list[Any],
    tool_name: str,
) -> type:
    """Generate a ``Scope.SINGLETON`` ``@injectable`` whose ``@post_construct``
    populates *kb* from *loaders* at app startup.

    Each call returns a fresh class so the closure captures THIS call's
    ``kb`` / ``loaders`` / ``tool_name`` rather than aliasing the
    enclosing loop's variables (a classic Python closure trap).

    The class has no other purpose — its singleton instance exists only
    so the framework's ``LifecycleScheduler.run_post_construct`` will
    invoke its async hook once at app startup, before any request is
    handled.

    :param kb: The knowledge base to populate.
    :param loaders: Sequence of loader objects with an ``async load()`` method.
    :param tool_name: Used to disambiguate the generated class name in
        diagnostics (e.g. ``_KnowledgeLoader_search_public_info``).
    """

    @injectable(scope=Scope.SINGLETON)
    class _KnowledgeLoader:
        """Auto-generated singleton sentinel for KB loading at startup."""

        @post_construct
        async def _load(self) -> None:
            for loader in loaders:
                source = getattr(loader, "_source", repr(loader))
                n = await kb.load(loader)
                logger.info(
                    "AgentModule: loaded knowledge source %s (%d chunk%s)",
                    source,
                    n,
                    "" if n == 1 else "s",
                )

    _KnowledgeLoader.__name__ = f"_KnowledgeLoader_{tool_name}"
    _KnowledgeLoader.__qualname__ = _KnowledgeLoader.__name__
    return _KnowledgeLoader


def _attach_agent_tools(
    agent_list: list[type],
    full_tools: dict,
    kb_names: frozenset[str],
) -> None:
    """Populate ``AgentMeta.tools`` for each agent from the module's full tool map."""
    from lauren_ai._agents import AGENT_META  # noqa: PLC0415
    from lauren_ai._tools import TOOL_META  # noqa: PLC0415

    for agent_cls in agent_list:
        meta = getattr(agent_cls, AGENT_META)
        allowed_kb: set[str] = set()
        if meta.knowledge_source_filter is not None:
            allowed_kb = set(kb_names & set(meta.knowledge_source_filter))
        import inspect as _std_inspect  # noqa: PLC0415

        agent_tools: dict[str, type] = {}
        for tool_item in meta.tool_classes:
            # Support generic aliases like HandoffTo[AgentA]: look up TOOL_META on
            # the origin class, which is what _add_to_tool_map uses as the key.
            _origin = get_origin(tool_item)
            _lookup = _origin if (_origin is not None and _std_inspect.isclass(_origin)) else tool_item
            tm = getattr(_lookup, TOOL_META, None)
            if tm is not None and tm.name in full_tools:
                agent_tools[tm.name] = full_tools[tm.name]
        for kb_name in allowed_kb:
            if kb_name in full_tools:
                agent_tools.setdefault(kb_name, full_tools[kb_name])
        # Use update() so any MCP tools already injected by McpBridge.post_construct
        # are preserved when the runner factory runs later (class-form path).
        meta.tools.update(agent_tools)


# ---------------------------------------------------------------------------
# AgentModule
# ---------------------------------------------------------------------------


class AgentModule:
    """Factory that creates a ``@module`` providing the
    :class:`~lauren_ai._agents._runner.AgentRunner`,
    :class:`~lauren_ai._tools._registry.ToolRegistry`, and all registered agent
    class instances.

    The module wires :class:`AgentRunner` via ``use_factory``, injecting the
    ``Transport`` and ``LLMConfig`` tokens from the Lauren DI container.  Those
    tokens are provided by the ``@module`` returned by
    :meth:`LLMModule.for_root`.  Because Lauren enforces NestJS-style module
    encapsulation, the generated agent module can only *see* tokens that are
    **exported by a module it explicitly imports**.  Pass the ``LLMModule``
    result via the ``imports`` parameter so the ``Transport`` + ``LLMConfig``
    tokens are visible inside the generated module and the ``use_factory``
    resolves correctly::

        LLMProvider = LLMModule.for_root(LLMConfig.for_anthropic(model="claude-opus-4-6"))

        AIAgentModule = AgentModule.for_root(
            agents=[ResearchAgent, SummarizerAgent],
            tools=[WebSearchTool, CodeExecutionTool],
            imports=LLMProvider,        # ← required so Transport is visible
            config=AgentConfig(max_turns=5, max_cost_usd=0.50),
        )

        @module(imports=[LLMProvider, AIAgentModule])
        class AppModule: ...

    Without ``imports=LLMProvider`` the generated module has an empty
    ``imports`` list, so ``Transport`` and ``LLMConfig`` are not in its visible
    set and the ``use_factory`` injection raises ``MissingProviderError`` at
    startup.
    """

    @classmethod
    def for_root(
        cls,
        *,
        agents: list[type],
        tools: list[Any] | None = None,
        imports: Any | None = None,
        signals: Any | None = None,
        message_bus: Any | None = None,
        config: AgentConfig | None = None,
        tool_cache: Any | None = None,
        knowledge: list[Any] | None = None,
        runner: type | None = None,
        injects: list[type] | None = None,
        export_tools: list[type] | None = None,
        shared_tools: list[type] | None = None,
        global_tool_hooks: list[type] | None = None,
        mcp_servers: list[Any] | None = None,
    ) -> type:
        """Create a ``@module`` providing the agent runner and all agent instances.

        :param agents: ``@agent()``-decorated classes to register.
        :type agents: list[type]
        :param tools: Shared tools available to all agents (supplementing
            per-agent ``@use_tools()`` registrations).
        :type tools: list[Any] | None
        :param imports: A single ``@module``-decorated class **or** a list of
            them to import into the generated agent module.  Pass the result of
            :meth:`LLMModule.for_root` here so ``Transport`` and ``LLMConfig``
            are visible inside the generated module and the ``use_factory`` for
            :class:`~lauren_ai._agents._runner.AgentRunner` can inject them.
            Without this the two modules are siblings in the application module
            graph, and the generated agent module cannot see the LLM module's
            exports.
        :type imports: type | list[type] | None
        :param signals: Optional :class:`~lauren_ai._signals.SignalBus` to wire
            into the :class:`~lauren_ai._agents._runner.AgentRunner` so it emits
            ``ModelCallComplete`` / ``AgentRunComplete`` events.
        :type signals: Any | None
        :param message_bus: Optional shared inter-agent message bus.  When
            supplied, it is registered as a DI value provider, exported from
            the module, threaded into the generated runner, and exposed on
            :class:`~lauren_ai._agents.AgentContext` / :class:`~lauren_ai._tools.ToolContext`.
        :type message_bus: Any | None
        :param config: Default :class:`~lauren_ai._config.AgentConfig`.
        :type config: AgentConfig | None
        :param tool_cache: Cache backend for tool result caching.
        :type tool_cache: Any | None
        :param knowledge: List of :class:`~lauren_ai._knowledge.KnowledgeSource`
            instances declared at module scope.  Each is converted to a
            ``@tool()`` via ``KnowledgeBase.as_tool()`` and registered as a
            DI provider via ``use_value(provide=type(ks), value=ks)``.

            **Visibility is opt-in.**  Agents must declare
            ``@use_knowledge_sources(...)`` to attach a source's tool to
            their schema.  An agent without that decorator sees **no** KB
            tools (its ``meta.knowledge_source_filter`` is ``None``).

            Bare :class:`KnowledgeBase` instances are rejected with
            ``TypeError`` — wrap in
            ``KnowledgeSource(kb=..., tool_name=...)``.  Two sources with
            the same tool name raise
            :class:`~lauren_ai._exceptions.DecoratorUsageError`.
        :type knowledge: list[KnowledgeSource] | None
        :param runner: Optional named :class:`~lauren_ai._agents._runner.AgentRunnerBase`
            subclass to use as this module's runner DI token.

            **Default (``None``):** a unique ``AgentRunnerBase`` subclass is
            auto-generated per ``for_root()`` call.  Providers inside this module
            can inject it with ``runner: AgentRunner`` — the DI container resolves
            it via structural Protocol scan.

            **Explicit subclass:** pass a named ``AgentRunnerBase`` subclass
            (decorated with ``@injectable(scope=Scope.SINGLETON)``) when this
            module coexists with other ``AgentModule`` instances in the same
            import scope **and** a controller, service, or delegation tool needs
            to inject a specific module's runner by name.  The named class becomes
            the unambiguous DI token (e.g. ``runner: TransferAgentRunner``).

            Every ``AgentModule.for_root()`` call MUST have its own dedicated
            runner — either the auto-generated one (default) or this explicit
            subclass.  Sharing a runner across modules is not supported.
        :type runner: type | None
        :param injects: Optional list of additional provider classes to register
            inside this module.  Use this to make extra singletons available to
            the agents and tools wired by this module — for example, a shared
            cache, a domain service, or a custom configuration class.  These
            classes are added as providers but not exported; export them
            explicitly if parent modules need them.
        :type injects: list[type] | None
        :param shared_tools: Tool classes that are owned and exported by an imported module
            and must not be auto-registered as providers here.  Pass tool classes that appear
            in ``@use_tools()`` on an agent but are already provided by a module in ``imports``,
            to prevent ``ModuleExportViolation`` when the same class would otherwise be declared
            as a provider in multiple ``AgentModule`` instances.

            The tools remain fully usable by agents in this module — the DI container resolves
            them through the import chain.  Only the *declaration* step is skipped; ownership,
            lifecycle, and scope all remain in the providing module.
        :type shared_tools: list[type] | None
        :param mcp_servers: Optional list of MCP server configurations.  Each
            entry is an ``McpServerConfig(alias, client)`` or a bare
            ``McpClientProtocol`` (alias derived from the command/URL).  At
            application startup the bridge connects every client, fetches its
            tool list, and injects ``{alias}__{tool_name}`` entries into every
            agent's tool map so they are visible to the LLM.
        :type mcp_servers: list[McpServerConfig | McpClientProtocol] | None
        :return: A ``@module``-decorated class.
        :rtype: type
        """
        import inspect as _inspect  # noqa: PLC0415

        from lauren_ai._agents import (  # noqa: PLC0415
            AGENT_META,
            USE_KB_SOURCES_META,
            USE_TOOLS_META,
            _check_no_inherited_kb_sources,
        )
        from lauren_ai._agents._runner import AgentRunner, AgentRunnerBase  # noqa: PLC0415
        from lauren_ai._memory._stores import InMemoryConversationStore  # noqa: PLC0415
        from lauren_ai._tools import TOOL_META, USE_HOOKS_META, _add_to_tool_map  # noqa: PLC0415

        if runner is not None:
            # Advanced path: caller supplied an explicit named runner subclass.
            _runner_cls: type = runner
        else:
            # Default path: generate a unique subclass per for_root() call so
            # each AgentModule gets its own DI token.  ``runner: AgentRunner``
            # in a tool or service resolves to this class via the framework's
            # structural Protocol fallback (own-module scan).
            _runner_name = "".join(a.__name__ for a in agents) + "Runner"
            _runner_cls = type(_runner_name, (AgentRunnerBase,), {})

        # Reset-then-default-fill AgentMeta state.  This runs every for_root
        # call so multi-app test setups (two LaurenFactory.create() calls
        # back-to-back) don't share the first app's defaulted state.  User-
        # supplied ``@agent(memory=…, conversation_store=…)`` values are
        # preserved; only framework-defaulted slots are filled.
        for _agent_cls in agents:
            _meta = getattr(_agent_cls, AGENT_META, None)
            if _meta is None:
                raise AgentConfigError(
                    f"AgentModule.for_root: {_agent_cls.__name__} has no AgentMeta.  Decorate with @agent(...) first.",
                    agent_class=_agent_cls,
                )
            _meta.runner_class = _runner_cls
            _meta.tools = {}  # reset so MCP tools from prior apps don't leak
            if _meta.conversation_store is None:
                _meta.conversation_store = InMemoryConversationStore()
            # Strict-inheritance check — mirrors framework rule for
            # @injectable / @controller subclasses.
            _check_no_inherited_kb_sources(_agent_cls)
            # Mirror @use_knowledge_sources tuple onto AgentMeta for runner
            # lookup at schema build time.  Read own __dict__ directly so
            # the rule "metadata is never inherited" is enforced uniformly.
            _meta.knowledge_source_filter = _agent_cls.__dict__.get(USE_KB_SOURCES_META)

        _captured_tool_cache = tool_cache
        _captured_signals = signals
        _captured_message_bus = message_bus

        _fn_tools: list[Any] = []
        _class_tools: list[Any] = []
        _seen_tool_names: set[str] = set()
        _shared_tools_set: frozenset[type] = frozenset(shared_tools or ())

        def _categorize(tool_item: Any) -> None:
            if tool_item is None:
                return
            # Support generic aliases like HandoffBackTo[SomeAgent]:
            # get_origin() returns the bare class for subscripted generics.
            _origin = get_origin(tool_item)
            _lookup = _origin if (_origin is not None and _inspect.isclass(_origin)) else tool_item
            meta = getattr(_lookup, TOOL_META, None)
            if meta is None:
                logger.warning(
                    "lauren_ai.AgentModule: %r has no @tool() metadata — skipping",
                    tool_item,
                )
                return
            if meta.name in _seen_tool_names:
                return  # deduplicate across shared + per-agent lists
            _seen_tool_names.add(meta.name)
            if _inspect.isclass(_lookup):
                if _lookup not in _shared_tools_set:  # owned by an imported module; skip re-registration
                    _class_tools.append(tool_item)  # keep alias as DI token
            else:
                _fn_tools.append(tool_item)

        for tool_item in tools or []:
            _categorize(tool_item)

        for agent_cls in agents:
            for tool_item in getattr(agent_cls, USE_TOOLS_META, ()):
                _categorize(tool_item)

        # ── Bridge ``knowledge=`` knowledge bases to retrieval tools ─────────
        # Each entry is converted to a function-form ``@tool()`` via
        # ``KnowledgeBase.as_tool()`` and fed through ``_categorize`` so it
        # lands in ``_fn_tools`` and is registered into the runner's tool
        # map exactly like any other function tool.
        #
        # If a ``KnowledgeSource`` ships ``loaders``, we ALSO generate a
        # singleton injectable per source whose async ``@post_construct``
        # iterates the loaders and populates the KB at app startup
        # (via ``LifecycleScheduler.run_post_construct`` in the framework).
        # Those classes are queued in ``_kb_loader_classes`` and added to
        # ``providers`` once the providers list is initialised below.
        #
        # Detect tool-name collisions before ``_categorize`` silently drops
        # the duplicate (its dedup logic uses ``_seen_tool_names``).
        _kb_tool_names: set[str] = set()
        _kb_loader_classes: list[type] = []
        _kb_value_providers: list[Any] = []
        for ks in knowledge or []:
            if not isinstance(ks, KnowledgeSource):
                raise TypeError(
                    f"AgentModule.for_root(knowledge=...): each entry must be "
                    f"a KnowledgeSource instance; got {type(ks).__name__!r}.  "
                    f"Wrap a bare KnowledgeBase as "
                    f"KnowledgeSource(kb=..., tool_name=...)."
                )
            _name = ks.tool_name
            if _name in _kb_tool_names:
                raise DecoratorUsageError(
                    f"Duplicate knowledge-base tool name {_name!r} in "
                    f"AgentModule.for_root(knowledge=...).  Give each "
                    f"KnowledgeSource a unique tool_name.",
                    decorator_name=None,
                )
            _kb_tool_names.add(_name)

            kb_tool = ks.kb.as_tool(name=ks.tool_name, top_k=ks.top_k)
            _categorize(kb_tool)

            # Per-source DI registration with multi=True so that several
            # KnowledgeSource instances sharing the same token (the common
            # case — all use the default KnowledgeSource class) can coexist
            # in the DI container.  Consumers that want all sources inject
            # list[KnowledgeSource]; a user-defined subclass becomes its own
            # distinct token and can still be injected singularly.
            _kb_value_providers.append(use_value(provide=type(ks), value=ks, multi=True))

            # Generate the per-source loader-injectable if the user
            # supplied loaders.  Each call creates a fresh class so the
            # closure captures THIS source's kb / loaders / name (NOT
            # the loop variables, which would alias to the last
            # iteration).
            if ks.loaders:
                _kb_loader_classes.append(
                    _make_kb_loader_class(
                        kb=ks.kb,
                        loaders=list(ks.loaders),
                        tool_name=ks.tool_name,
                    )
                )

        # ── Collect all unique hook classes ──────────────────────────────────
        # Order: global hooks first (position in _all_hook_classes determines
        # the positional inject slot), then per-tool-only hooks (deduped).

        _global_hook_classes: list[type] = []
        _all_hook_classes: list[type] = []
        _hook_id_seen: set[int] = set()

        for _hcls in global_tool_hooks or []:
            _hid = id(_hcls)
            if _hid not in _hook_id_seen:
                _hook_id_seen.add(_hid)
                _global_hook_classes.append(_hcls)
                _all_hook_classes.append(_hcls)

        for _htool in _fn_tools + _class_tools:
            _horigin = get_origin(_htool)
            _hlookup = _horigin if (_horigin is not None and _inspect.isclass(_horigin)) else _htool
            for _hcls in getattr(_hlookup, USE_HOOKS_META, ()):
                _hid = id(_hcls)
                if _hid not in _hook_id_seen:
                    _hook_id_seen.add(_hid)
                    _all_hook_classes.append(_hcls)

        # Auto-mark global hook classes as injectable SINGLETON if not yet marked.
        # Per-tool hooks are already auto-marked by the @use_hooks decorator itself.
        for _hcls in _global_hook_classes:
            if _inspect.isclass(_hcls) and "__lauren_injectable__" not in _hcls.__dict__:
                injectable(scope=Scope.SINGLETON)(_hcls)

        # ── Initialise eager-tools sentinel and effective scope ───────────────

        _eager_tools: dict | None = None

        # Effective scope: propagate narrowest class-tool scope upward so the
        # AgentRunner is never longer-lived than the tools it holds.
        _effective_scope = Scope.SINGLETON
        for _ct in _class_tools:
            _actual_cls = get_origin(_ct) if not _inspect.isclass(_ct) else _ct
            _ct_meta = getattr(_actual_cls, "__lauren_injectable__", None)
            _ct_scope = getattr(_ct_meta, "scope", Scope.SINGLETON) if _ct_meta else Scope.SINGLETON
            if _ct_scope < _effective_scope:
                _effective_scope = _ct_scope

        # ── Build providers / exports lists ──────────────────────────────────

        providers: list[Any] = []
        exports: list[Any] = []

        if _captured_message_bus is not None:
            from lauren_ai._messaging import AgentMessageBus  # noqa: PLC0415

            providers.append(use_value(provide=AgentMessageBus, value=_captured_message_bus))
            exports.append(AgentMessageBus)

        # Knowledge-base loader injectables (one per KnowledgeSource with
        # ``loaders=``).  Their ``@post_construct`` hooks fire once at app
        # startup and populate each KB before the first request lands.
        for _kb_loader_cls in _kb_loader_classes:
            providers.append(_kb_loader_cls)

        # KnowledgeSource ``use_value(multi=True)`` providers — one per source.
        # Registered as multi-bindings so several sources can share the same
        # token without triggering DuplicateBindingError.  DI consumers inject
        # ``list[KnowledgeSource]`` to receive all sources, or a user-defined
        # subclass token to inject a specific source singularly.
        for _kb_value_provider in _kb_value_providers:
            providers.append(_kb_value_provider)

        # MCP server bridge — connects remote MCP servers at startup and injects
        # namespaced tool entries ({alias}__{tool_name}) into each agent's
        # AgentMeta.tools dict so the LLM sees them alongside native @tool()s.
        if mcp_servers:
            from lauren_ai.mcp._bridge import (  # noqa: PLC0415
                McpServerConfig as _McpServerConfig,
            )
            from lauren_ai.mcp._bridge import (
                _make_dynamic_mcp_bridge_class,
                _make_mcp_bridge_class,
            )

            _mcp_configs: list[_McpServerConfig] = []
            for _mcp_item in mcp_servers:
                if isinstance(_mcp_item, _McpServerConfig):
                    _mcp_configs.append(_mcp_item)
                else:
                    # Bare McpClientProtocol — derive alias from URL or command
                    _alias: str = (
                        getattr(_mcp_item, "_url", None) or (getattr(_mcp_item, "_command", None) or ["mcp"])[0]
                    )
                    _mcp_configs.append(_McpServerConfig(alias=_alias, client=_mcp_item))

            # Use dynamic bridge (list_changed subscription) when any client
            # exposes on_list_changed; otherwise use the simpler static bridge.
            _has_dynamic_client = any(hasattr(c.client, "on_list_changed") for c in _mcp_configs)
            if _has_dynamic_client:
                providers.append(_make_dynamic_mcp_bridge_class(_mcp_configs, list(agents), signals=_captured_signals))
            else:
                providers.append(_make_mcp_bridge_class(_mcp_configs, list(agents), signals=_captured_signals))

        # Add class-form tools as DI providers only — they are module-internal
        # and resolved by the AgentRunner factory.  Exporting them would cause
        # ModuleExportViolation when two AgentModule instances share an import
        # chain (e.g. a CRM module importing a Transfer module).
        #
        # Generic aliases (e.g. HandoffBackTo[BankingCRMAgent]) are registered
        # via use_class so each subscripted variant gets its own singleton bound
        # to the alias token without declaring the origin class as a separate
        # provider token (which would cause DuplicateBindingError when two
        # AgentModules both need the same base tool class).
        for cls_tool in _class_tools:
            _alias_origin = get_origin(cls_tool)
            if _alias_origin is not None and _inspect.isclass(_alias_origin):
                providers.append(use_class(provide=cls_tool, use=_alias_origin))
            else:
                providers.append(cls_tool)

        # Register hook classes as DI providers (internal; not exported).
        for _hcls in _all_hook_classes:
            if _hcls not in providers:
                providers.append(_hcls)

        # Register all agent classes as providers and exports so parent modules
        # can inject the resolved agent singleton (e.g. for runner.run(agent, …)).
        for agent_cls in agents:
            providers.append(agent_cls)
            exports.append(agent_cls)

        # AgentRunner: resolve Transport and LLMConfig from the DI graph.
        #
        # Both tokens are provided (and exported) by the @module that
        # LLMModule.for_root() generates.  For them to be visible inside
        # *this* generated module the caller must pass that LLM module via
        # the ``imports`` parameter; without it the two modules are siblings
        # in the application graph, and this module's use_factory cannot see
        # the sibling's exports — a MissingProviderError at startup.
        try:
            from lauren_ai._transport import Transport as _Transport  # noqa: PLC0415

            if _class_tools or shared_tools or _all_hook_classes:
                # Class-form tools, shared tools, or injectable hooks need DI resolution.
                # The runner factory receives DI-resolved instances positionally:
                #   args = (transport, *class_instances, *shared_instances, *hook_instances, config)
                _num_class_tools = len(_class_tools)
                _captured_fn_tools = list(_fn_tools)
                _captured_shared_tools = list(shared_tools or [])
                _num_shared_tools = len(_captured_shared_tools)
                _captured_signals_ref = _captured_signals
                _captured_tool_cache_ref = _captured_tool_cache
                _captured_kb_tool_names = frozenset(_kb_tool_names)
                _num_all_hooks = len(_all_hook_classes)
                _captured_all_hook_classes = list(_all_hook_classes)
                _captured_global_hook_classes = list(_global_hook_classes)

                def _build_runner_with_classes(*args: Any) -> AgentRunner:
                    transport = args[0]
                    class_instances = args[1 : 1 + _num_class_tools]
                    shared_instances = args[1 + _num_class_tools : 1 + _num_class_tools + _num_shared_tools]
                    hook_instances = args[
                        1 + _num_class_tools + _num_shared_tools : 1
                        + _num_class_tools
                        + _num_shared_tools
                        + _num_all_hooks
                    ]
                    cfg = args[1 + _num_class_tools + _num_shared_tools + _num_all_hooks]
                    tools: dict = {}
                    for fn_tool in _captured_fn_tools:
                        try:
                            _add_to_tool_map(tools, fn_tool)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "lauren_ai.AgentModule: could not add fn tool %r: %s",
                                fn_tool,
                                exc,
                            )
                    for instance in class_instances:
                        try:
                            _add_to_tool_map(tools, type(instance), instance=instance)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "lauren_ai.AgentModule: could not add class tool instance %r: %s",
                                instance,
                                exc,
                            )
                    for instance in shared_instances:
                        try:
                            _add_to_tool_map(tools, type(instance), instance=instance)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "lauren_ai.AgentModule: could not add shared tool instance %r: %s",
                                instance,
                                exc,
                            )
                    # Wire per-tool resolved hooks from the DI-resolved instances.
                    _hook_by_cls: dict[type, Any] = dict(zip(_captured_all_hook_classes, hook_instances, strict=True))
                    for _tn, (_fc, _tm) in tools.items():
                        _tm.resolved_hooks = tuple(_hook_by_cls[_hc] for _hc in _tm.hook_classes if _hc in _hook_by_cls)
                    # Attach per-agent tool maps and resolve model fallback
                    # (runs once; runner is SINGLETON).
                    _attach_agent_tools(list(agents), tools, _captured_kb_tool_names)
                    for _a in agents:
                        _am = getattr(_a, AGENT_META)
                        if _am.model is None:
                            _am.model = cfg.model
                    _global_hook_instances = [
                        _hook_by_cls[_hc] for _hc in _captured_global_hook_classes if _hc in _hook_by_cls
                    ]
                    return _runner_cls(
                        transport=transport,
                        signals=_captured_signals_ref,
                        cache_backend=_captured_tool_cache_ref,
                        global_hooks=_global_hook_instances,
                        message_bus=_captured_message_bus,
                    )

                _runner_provider = use_factory(
                    provide=_runner_cls,
                    factory=_build_runner_with_classes,
                    injects=[
                        _Transport,
                        *_class_tools,
                        *_captured_shared_tools,
                        *_all_hook_classes,
                        LLMConfig,
                    ],
                    scope=_effective_scope,
                )
            else:
                # No class-form tools and no shared tools — build eagerly.
                _eager_tools = {}
                for fn_tool in _fn_tools:
                    try:
                        _add_to_tool_map(_eager_tools, fn_tool)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "lauren_ai.AgentModule: could not add fn tool %r: %s",
                            fn_tool,
                            exc,
                        )
                _captured_eager_tools = _eager_tools
                _captured_signals_ref = _captured_signals
                _captured_tool_cache_ref = _captured_tool_cache
                _captured_runner_cls = _runner_cls
                _captured_kb_tool_names_eager = frozenset(_kb_tool_names)

                # Attach per-agent tool maps now (eager path — all fn tools resolved).
                _attach_agent_tools(list(agents), _captured_eager_tools, _captured_kb_tool_names_eager)
                _captured_agents = list(agents)

                def _eager_factory(transport: Any, cfg: Any) -> Any:
                    for _a in _captured_agents:
                        _am = getattr(_a, AGENT_META)
                        if _am.model is None:
                            _am.model = cfg.model
                    return _captured_runner_cls(
                        transport=transport,
                        signals=_captured_signals_ref,
                        cache_backend=_captured_tool_cache_ref,
                        message_bus=_captured_message_bus,
                    )

                _runner_provider = use_factory(
                    provide=_runner_cls,
                    factory=_eager_factory,
                    injects=[_Transport, LLMConfig],
                    scope=_effective_scope,
                )

            providers.append(_runner_provider)
            exports.append(_runner_cls)

            # ── Per-agent ``AgentRunner[X]`` aliases ───────────────────
            # For every agent in this module, bind ``AgentRunner[AgentX]``
            # to this module's runner singleton.  Two agents in the same
            # module share the runner instance (correct — the runner
            # consults each agent's AgentMeta on every call).
            #
            # Use ``use_factory`` rather than ``use_existing`` so the
            # provider's ``cls`` is the factory callable (not a type) and
            # the bare ``AgentRunner`` Protocol scan
            # (``_structural_protocol_providers``) doesn't pick the alias
            # rows up alongside the real runner — that would raise
            # ``ProtocolAmbiguityError`` for ``runner: AgentRunner``.
            for _agent_cls in agents:
                _parameterized = cast(Any, AgentRunner)[_agent_cls]
                providers.append(
                    use_factory(
                        provide=_parameterized,
                        factory=lambda r: r,
                        injects=[_runner_cls],
                        scope=Scope.SINGLETON,
                    )
                )
                exports.append(_parameterized)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "lauren_ai.AgentModule: could not build AgentRunner use_factory "
                "provider (Transport or LLMConfig token unavailable at definition "
                "time): %s.  AgentRunner will need to be wired manually.",
                exc,
            )

        # Validate ``@use_knowledge_sources`` against the module's declared
        # ``knowledge=`` list.  Unknown source tool names ⇒ DecoratorUsageError
        # at module-build time so typos surface during ``LaurenFactory.create``,
        # not at runtime.
        for _agent_cls in agents:
            _meta = getattr(_agent_cls, AGENT_META)
            if _meta.knowledge_source_filter is None:
                continue
            _unknown = set(_meta.knowledge_source_filter) - _kb_tool_names
            if _unknown:
                raise DecoratorUsageError(
                    f"@use_knowledge_sources on {_agent_cls.__name__} references "
                    f"{sorted(_unknown)} but the module's knowledge= list only "
                    f"declares {sorted(_kb_tool_names)}",
                    decorator_name="use_knowledge_sources",
                )

        # Normalise the imports argument: None → [], single class → [cls], list → list.
        if imports is None:
            _imports: list[Any] = []
        elif isinstance(imports, (list, tuple)):
            _imports = list(imports)
        else:
            _imports = [imports]

        # Register any additional provider classes from ``injects=``.  These are
        # not exported; they are purely internal to this module.
        for _inj_cls in injects or []:
            if _inj_cls not in providers:
                providers.append(_inj_cls)

        # Register and export delegation tools.  These tools are providers of
        # THIS module (so they can receive this module's runner via DI) but are
        # NOT included in the runner's tool map — they are consumed by OTHER
        # modules' runners.  Caller must NOT include them in `tools=` as well;
        # doing so creates a circular dependency (runner → tool → runner).
        _captured_export_tools: list[type] = list(export_tools or [])
        for _et in _captured_export_tools:
            if _et not in providers:
                providers.append(_et)
            if _et not in exports:
                exports.append(_et)

        @module(imports=_imports, providers=providers, exports=exports)
        class _AgentModule:
            """Auto-generated agent provider module."""

            # Exposes the pre-built tools dict when only function-form tools
            # are used (eager path).  None when class-form tools are present
            # (the dict is built inside the AgentRunner factory).
            tools_instance: dict | None = _eager_tools
            agent_classes: list[type] = list(agents)
            # The concrete runner class for this module.  Useful for
            # introspection; DI injection should use ``runner: AgentRunner``
            # (single-module scope) or the named subclass (multi-module scope).
            runner_class: type = _runner_cls
            exported_tools: list[type] = _captured_export_tools

        _AgentModule.__name__ = "".join([agent.__name__ for agent in agents]) + "Module"
        _AgentModule.__qualname__ = "And".join([agent.__name__ for agent in agents]) + "Module"
        return _AgentModule
