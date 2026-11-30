"""OpenAI Chat Completions transport for ``lauren-ai``.

Wraps the official ``openai`` Python SDK (async client).  The SDK is an
optional dependency — it is imported lazily so that the rest of the package
can be used without it installed.

Install with::

    pip install lauren-ai[openai]
    # or
    pip install openai>=1.35

:class:`OpenAITransport` implements the
:class:`~lauren_ai._transport.Transport` protocol.

Notes
-----
* ``o1`` / ``o3`` models do not support ``temperature`` — it is omitted
  automatically.
* ``reasoning_effort`` (``"low"`` / ``"medium"`` / ``"high"``) is supported
  for ``o1`` / ``o3`` models via the ``reasoning_effort`` parameter.
* Tool calls use OpenAI's ``tool_calls`` / ``tools`` API (not the legacy
  ``function_call`` API).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Literal

from lauren_ai._config import ApiKeyProvider, LLMConfig
from lauren_ai._exceptions import (
    AgentConfigError,
    AuthTransportError,
    ToolConversationIntegrityError,
    TransientTransportError,
    TransportError,
)
from lauren_ai._transport import (
    Completion,
    CompletionChunk,
    Embedding,
    Message,
    RequestOptions,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolSchema,
    estimate_message_tokens,
)

__all__ = ["OpenAITransport"]
logger = logging.getLogger(__name__)

_OPENAI_IMPORT_ERROR = (
    "The 'openai' package is required to use OpenAITransport.\n"
    "Install it with: pip install openai>=1.35\n"
    "Or install the extras: pip install lauren-ai[openai]"
)

# Models that do not support temperature.
_NO_TEMPERATURE_MODELS = frozenset({"o1", "o1-mini", "o1-preview", "o3", "o3-mini"})


def _require_openai() -> Any:
    """Import and return the ``openai`` module, raising a helpful error if absent.

    :return: The ``openai`` module.
    :raises ImportError: If ``openai`` is not installed.
    """
    try:
        import openai  # noqa: PLC0415

        return openai
    except ImportError as exc:
        raise ImportError(_OPENAI_IMPORT_ERROR) from exc


#: First openai-python release whose async client calls a callable ``api_key``
#: before every request.  Measured, not assumed: 1.105.0 and earlier *accept* the
#: callable without error and send ``str(callable)`` as the bearer token, so the
#: guard in :func:`_api_key_argument` is required, not a nicety.
_CALLABLE_API_KEY_MIN_OPENAI: tuple[int, int, int] = (1, 106, 0)
_VERSION_PREFIX = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def _openai_version(openai: Any) -> tuple[int, int, int] | None:
    """The installed SDK version as ``(major, minor, patch)``, or ``None`` if unparseable."""
    match = _VERSION_PREFIX.match(str(getattr(openai, "__version__", "")))
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _api_key_argument(openai: Any, api_key: str | ApiKeyProvider) -> str | Callable[[], Awaitable[str]]:
    """The value to pass as ``AsyncOpenAI(api_key=...)`` for a configured key.

    A ``str`` is returned unchanged.  An :data:`~lauren_ai._config.ApiKeyProvider`
    is wrapped so a plain function and a coroutine function both work (the SDK's
    async client only accepts an awaitable one) and so a provider returning
    anything but a non-empty ``str`` fails with a clear error that never echoes
    the value.

    :param openai: The imported ``openai`` module.
    :param api_key: The configured key or key provider.
    :raises AgentConfigError: If a provider is configured but the installed SDK
        is older than ``openai>=1.106.0``.
    """
    if isinstance(api_key, str):
        return api_key
    version = _openai_version(openai)
    if version is None or version < _CALLABLE_API_KEY_MIN_OPENAI:
        # An unparseable version is refused too: the failure mode of an old SDK
        # is silent (a bogus bearer token), so "unknown" must not mean "fine".
        installed = getattr(openai, "__version__", "unknown")
        raise AgentConfigError(
            f"A callable api_key needs openai>=1.106.0 (installed: {installed}); "
            "older releases send the callable's repr as the bearer token. "
            "Upgrade openai, or pass the key as a str."
        )

    async def _resolve() -> str:
        value = api_key()
        if inspect.isawaitable(value):
            value = await value
        if not isinstance(value, str) or not value:
            raise TypeError("the api_key provider must return a non-empty str")
        return value

    return _resolve


# ---------------------------------------------------------------------------
# Translation helpers
# ---------------------------------------------------------------------------


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK object or a JSON-like mapping."""

    if isinstance(value, Mapping):
        return value.get(name, default)
    # ``MagicMock`` creates arbitrary attributes on access.  Treat attributes
    # that were not explicitly assigned as absent so compatibility fixtures do
    # not masquerade as a provider-supplied value.
    if type(value).__module__.startswith("unittest.mock") and name not in vars(value):
        return default
    return getattr(value, name, default)


def _actionable_provider_message(exc: Exception) -> str:
    """Return a safe recovery hint for a missing reasoning replay error.

    Gateways such as Console Go report this as an ordinary HTTP 400.  The
    original exception contains no reasoning payload, but its provider wording
    is noisy and often leads callers to increase retries.  Keep the error
    non-transient while replacing this one known compatibility failure with a
    concise, payload-free recovery hint.
    """

    message = str(exc)
    lowered = message.lower()
    if "reasoning_content" in lowered and (
        "passed back" in lowered or "thinking mode" in lowered or "missing" in lowered
    ):
        return (
            "OpenAI-compatible provider rejected the assistant history because its "
            "required reasoning_content was not replayed. This is non-retryable; "
            "resume with a lauren-ai version that preserves reasoning content, "
            "or start a new conversation."
        )
    return message


def _classify_openai_exception(exc: Exception, *, provider: str) -> TransportError | None:
    """Classify an OpenAI SDK exception into a Lauren transport error.

    Shared by :class:`OpenAITransport` and
    :class:`~lauren_ai._transport._openai_responses.OpenAIResponsesTransport`
    so both map the SDK's exception types identically; only the *provider*
    label on the resulting error differs.

    :param exc: The exception raised by the OpenAI SDK.
    :param provider: The provider label to put on the transport error.
    :return: A :class:`TransportError` subclass, or ``None`` when *exc* is not an
        OpenAI SDK error (or the SDK is not importable).
    """
    try:
        import openai as _openai  # noqa: PLC0415
    except ImportError:
        return None

    status_code: int | None = getattr(exc, "status_code", None)

    if isinstance(exc, _openai.RateLimitError):
        return TransientTransportError(str(exc), status_code=429, provider=provider, cause=exc)
    if isinstance(exc, _openai.InternalServerError):
        return TransientTransportError(str(exc), status_code=status_code or 500, provider=provider, cause=exc)
    if isinstance(exc, _openai.AuthenticationError):
        return AuthTransportError(str(exc), status_code=status_code or 401, provider=provider, cause=exc)
    if isinstance(exc, _openai.PermissionDeniedError):
        return AuthTransportError(str(exc), status_code=status_code or 403, provider=provider, cause=exc)
    if isinstance(exc, _openai.APIStatusError):
        code = status_code or 0
        if code in (429,):
            return TransientTransportError(str(exc), status_code=code, provider=provider, cause=exc)
        if code >= 500:
            return TransientTransportError(str(exc), status_code=code, provider=provider, cause=exc)
        if code in (401, 403):
            return AuthTransportError(str(exc), status_code=code, provider=provider, cause=exc)
        return TransportError(
            _actionable_provider_message(exc),
            status_code=code,
            provider=provider,
            cause=exc,
        )
    if isinstance(exc, _openai.APIConnectionError):
        return TransientTransportError(str(exc), provider=provider, cause=exc)
    return None


def _content_block_to_openai(block: Any) -> dict[str, Any]:
    """Convert a :class:`~lauren_ai._transport.ContentBlock` (or plain dict) to OpenAI format.

    Accepts both ``ContentBlock`` dataclass instances and plain dicts (as stored
    by ``ShortTermMemory`` at runtime).

    :param block: The content block to convert.
    :return: OpenAI-compatible content dict.
    :rtype: dict[str, Any]
    """
    if not isinstance(block, (dict,)) and not hasattr(block, "type"):
        from lauren_ai._transport._multimodal import (  # noqa: PLC0415
            AudioContent,
            DocumentContent,
            ImageContent,
            UnsupportedContentError,
        )

        if isinstance(block, (ImageContent, AudioContent)):
            return block.to_openai_block()
        if isinstance(block, DocumentContent):
            raise UnsupportedContentError("OpenAI Chat Completions does not support DocumentContent")
    block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", "")
    if block_type == "text":
        text = block.get("text", "") if isinstance(block, dict) else (block.text or "")
        return {"type": "text", "text": text}
    if block_type == "image":
        source = block.get("source", {}) if isinstance(block, dict) else (block.source or {})
        if not isinstance(source, dict) and hasattr(source, "to_openai_block"):
            return source.to_openai_block()
        return {"type": "image_url", "image_url": source}
    if block_type == "audio":
        source = block.get("audio") if isinstance(block, dict) else getattr(block, "audio", None)
        if source is not None and hasattr(source, "to_openai_block"):
            return source.to_openai_block()
    if block_type == "tool_result":
        # Tool results are handled as separate messages in OpenAI's format.
        content = block.get("content", "") if isinstance(block, dict) else block.content
        if isinstance(content, list):
            content = json.dumps(content)
        return {"type": "text", "text": str(content or "")}
    # tool_use blocks don't appear in outgoing user messages normally.
    return {"type": "text", "text": ""}


def _message_to_openai(message: Any) -> list[dict[str, Any]]:
    """Convert a :class:`~lauren_ai._transport.Message` (or plain dict) to OpenAI message dict(s).

    Accepts both ``Message`` dataclass instances and plain dicts (as stored by
    ``ShortTermMemory`` at runtime).  OpenAI uses a flat message list; tool
    results are emitted as separate ``role="tool"`` messages.

    :param message: The message to convert.
    :return: List of OpenAI-compatible message dicts (usually length 1).
    :rtype: list[dict[str, Any]]
    """
    if isinstance(message, dict):
        role: str = message.get("role", "user")
        content: Any = message.get("content", "")
        reasoning_content: Any = message.get("reasoning_content")
    else:
        role = message.role
        content = message.content
        reasoning_content = getattr(message, "reasoning_content", None)

    if reasoning_content is not None and not isinstance(reasoning_content, str):
        raise ValueError("OpenAI reasoning_content must be a string when present")

    def _assistant_fields(payload: dict[str, Any]) -> dict[str, Any]:
        if role == "assistant" and reasoning_content is not None:
            payload["reasoning_content"] = reasoning_content
        return payload

    if isinstance(content, str):
        # Fast path for string content — but role="tool" messages MUST preserve
        # tool_call_id or OpenAI rejects the request with a 400.
        if role == "tool":
            tc_id = message.get("tool_call_id", "") if isinstance(message, dict) else ""
            if not tc_id:
                raise ToolConversationIntegrityError(
                    "OpenAI serialization blocked a tool result without an ID",
                    code="empty_result_id",
                    provider="openai",
                )
            return [{"role": "tool", "tool_call_id": tc_id, "content": content}]
        return [_assistant_fields({"role": role, "content": content})]

    result: list[dict[str, Any]] = []
    # Separate tool_result blocks from regular content.
    regular_blocks: list[Any] = []
    tool_result_blocks: list[Any] = []

    for block in content:
        block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", "")
        if block_type == "tool_result":
            tool_result_blocks.append(block)
        else:
            regular_blocks.append(block)

    # Emit tool result messages (role="tool") for user messages.
    for block in tool_result_blocks:
        if isinstance(block, dict):
            blk_content = block.get("content", "")
            blk_tool_use_id = block.get("tool_use_id", "")
        else:
            blk_content = block.content
            blk_tool_use_id = block.tool_use_id or ""
        if not blk_tool_use_id:
            raise ToolConversationIntegrityError(
                "OpenAI serialization blocked a tool result without an ID",
                code="empty_result_id",
                provider="openai",
            )
        if isinstance(blk_content, list):
            blk_content = json.dumps(blk_content)
        result.append(
            {
                "role": "tool",
                "tool_call_id": blk_tool_use_id,
                "content": str(blk_content or ""),
            }
        )

    # Build the main message.
    if regular_blocks or (not tool_result_blocks):
        content_parts: list[dict[str, Any]] = []
        tool_calls_list: list[dict[str, Any]] = []
        for block in regular_blocks:
            block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", "")
            if block_type == "tool_use":
                if isinstance(block, dict):
                    # ShortTermMemory stores tool_use blocks with an "id" key
                    blk_id = block.get("id") or block.get("tool_use_id") or ""
                    blk_name = block.get("name", "")
                    blk_input = block.get("input", {})
                else:
                    blk_id = block.tool_use_id or ""
                    blk_name = block.name or ""
                    blk_input = block.input or {}
                if not blk_id:
                    raise ToolConversationIntegrityError(
                        "OpenAI serialization blocked a tool call without an ID",
                        code="empty_call_id",
                        provider="openai",
                    )
                tool_calls_list.append(
                    {
                        "id": blk_id,
                        "type": "function",
                        "function": {
                            "name": blk_name,
                            "arguments": json.dumps(blk_input),
                        },
                    }
                )
            else:
                content_parts.append(_content_block_to_openai(block))

        msg: dict[str, Any] = {"role": role}
        if content_parts:
            if len(content_parts) == 1 and content_parts[0].get("type") == "text":
                msg["content"] = content_parts[0]["text"]
            else:
                msg["content"] = content_parts
        else:
            msg["content"] = ""
        if tool_calls_list:
            msg["tool_calls"] = tool_calls_list
        result.insert(0, _assistant_fields(msg))

    return result


def _tool_schema_to_openai(schema: Any) -> dict[str, Any]:
    """Convert a :class:`~lauren_ai._transport.ToolSchema` to the OpenAI tools format.

    Accepts both the ``ToolSchema`` dataclass and plain dicts (as returned by
    ``ToolRegistry.get_schemas()`` at runtime).

    :param schema: The tool schema to convert.
    :return: OpenAI-compatible tool dict.
    :rtype: dict[str, Any]
    """
    if isinstance(schema, dict):
        name = schema.get("name", "")
        description = schema.get("description", "")
        input_schema = schema.get("input_schema", {})
        kind = schema.get("kind", "function")
        provider_options = schema.get("provider_options", {})
    else:
        name = schema.name
        description = schema.description
        input_schema = schema.input_schema
        kind = schema.kind
        provider_options = schema.provider_options
    if kind != "function":
        result = dict(provider_options)
        result.setdefault("type", kind)
        if name:
            result.setdefault("name", name)
        if description:
            result.setdefault("description", description)
        if input_schema:
            result.setdefault("parameters", input_schema)
        return result
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": input_schema,
        },
    }


def _tool_choice_to_openai(tool_choice: ToolChoice) -> Any:
    """Convert a :class:`~lauren_ai._transport.ToolChoice` to OpenAI format.

    :param tool_choice: The tool choice constraint.
    :type tool_choice: ToolChoice
    :return: OpenAI tool_choice value (str or dict).
    :rtype: Any
    """
    if tool_choice.type == "auto":
        return "auto"
    if tool_choice.type == "any":
        return "required"
    # type == "tool"
    return {"type": "function", "function": {"name": tool_choice.name or ""}}


def _parse_stop_reason(
    raw: str | None,
) -> Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]:
    """Normalise OpenAI finish_reason to canonical stop reasons.

    :param raw: The OpenAI ``finish_reason`` string.
    :type raw: str | None
    :return: Canonical stop reason.
    :rtype: Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]
    """
    mapping: dict[str, Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]] = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }
    return mapping.get(raw or "stop", "end_turn")


# ---------------------------------------------------------------------------
# OpenAITransport
# ---------------------------------------------------------------------------


class OpenAITransport:
    """OpenAI Chat Completions transport.

    Handles:

    * Message translation between the Transport protocol and the OpenAI
      Chat Completions format (including tool-result messages as ``role="tool"``).
    * Tool calls using the ``tools`` / ``tool_calls`` API.
    * Streaming via ``stream=True`` on the async client.
    * Automatic omission of ``temperature`` for ``o1`` / ``o3`` models.
    * ``reasoning_effort`` for ``o1`` / ``o3`` models.
    * Automatic retries with exponential back-off on transient errors.

    :param config: LLM configuration for this transport.
    :type config: LLMConfig
    :param reasoning_effort: Optional reasoning effort for ``o1`` / ``o3``
        models.  Overrides any value from :class:`~lauren_ai._config.AgentConfig`.
    :type reasoning_effort: Literal["low", "medium", "high"] | None
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        reasoning_effort: str | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        """Initialise the transport.  The SDK client is created lazily.

        :param config: LLM configuration.
        :type config: LLMConfig
        :param reasoning_effort: Reasoning effort for o1/o3 models.
        :type reasoning_effort: Literal["low", "medium", "high"] | None
        """
        self._config = config
        self._reasoning_effort = reasoning_effort
        self._client: Any = client
        self._client_factory = client_factory
        self._owns_client = client is None and client_factory is None

    def _get_client(self) -> Any:
        """Return the cached async ``openai.AsyncOpenAI`` client.

        :return: The async OpenAI client.
        :raises ImportError: If ``openai`` is not installed.
        """
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory()
                return self._client
            openai = _require_openai()
            kwargs: dict[str, Any] = dict(self._config.client_options or {})
            kwargs.setdefault("max_retries", 0)
            kwargs.setdefault("timeout", self._config.timeout)
            if self._config.api_key is not None:
                kwargs.setdefault("api_key", _api_key_argument(openai, self._config.api_key))
            if self._config.base_url is not None:
                kwargs.setdefault("base_url", self._config.base_url)
            if self._config.default_headers is not None:
                kwargs.setdefault("default_headers", dict(self._config.default_headers))
            if self._config.default_query is not None:
                kwargs.setdefault("default_query", dict(self._config.default_query))
            self._client = openai.AsyncOpenAI(**kwargs)
        return self._client

    def get_client(self) -> Any:
        """Return the underlying async client, creating it lazily."""

        return self._get_client()

    async def close(self) -> None:
        """Close a Lauren-owned async client.

        Caller-supplied clients and factory-produced clients are not closed;
        their lifecycle remains with the caller.
        """

        if self._client is None or not self._owns_client:
            return
        close = getattr(self._client, "close", None)
        if close is not None:
            result = close()
            if isinstance(result, Awaitable):
                await result
        self._client = None

    def _classify_exception(self, exc: Exception) -> TransportError | None:
        """Classify an OpenAI SDK exception into a transport error.

        :param exc: The exception from the OpenAI SDK.
        :type exc: Exception
        :return: Classified :class:`TransportError` or ``None``.
        :rtype: TransportError | None
        """
        return _classify_openai_exception(exc, provider="openai")

    def _build_call_kwargs(
        self,
        messages_raw: list[dict[str, Any]],
        model: str,
        tools: list[ToolSchema] | None,
        tool_choice: ToolChoice | None,
        max_tokens: int,
        temperature: float,
        stop_sequences: list[str] | None,
        stream: bool,
        top_p: float | None = None,
        max_completion_tokens: int | None = None,
        request_options: RequestOptions | None = None,
    ) -> dict[str, Any]:
        """Build the keyword arguments dict for the OpenAI chat completions API.

        :param messages_raw: Pre-translated message dicts.
        :param model: Model identifier.
        :param tools: Tool schemas.
        :param tool_choice: Tool choice constraint.
        :param max_tokens: Maximum output tokens.
        :param temperature: Sampling temperature.
        :param stop_sequences: Stop sequences.
        :param stream: Whether to stream.
        :return: Keyword arguments dict.
        :rtype: dict[str, Any]
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages_raw,
            "stream": stream,
        }
        if max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = max_completion_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if stream:
            # Request usage in the final streaming chunk so token counts are
            # available to callers without a separate non-streaming call.
            kwargs["stream_options"] = {"include_usage": True}
        # o1/o3 models don't support temperature.
        is_reasoning_model = any(model.startswith(m) for m in _NO_TEMPERATURE_MODELS)
        if not is_reasoning_model:
            kwargs["temperature"] = temperature
        effort = self._reasoning_effort
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        if top_p is not None:
            kwargs["top_p"] = top_p

        if tools:
            kwargs["tools"] = [_tool_schema_to_openai(t) for t in tools]
        if tool_choice is not None and tools:
            kwargs["tool_choice"] = _tool_choice_to_openai(tool_choice)
        if stop_sequences is not None:
            kwargs["stop"] = stop_sequences
        if request_options is not None:
            provider_options = dict(request_options.provider or {})
            for key, value in provider_options.items():
                if key in kwargs:
                    raise ValueError(f"Duplicate OpenAI request option {key!r}")
                if request_options.extra_body and key in request_options.extra_body:
                    raise ValueError(f"Duplicate OpenAI request option {key!r} in provider and extra_body")
                kwargs[key] = value
            if request_options.extra_headers:
                kwargs["extra_headers"] = dict(request_options.extra_headers)
            if request_options.extra_query:
                kwargs["extra_query"] = dict(request_options.extra_query)
            if request_options.extra_body:
                duplicate_keys = set(request_options.extra_body).intersection(kwargs)
                if duplicate_keys:
                    names = ", ".join(sorted(duplicate_keys))
                    raise ValueError(f"Duplicate OpenAI request option(s) in extra_body: {names}")
                kwargs["extra_body"] = dict(request_options.extra_body)
            if request_options.timeout is not None:
                kwargs["timeout"] = request_options.timeout
        return kwargs

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        tools: list[ToolSchema] | None = None,
        tool_choice: ToolChoice | None = None,
        max_tokens: int = 4096,
        temperature: float = 1.0,
        stop_sequences: list[str] | None = None,
        stream: bool = False,
        thinking: bool = False,
        thinking_budget_tokens: int = 8000,
        top_p: float | None = None,
        max_completion_tokens: int | None = None,
        request_options: RequestOptions | None = None,
    ) -> Completion | AsyncIterator[CompletionChunk]:
        """Send messages to OpenAI and return the completion.

        :param messages: Conversation messages.
        :type messages: list[Message]
        :param model: OpenAI model identifier.
        :type model: str
        :param system: System prompt (prepended as a ``role="system"`` message).
        :type system: str | None
        :param tools: Tool schemas.
        :type tools: list[ToolSchema] | None
        :param tool_choice: Tool choice constraint.
        :type tool_choice: ToolChoice | None
        :param max_tokens: Maximum output tokens.
        :type max_tokens: int
        :param temperature: Sampling temperature (ignored for o1/o3 models).
        :type temperature: float
        :param stop_sequences: Custom stop sequences.
        :type stop_sequences: list[str] | None
        :param stream: Whether to return a streaming iterator.
        :type stream: bool
        :param thinking: Ignored for OpenAI; included for protocol compatibility.
        :type thinking: bool
        :param thinking_budget_tokens: Ignored for OpenAI.
        :type thinking_budget_tokens: int
        :return: A :class:`~lauren_ai._transport.Completion` or async iterator
            of :class:`~lauren_ai._transport.CompletionChunk`.
        :rtype: Completion | AsyncIterator[CompletionChunk]
        :raises TransientTransportError: On 429/5xx after retries.
        :raises AuthTransportError: On 401/403.
        :raises TransportError: On other provider errors.
        """
        from lauren_ai._memory import _validate_tool_history  # noqa: PLC0415

        report = _validate_tool_history(messages)
        if not report.ok:
            issue = report.first_issue
            assert issue is not None
            raise ToolConversationIntegrityError(
                (
                    "OpenAI request blocked by invalid tool history: "
                    f"code={issue.code} expected={issue.expected_count} observed={issue.observed_count}"
                ),
                code=issue.code,
                expected_count=issue.expected_count,
                observed_count=issue.observed_count,
                assistant_index=issue.assistant_index,
                repairable=issue.repairable,
                provider="openai",
            )

        client = self._get_client()

        # Translate all messages.
        openai_messages: list[dict[str, Any]] = []
        if system:
            openai_messages.append({"role": "system", "content": system})
        for msg in messages:
            openai_messages.extend(_message_to_openai(msg))

        effective_options = (self._config.request_options or RequestOptions()).merged(request_options)
        call_kwargs = self._build_call_kwargs(
            openai_messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=stop_sequences,
            stream=stream,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
            request_options=effective_options,
        )

        if stream:
            return self._stream(
                client,
                call_kwargs,
                model=model,
                include_raw_response=effective_options.include_raw_response,
            )
        else:
            retries = effective_options.max_retries
            return await self._complete_sync(
                client,
                call_kwargs,
                model=model,
                max_retries=retries,
                include_raw_response=effective_options.include_raw_response,
            )

    async def _complete_sync(
        self,
        client: Any,
        call_kwargs: dict[str, Any],
        *,
        model: str,
        max_retries: int | None = None,
        include_raw_response: bool = False,
    ) -> Completion:
        """Non-streaming completion with retry.

        :param client: OpenAI async client.
        :param call_kwargs: API call kwargs (without ``stream``).
        :param model: Model name.
        :return: :class:`~lauren_ai._transport.Completion`.
        :rtype: Completion
        """
        max_retries = max(0, self._config.max_retries if max_retries is None else max_retries)
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = await client.chat.completions.create(**call_kwargs)
                return self._response_to_completion(
                    response,
                    model=model,
                    include_raw_response=include_raw_response,
                )
            except Exception as exc:  # noqa: BLE001
                classified = self._classify_exception(exc)
                if classified is not None:
                    if isinstance(classified, TransientTransportError) and attempt < max_retries:
                        last_exc = classified
                        wait = (2**attempt) * 0.5
                        await asyncio.sleep(wait)
                        continue
                    raise classified from exc
                raise

        if last_exc is not None:
            raise last_exc
        raise TransportError("Unexpected retry loop exit", provider="openai")

    def _response_to_completion(
        self,
        response: Any,
        *,
        model: str,
        include_raw_response: bool = False,
    ) -> Completion:
        """Convert an OpenAI chat completion response to a
        :class:`~lauren_ai._transport.Completion`.

        :param response: OpenAI SDK ``ChatCompletion`` object.
        :param model: Model name.
        :return: Canonical :class:`~lauren_ai._transport.Completion`.
        :rtype: Completion
        """
        usage_obj = _field(response, "usage")
        prompt_details = _field(usage_obj, "prompt_tokens_details") if usage_obj else None
        completion_details = _field(usage_obj, "completion_tokens_details") if usage_obj else None
        usage = TokenUsage(
            input_tokens=_field(usage_obj, "prompt_tokens", 0) if usage_obj else 0,
            output_tokens=_field(usage_obj, "completion_tokens", 0) if usage_obj else 0,
            cache_read_tokens=_field(prompt_details, "cached_tokens", 0) if prompt_details else 0,
            reasoning_tokens=_field(completion_details, "reasoning_tokens", 0) if completion_details else 0,
            audio_input_tokens=_field(prompt_details, "audio_tokens", 0) if prompt_details else 0,
            audio_output_tokens=_field(completion_details, "audio_tokens", 0) if completion_details else 0,
            provider_metadata={"estimated": usage_obj is None} if usage_obj is not None else {"estimated": True},
        )

        choices = _field(response, "choices", [])
        if not choices:
            return Completion(
                id=_field(response, "id", f"chatcmpl_{uuid.uuid4().hex[:16]}"),
                model=_field(response, "model", model),
                content="",
                tool_calls=[],
                stop_reason="end_turn",
                usage=usage,
                provider="openai",
                request_id=_field(response, "id"),
                provider_metadata=self._response_metadata(response),
                raw_response=response if include_raw_response else None,
            )

        choice = choices[0]
        finish_reason = _field(choice, "finish_reason")
        stop_reason = _parse_stop_reason(finish_reason)

        msg = _field(choice, "message")
        content: str = ""
        tool_calls: list[ToolCall] = []
        reasoning_content: str | None = None

        if msg is not None:
            content = _field(msg, "content", "") or ""
            raw_reasoning_content = _field(msg, "reasoning_content")
            if raw_reasoning_content is not None and not isinstance(raw_reasoning_content, str):
                raise ValueError("OpenAI reasoning_content must be a string when present")
            reasoning_content = raw_reasoning_content
            raw_tool_calls = _field(msg, "tool_calls", None) or []
            for tc in raw_tool_calls:
                fn = _field(tc, "function")
                if fn is None:
                    continue
                arguments_str = _field(fn, "arguments", "{}") or "{}"
                try:
                    arguments = json.loads(arguments_str)
                except json.JSONDecodeError:
                    arguments = {"_raw": arguments_str}
                tool_calls.append(
                    ToolCall(
                        tool_use_id=_field(tc, "id", f"call_{uuid.uuid4().hex[:16]}"),
                        name=_field(fn, "name", ""),
                        input=arguments,
                    )
                )

        return Completion(
            id=_field(response, "id", f"chatcmpl_{uuid.uuid4().hex[:16]}"),
            model=_field(response, "model", model),
            content=content,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            reasoning_content=reasoning_content,
            provider="openai",
            request_id=_field(response, "id"),
            provider_metadata=self._response_metadata(response),
            raw_response=response if include_raw_response else None,
        )

    @staticmethod
    def _response_metadata(response: Any) -> dict[str, Any]:
        """Return safe scalar metadata from an OpenAI response."""

        metadata: dict[str, Any] = {}
        for name in ("model", "system_fingerprint", "service_tier"):
            value = _field(response, name)
            if value is not None:
                metadata[name] = value
        return metadata

    async def _stream(
        self,
        client: Any,
        call_kwargs: dict[str, Any],
        *,
        model: str,
        include_raw_response: bool = False,
    ) -> AsyncIterator[CompletionChunk]:
        """Perform a streaming completion and yield
        :class:`~lauren_ai._transport.CompletionChunk` objects.

        :param client: OpenAI async client.
        :param call_kwargs: API call kwargs (``stream=True`` must be set).
        :param model: Model name.
        :return: Async iterator of chunks.
        :rtype: AsyncIterator[CompletionChunk]
        """
        try:
            # Partial tool call accumulation state.
            _tool_call_state: dict[int, dict[str, Any]] = {}  # index -> {id, name, args}
            # A few OpenAI-compatible gateways send incremental reasoning
            # deltas and then repeat the complete value on the final chunk.
            # Keep the already emitted prefix so that the aggregate suffix is
            # emitted once rather than duplicating the provider field.
            _reasoning_emitted = ""

            async with await client.chat.completions.create(**call_kwargs) as stream:
                async for chunk in stream:
                    choices = _field(chunk, "choices", [])
                    usage_obj = _field(chunk, "usage")

                    if not choices and usage_obj is not None:
                        # Final usage chunk.
                        usage = TokenUsage(
                            input_tokens=_field(usage_obj, "prompt_tokens", 0),
                            output_tokens=_field(usage_obj, "completion_tokens", 0),
                        )
                        yield CompletionChunk(
                            usage=usage,
                            provider_metadata={"provider": "openai"},
                            raw_event=chunk if include_raw_response else None,
                        )
                        continue

                    if not choices:
                        continue

                    choice = choices[0]
                    delta = _field(choice, "delta")
                    finish_reason = _field(choice, "finish_reason")

                    if delta is not None:
                        # Text delta.
                        content = _field(delta, "content")
                        if content:
                            yield CompletionChunk(
                                delta=content,
                                provider_metadata={"provider": "openai"},
                                raw_event=chunk if include_raw_response else None,
                            )

                        # OpenAI-compatible reasoning models commonly expose
                        # hidden reasoning as ``delta.reasoning_content``.
                        # Keep it separate from visible text so the runner can
                        # attach it to the assistant message for exact replay.
                        reasoning_content = _field(delta, "reasoning_content")
                        if reasoning_content is not None:
                            if not isinstance(reasoning_content, str):
                                raise ValueError("OpenAI reasoning_content must be a string when present")
                            if finish_reason is not None and reasoning_content.startswith(_reasoning_emitted):
                                reasoning_content = reasoning_content[len(_reasoning_emitted) :]
                            yield CompletionChunk(
                                reasoning_content_delta=reasoning_content,
                                provider_metadata={"provider": "openai"},
                                raw_event=chunk if include_raw_response else None,
                            )
                            _reasoning_emitted += reasoning_content

                        # Tool call deltas.
                        raw_tc_deltas = _field(delta, "tool_calls", None) or []
                        for tc_delta in raw_tc_deltas:
                            idx = _field(tc_delta, "index", 0)
                            tc_id = _field(tc_delta, "id")
                            fn = _field(tc_delta, "function")
                            fn_name = _field(fn, "name") if fn else None
                            fn_args = _field(fn, "arguments", "") if fn else ""

                            if idx not in _tool_call_state:
                                _tool_call_state[idx] = {
                                    "id": tc_id or f"call_{uuid.uuid4().hex[:16]}",
                                    "name": fn_name or "",
                                    "args": "",
                                    "emitted_args": 0,
                                }
                            else:
                                if tc_id:
                                    _tool_call_state[idx]["id"] = tc_id
                                if fn_name:
                                    _tool_call_state[idx]["name"] = fn_name

                            _tool_call_state[idx]["args"] += fn_args or ""

                            # Use the accumulated name so the runner receives it
                            # on every delta once it is known — some models only
                            # emit the name on the first delta with an empty
                            # string or omit it entirely on subsequent deltas.
                            accumulated_name = _tool_call_state[idx]["name"]

                            # Buffer arguments until the identity is known. A
                            # fallback response must not create a second call,
                            # and emitting an unnamed argument delta would make
                            # the streaming parser produce an ambiguous call.
                            if not accumulated_name:
                                continue

                            emitted_args = int(_tool_call_state[idx]["emitted_args"])
                            pending_args = _tool_call_state[idx]["args"][emitted_args:]
                            _tool_call_state[idx]["emitted_args"] = len(_tool_call_state[idx]["args"])

                            yield CompletionChunk(
                                tool_call_delta=ToolCallDelta(
                                    tool_use_id=_tool_call_state[idx]["id"],
                                    name=accumulated_name,
                                    input_delta=pending_args,
                                )
                            )

                    if finish_reason is not None:
                        stop_reason = _parse_stop_reason(finish_reason)

                        # Some models (e.g. poolside) correctly signal
                        # finish_reason="tool_calls" but omit the function name
                        # from streaming deltas. When any accumulated tool call
                        # still has an empty name, fall back to a non-streaming
                        # call to get the complete, authoritative tool-call data.
                        if stop_reason == "tool_use" and any(not s["name"] for s in _tool_call_state.values()):
                            logger.debug(
                                "openai_transport: tool call name missing after "
                                "streaming — fetching non-streaming response"
                            )
                            fallback_kwargs = {**call_kwargs, "stream": False}
                            try:
                                sync_resp = await client.chat.completions.create(**fallback_kwargs)
                                sync_msg = getattr(
                                    getattr(sync_resp, "choices", [{}])[0],
                                    "message",
                                    None,
                                )
                                raw_tcs = getattr(sync_msg, "tool_calls", None) or []
                                missing_indices = [idx for idx, state in _tool_call_state.items() if not state["name"]]
                                for position, tc in enumerate(raw_tcs):
                                    tc_fn = getattr(tc, "function", None)
                                    if tc_fn is None:
                                        continue
                                    tc_name = getattr(tc_fn, "name", "") or ""
                                    tc_args = getattr(tc_fn, "arguments", "") or ""
                                    logger.debug("openai_transport: fallback tool call name=%r", tc_name)
                                    if tc_name and position < len(missing_indices):
                                        state = _tool_call_state[missing_indices[position]]
                                        # Reuse the already-streamed call ID so
                                        # fallback data cannot create a second
                                        # assistant tool call. The buffered
                                        # unnamed arguments were never emitted;
                                        # the fallback supplies them now.
                                        yield CompletionChunk(
                                            tool_call_delta=ToolCallDelta(
                                                tool_use_id=state["id"],
                                                name=tc_name,
                                                input_delta=tc_args,
                                            )
                                        )
                            except Exception as _fb_exc:  # noqa: BLE001
                                logger.warning(
                                    "openai_transport: fallback non-streaming call failed (%s)",
                                    type(_fb_exc).__name__,
                                )

                        # Include usage if present in the same chunk.
                        chunk_usage: TokenUsage | None = None
                        if usage_obj is not None:
                            chunk_usage = TokenUsage(
                                input_tokens=_field(usage_obj, "prompt_tokens", 0),
                                output_tokens=_field(usage_obj, "completion_tokens", 0),
                            )
                        yield CompletionChunk(stop_reason=stop_reason, usage=chunk_usage)

        except Exception as exc:  # noqa: BLE001
            classified = self._classify_exception(exc)
            if classified is not None:
                raise classified from exc
            raise

    async def embed(
        self,
        inputs: list[str],
        *,
        model: str,
        dimensions: int | None = None,
    ) -> list[Embedding]:
        """Generate embeddings using the OpenAI Embeddings API.

        :param inputs: Strings to embed.
        :type inputs: list[str]
        :param model: OpenAI embedding model identifier (e.g. ``"text-embedding-3-small"``).
        :type model: str
        :param dimensions: Desired embedding dimensions (supported on
            ``text-embedding-3-*`` models).
        :type dimensions: int | None
        :return: List of :class:`~lauren_ai._transport.Embedding` objects.
        :rtype: list[Embedding]
        :raises TransportError: On provider errors.
        """
        client = self._get_client()
        kwargs: dict[str, Any] = {"input": inputs, "model": model}
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        try:
            response = await client.embeddings.create(**kwargs)
            return [Embedding(index=item.index, vector=item.embedding) for item in response.data]
        except Exception as exc:  # noqa: BLE001
            classified = self._classify_exception(exc)
            if classified is not None:
                raise classified from exc
            raise

    async def structured_complete(
        self,
        messages: list[Message],
        *,
        model: str,
        model_cls: type[Any],
    ) -> Any:
        """Use Chat Completions native Pydantic parsing when available."""

        client = self._get_client()
        parse = getattr(getattr(client, "chat", None), "completions", None)
        parse = getattr(parse, "parse", None)
        if parse is None:
            raise NotImplementedError("The installed OpenAI SDK does not expose chat.completions.parse")

        openai_messages: list[dict[str, Any]] = []
        for message in messages:
            openai_messages.extend(_message_to_openai(message))
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": self._config.max_tokens,
            "response_format": model_cls,
        }
        if not any(model.startswith(prefix) for prefix in _NO_TEMPERATURE_MODELS):
            kwargs["temperature"] = self._config.temperature
        result = await parse(**kwargs)
        choices = getattr(result, "choices", [])
        if not choices:
            raise ValueError("OpenAI structured response contained no choices")
        parsed_message = getattr(choices[0], "message", None)
        parsed = getattr(parsed_message, "parsed", None)
        if parsed is None:
            refusal = getattr(parsed_message, "refusal", None)
            raise ValueError(f"OpenAI structured response was not parsed: {refusal or 'no parsed value'}")
        return parsed

    async def count_tokens(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> int:
        """Estimate token count using the 4-chars-per-token heuristic.

        OpenAI does not expose a token-counting endpoint, so this method uses
        a character-based heuristic (4 chars ≈ 1 token).

        :param messages: Conversation messages.
        :type messages: list[Message]
        :param model: Model identifier (informational).
        :type model: str
        :param system: System prompt.
        :type system: str | None
        :param tools: Tool schemas.
        :type tools: list[ToolSchema] | None
        :return: Estimated token count.
        :rtype: int
        """
        return estimate_message_tokens(messages, system, tools)
