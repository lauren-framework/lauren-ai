"""OpenAI Responses transport for ``lauren-ai``.

Talks to ``POST /v1/responses`` through the official ``openai`` SDK's
``client.responses`` resource.  The SDK is an optional dependency, imported
lazily, exactly as for :class:`~lauren_ai._transport._openai.OpenAITransport`.

Install with::

    pip install lauren-ai[openai]

Select it with ``LLMConfig(provider="openai_responses", ...)`` or
:meth:`LLMConfig.for_openai_responses() <lauren_ai._config.LLMConfig.for_openai_responses>`.

How a call maps onto the Responses API
--------------------------------------
============================  =================================================
Lauren input                  Responses request field
============================  =================================================
``system``                    ``instructions`` (never a system-role input item)
user / assistant text         ``input`` message items
assistant tool call           ``input`` item ``function_call`` (``call_id``)
tool result                   ``input`` item ``function_call_output``
tool schemas                  ``tools`` (flat ``{"type": "function", ...}``)
``max_tokens``                ``max_output_tokens`` (``max_completion_tokens`` wins)
``temperature``               ``temperature``, unless it is the default ``1.0``
``top_p``                     ``top_p``
``provider["reasoning_effort"]``  ``reasoning: {"effort": ...}``
============================  =================================================

The whole history is resent in ``input`` on every call.  The transport never
uses ``previous_response_id``, so it works with ``store=False``.

Stop sequences have no Responses equivalent and are not sent (one warning per
transport).  Reasoning summaries are requested only when the caller asks for
them (``provider={"reasoning": {"summary": "auto"}}``); some organisations must
be verified before a service will return them.  ``reasoning_content`` is output
for display and is never replayed in the next request.

:class:`~lauren_ai._config.ResponsesOptions` (``LLMConfig.responses_options``)
adjusts the mechanics for services that accept only part of the API: ``store``,
``stream_only``, a set of fields to ``omit`` and a ``request_transform`` that
sees the finished request body last.

A turn is successful only after the service sends ``response.completed`` (or
``response.incomplete``).  A stream that ends without either raises
:class:`~lauren_ai._exceptions.TransientTransportError`.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Literal, TypeVar

from lauren_ai._config import LLMConfig, ResponsesOptions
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
from lauren_ai._transport._multimodal import AudioContent, DocumentContent, ImageContent, UnsupportedContentError
from lauren_ai._transport._openai import (
    _api_key_argument,
    _classify_openai_exception,
    _field,
    _openai_version,
    _require_openai,
)

__all__ = ["OpenAIResponsesTransport", "ResponsesStreamError"]

logger = logging.getLogger(__name__)

PROVIDER = "openai_responses"

#: Oldest ``openai`` release the transport supports, found by running the contract
#: tests (``tests/unit/test_openai_responses_sdk_contract.py``) against every 1.x
#: release from 1.66.0, the first with ``client.responses``.  Everything works from
#: 1.66.0 except one thing: releases before 1.97.2 do not decode the Responses
#: ``error`` stream event.  They turn it into a bogus ``ResponseAudioDeltaEvent``
#: with no ``type``, so a rate-limit or sign-in error mid-stream would surface as
#: "stream ended before response.completed" and lose the provider's error code.
#: 1.97.2 is the first release that yields a ``ResponseErrorEvent``.  A callable
#: ``api_key`` needs the newer floor (1.106.0) enforced by
#: :func:`lauren_ai._transport._openai._api_key_argument`.
_RESPONSES_MIN_OPENAI: tuple[int, int, int] = (1, 97, 2)

#: Models that reject ``temperature`` outright (reasoning models).
_NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")

_T = TypeVar("_T")


def _floor_text() -> str:
    return ".".join(str(part) for part in _RESPONSES_MIN_OPENAI)


_StopReason = Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]


class ResponsesStreamError(Exception):
    """A failure the service reported *inside* a Responses stream.

    Carries the provider's own ``code`` and ``param`` so callers can branch on
    them.  It is the ``__cause__`` of the :class:`~lauren_ai._exceptions.TransportError`
    the transport raises, mirroring how an SDK ``APIStatusError`` stays in the
    chain for an HTTP-level failure.

    :param code: The service's error code, if it sent one.
    :param message: The service's error message.
    :param param: The request field the error is about, if any.
    :param response_id: The id of the failed response, if known.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        param: str | None = None,
        response_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.param = param
        self.response_id = response_id


# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def _text_of(content: Any) -> str:
    """Flatten tool-result content to the string a ``function_call_output`` carries."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif _field(part, "type") == "text" and isinstance(_field(part, "text"), str):
                texts.append(_field(part, "text"))
            else:
                return json.dumps(content, default=str)
        return "".join(texts)
    return str(content)


def _image_part(block: Any) -> dict[str, Any]:
    """Convert an image block to an ``input_image`` content part."""
    if isinstance(block, ImageContent):
        chat_block = block.to_openai_block()
        image_url = chat_block["image_url"]
        url = image_url["url"] if isinstance(image_url, Mapping) else str(image_url)
        return {"type": "input_image", "image_url": url}
    source = _field(block, "source") or {}
    if hasattr(source, "to_openai_block"):
        return _image_part(source)
    if isinstance(source, Mapping):
        if source.get("url"):
            return {"type": "input_image", "image_url": str(source["url"])}
        if source.get("type") == "base64" and source.get("data"):
            media_type = source.get("media_type", "image/png")
            return {"type": "input_image", "image_url": f"data:{media_type};base64,{source['data']}"}
        inner = source.get("image_url")
        if isinstance(inner, Mapping) and inner.get("url"):
            return {"type": "input_image", "image_url": str(inner["url"])}
    raise UnsupportedContentError("The Responses transport could not read the image block")


def _block_to_item_part(block: Any, role: str) -> dict[str, Any] | None:
    """Convert one non-tool content block to a content part, or ``None`` to skip it."""
    if isinstance(block, str):
        return {"type": "output_text" if role == "assistant" else "input_text", "text": block}
    if isinstance(block, (AudioContent, DocumentContent)):
        kind = "audio" if isinstance(block, AudioContent) else "document"
        raise UnsupportedContentError(f"The OpenAI Responses transport does not support {kind} content")
    if isinstance(block, ImageContent):
        return _image_part(block)
    block_type = _field(block, "type", "")
    if block_type == "text":
        text = _field(block, "text") or ""
        return {"type": "output_text" if role == "assistant" else "input_text", "text": text}
    if block_type == "image":
        return _image_part(block)
    if block_type == "audio":
        raise UnsupportedContentError("The OpenAI Responses transport does not support audio content")
    return None


def _flush_parts(items: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
    """Emit the accumulated content parts as one message item and clear them."""
    if not parts:
        return
    if len(parts) == 1 and parts[0]["type"] in ("input_text", "output_text"):
        items.append({"role": role, "content": parts[0]["text"]})
    else:
        items.append({"role": role, "content": list(parts)})
    parts.clear()


def _message_to_items(message: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert one Lauren message (dataclass or stored dict) to Responses input items.

    :return: ``(items, instructions)``.  *instructions* holds the text of any
        ``system`` / ``developer`` message; the caller folds it into the request's
        ``instructions`` because a system-role input item is not accepted by every
        service.
    :raises ToolConversationIntegrityError: For a tool call or result without an id.
    """
    role = str(_field(message, "role", "user"))
    content = _field(message, "content", "")
    items: list[dict[str, Any]] = []

    if role in ("system", "developer"):
        text = _text_of(content)
        return [], [text] if text else []

    if role == "tool":
        call_id = _field(message, "tool_call_id", "") if isinstance(message, Mapping) else ""
        if not call_id:
            raise ToolConversationIntegrityError(
                "OpenAI Responses serialization blocked a tool result without an ID",
                code="empty_result_id",
                provider=PROVIDER,
            )
        return [{"type": "function_call_output", "call_id": call_id, "output": _text_of(content)}], []

    if isinstance(content, str):
        if content or role != "assistant":
            items.append({"role": role, "content": content})
        return items, []

    results: list[dict[str, Any]] = []
    body: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    for block in content:
        block_type = _field(block, "type", "") if not isinstance(block, str) else "text"
        if block_type == "tool_result":
            call_id = _field(block, "tool_use_id", "") or ""
            if not call_id:
                raise ToolConversationIntegrityError(
                    "OpenAI Responses serialization blocked a tool result without an ID",
                    code="empty_result_id",
                    provider=PROVIDER,
                )
            results.append(
                {"type": "function_call_output", "call_id": call_id, "output": _text_of(_field(block, "content"))}
            )
        elif block_type == "tool_use":
            call_id = _field(block, "id") or _field(block, "tool_use_id") or ""
            if not call_id:
                raise ToolConversationIntegrityError(
                    "OpenAI Responses serialization blocked a tool call without an ID",
                    code="empty_call_id",
                    provider=PROVIDER,
                )
            _flush_parts(body, role, parts)
            body.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": _field(block, "name", "") or "",
                    "arguments": json.dumps(_field(block, "input") or {}),
                }
            )
        else:
            part = _block_to_item_part(block, role)
            if part is not None:
                parts.append(part)
    _flush_parts(body, role, parts)
    # Tool outputs answer the previous assistant turn's calls, so they come first.
    return results + body, []


def _tool_schema_to_responses(schema: Any) -> dict[str, Any]:
    """Convert a :class:`ToolSchema` (or stored dict) to a Responses ``tools`` entry.

    Responses function tools are flat (``name`` beside ``type``, not nested under
    ``function``).  ``strict`` is sent as ``False`` explicitly because the API's
    default is strict, which would reject Lauren's ordinary JSON schemas.
    """
    name = _field(schema, "name", "")
    description = _field(schema, "description", "")
    input_schema = _field(schema, "input_schema", {})
    kind = _field(schema, "kind", "function")
    provider_options = _field(schema, "provider_options", {}) or {}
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
    tool: dict[str, Any] = {"type": "function", "name": name, "parameters": input_schema, "strict": False}
    if description:
        tool["description"] = description
    return tool


def _tool_choice_to_responses(tool_choice: ToolChoice) -> str | dict[str, Any]:
    if tool_choice.type == "auto":
        return "auto"
    if tool_choice.type == "any":
        return "required"
    return {"type": "function", "name": tool_choice.name or ""}


# ---------------------------------------------------------------------------
# Response translation
# ---------------------------------------------------------------------------


def _usage_from(usage_obj: Any) -> TokenUsage:
    """Convert a Responses ``usage`` object to :class:`TokenUsage`."""
    if usage_obj is None:
        return TokenUsage(input_tokens=0, output_tokens=0, provider_metadata={"estimated": True})
    input_details = _field(usage_obj, "input_tokens_details")
    output_details = _field(usage_obj, "output_tokens_details")
    return TokenUsage(
        input_tokens=_field(usage_obj, "input_tokens", 0) or 0,
        output_tokens=_field(usage_obj, "output_tokens", 0) or 0,
        cache_read_tokens=(_field(input_details, "cached_tokens", 0) or 0) if input_details else 0,
        reasoning_tokens=(_field(output_details, "reasoning_tokens", 0) or 0) if output_details else 0,
        provider_metadata={"estimated": False},
    )


def _stop_reason_for(status: str | None, incomplete_reason: str | None, has_calls: bool) -> _StopReason:
    """Map a finished response's status to a Lauren stop reason."""
    if status == "incomplete" and incomplete_reason != "content_filter":
        return "max_tokens"
    if has_calls:
        return "tool_use"
    return "end_turn"


def _parse_arguments(arguments: str) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw": arguments}
    return parsed if isinstance(parsed, dict) else {"_raw": arguments}


def _output_items(response: Any) -> list[Any]:
    return list(_field(response, "output", None) or [])


def _reasoning_text(item: Any) -> str:
    """Join the summary (and raw reasoning) text of one ``reasoning`` output item."""
    texts = [
        _field(part, "text") for part in (_field(item, "summary", None) or []) if isinstance(_field(part, "text"), str)
    ]
    if not texts:
        texts = [
            _field(part, "text")
            for part in (_field(item, "content", None) or [])
            if isinstance(_field(part, "text"), str)
        ]
    return "\n\n".join(texts)


def _error_for(
    code: str | None,
    message: str,
    *,
    param: str | None = None,
    response_id: str | None = None,
) -> TransportError:
    """Build the transport error for a failure reported inside a response.

    The service's code and param stay reachable on the ``__cause__``
    (:class:`ResponsesStreamError`).  Only the conditions OpenAI documents as
    retryable are transient; everything else, including a service-specific code
    this library does not know, is a plain non-retryable error.
    """
    cause = ResponsesStreamError(message, code=code, param=param, response_id=response_id)
    text = f"OpenAI Responses request failed (code={code}): {message}" if code else f"OpenAI Responses: {message}"
    if code == "rate_limit_exceeded":
        err: TransportError = TransientTransportError(text, status_code=429, provider=PROVIDER, cause=cause)
    elif code in ("server_error", "internal_error", "service_unavailable", "overloaded"):
        status = 500 if code == "server_error" else 503
        err = TransientTransportError(text, status_code=status, provider=PROVIDER, cause=cause)
    elif code in ("invalid_api_key", "authentication_error", "invalid_authentication"):
        err = AuthTransportError(text, status_code=401, provider=PROVIDER, cause=cause)
    else:
        err = TransportError(text, provider=PROVIDER, cause=cause)
    err.__cause__ = cause
    return err


class _Call:
    """One function call being assembled from stream events."""

    __slots__ = ("item_id", "call_id", "name", "arguments", "emitted", "started")

    def __init__(self, item_id: str, call_id: str, name: str) -> None:
        self.item_id = item_id
        self.call_id = call_id
        self.name = name
        self.arguments = ""
        self.emitted = 0
        self.started = False


class _StreamTranslator:
    """Turns Responses stream events into :class:`CompletionChunk` objects.

    Events are matched on their ``type`` string rather than on SDK classes, so the
    translation does not depend on which SDK line produced them and unknown event
    types are ignored.  ``completed`` is true only after ``response.completed`` or
    ``response.incomplete``.
    """

    def __init__(self, *, include_raw: bool) -> None:
        self._include_raw = include_raw
        self._by_item: dict[str, _Call] = {}
        self._by_index: dict[int, _Call] = {}
        self.calls: list[_Call] = []
        self._summary_key: tuple[str, int] | None = None
        self.text = ""
        self.reasoning = ""
        self.completed = False
        self.response_id: str | None = None
        self.model: str | None = None
        self.stop_reason: _StopReason = "end_turn"
        self.usage: TokenUsage | None = None
        self.final_response: Any = None

    # -- helpers ---------------------------------------------------------

    def _raw(self, event: Any) -> Any:
        return event if self._include_raw else None

    def _remember(self, response: Any) -> None:
        if response is None:
            return
        self.response_id = _field(response, "id") or self.response_id
        self.model = _field(response, "model") or self.model

    def _register(self, item: Any, output_index: int | None) -> _Call:
        raw_id = _field(item, "id")
        raw_call_id = _field(item, "call_id")
        call = self._by_item.get(raw_id) if raw_id else None
        if call is None and raw_call_id:
            call = next((c for c in self.calls if c.call_id == raw_call_id), None)
        if call is None:
            item_id = raw_id or f"item_{uuid.uuid4().hex[:12]}"
            call = _Call(item_id, raw_call_id or item_id, _field(item, "name", "") or "")
            self._by_item[item_id] = call
            self.calls.append(call)
        else:
            call.call_id = _field(item, "call_id") or call.call_id
            call.name = _field(item, "name") or call.name
        if output_index is not None:
            self._by_index[output_index] = call
        return call

    def _find(self, event: Any) -> _Call | None:
        item_id = _field(event, "item_id")
        if item_id in self._by_item:
            return self._by_item[item_id]
        index = _field(event, "output_index")
        return self._by_index.get(index) if isinstance(index, int) else None

    def _emit_pending(self, call: _Call, event: Any) -> list[CompletionChunk]:
        """Emit the not-yet-sent part of a call's arguments, once its name is known."""
        if not call.name:
            return []
        pending = call.arguments[call.emitted :]
        if not pending and call.started:
            return []
        call.started = True
        call.emitted = len(call.arguments)
        return [
            CompletionChunk(
                tool_call_delta=ToolCallDelta(tool_use_id=call.call_id, name=call.name, input_delta=pending),
                raw_event=self._raw(event),
            )
        ]

    def _text_chunk(self, text: str, event: Any) -> list[CompletionChunk]:
        if not text:
            return []
        self.text += text
        return [CompletionChunk(delta=text, provider_metadata={"provider": PROVIDER}, raw_event=self._raw(event))]

    def _reasoning_chunk(self, text: str, event: Any, key: tuple[str, int] | None = None) -> list[CompletionChunk]:
        if text == "":
            return []
        if key is not None and self._summary_key is not None and key != self._summary_key and self.reasoning:
            text = "\n\n" + text
        if key is not None:
            self._summary_key = key
        self.reasoning += text
        return [
            CompletionChunk(
                reasoning_content_delta=text, provider_metadata={"provider": PROVIDER}, raw_event=self._raw(event)
            )
        ]

    # -- the event switch ------------------------------------------------

    def feed(self, event: Any) -> list[CompletionChunk]:
        """Translate one event into zero or more chunks, raising on a failed response."""
        kind = _field(event, "type", "")

        if kind in ("response.created", "response.in_progress", "response.queued"):
            self._remember(_field(event, "response"))
            return []

        if kind == "response.output_text.delta" or kind == "response.refusal.delta":
            return self._text_chunk(_field(event, "delta", "") or "", event)

        if kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            index = _field(event, "summary_index", None)
            key = (str(_field(event, "item_id", "")), index) if isinstance(index, int) else None
            return self._reasoning_chunk(_field(event, "delta", "") or "", event, key)

        if kind == "response.output_item.added":
            item = _field(event, "item")
            if _field(item, "type") != "function_call":
                return []
            call = self._register(item, _field(event, "output_index"))
            initial = _field(item, "arguments", "") or ""
            if initial and not call.arguments:
                call.arguments = initial
            return self._emit_pending(call, event)

        if kind == "response.function_call_arguments.delta":
            found = self._find(event)
            if found is None:
                # Arguments before the item announcement: keep them until it arrives.
                item_id = str(_field(event, "item_id") or f"item_{uuid.uuid4().hex[:12]}")
                found = _Call(item_id, item_id, "")
                self._by_item[item_id] = found
                self.calls.append(found)
                index = _field(event, "output_index")
                if isinstance(index, int):
                    self._by_index[index] = found
            found.arguments += _field(event, "delta", "") or ""
            return self._emit_pending(found, event)

        if kind == "response.function_call_arguments.done":
            target = self._find(event)
            final = _field(event, "arguments")
            if target is None or not isinstance(final, str):
                return []
            target.arguments = final
            return self._emit_pending(target, event)

        if kind == "response.output_item.done":
            item = _field(event, "item")
            if _field(item, "type") != "function_call":
                return []
            call = self._register(item, _field(event, "output_index"))
            final = _field(item, "arguments")
            if isinstance(final, str) and final:
                call.arguments = final
            return self._emit_pending(call, event)

        if kind in ("response.completed", "response.incomplete"):
            return self._finish(event, kind == "response.incomplete")

        if kind == "response.failed":
            response = _field(event, "response")
            error = _field(response, "error")
            raise _error_for(
                _field(error, "code"),
                _field(error, "message") or "the response failed",
                param=_field(error, "param"),
                response_id=_field(response, "id"),
            )

        if kind == "error":
            raise _error_for(
                _field(event, "code"),
                _field(event, "message") or "the stream reported an error",
                param=_field(event, "param"),
                response_id=self.response_id,
            )

        return []

    def _finish(self, event: Any, incomplete: bool) -> list[CompletionChunk]:
        response = _field(event, "response")
        self._remember(response)
        self.final_response = response
        chunks: list[CompletionChunk] = []

        # A service (or proxy) that sent only the final response, or a delta stream
        # with gaps, still has to produce a complete turn: the finished ``output``
        # is authoritative for anything the deltas did not carry.
        for item in _output_items(response):
            item_type = _field(item, "type")
            if item_type == "function_call":
                call = self._register(item, None)
                final = _field(item, "arguments")
                if isinstance(final, str) and final:
                    call.arguments = final
                chunks.extend(self._emit_pending(call, event))
            elif item_type == "message" and not self.text:
                for part in _field(item, "content", None) or []:
                    text = _field(part, "text") or _field(part, "refusal") or ""
                    if isinstance(text, str):
                        chunks.extend(self._text_chunk(text, event))
            elif item_type == "reasoning" and not self.reasoning:
                chunks.extend(self._reasoning_chunk(_reasoning_text(item), event))

        details = _field(response, "incomplete_details")
        reason = _field(details, "reason") if details else None
        status = "incomplete" if incomplete else _field(response, "status")
        has_calls = any(call.name for call in self.calls)
        self.stop_reason = _stop_reason_for(status, reason, has_calls)
        self.usage = _usage_from(_field(response, "usage"))
        metadata: dict[str, Any] = {"provider": PROVIDER}
        if self.response_id:
            metadata["response_id"] = self.response_id
        if reason:
            metadata["incomplete_reason"] = reason
        chunks.append(
            CompletionChunk(
                stop_reason=self.stop_reason,
                usage=self.usage,
                provider_metadata=metadata,
                raw_event=self._raw(event),
            )
        )
        self.completed = True
        return chunks

    def tool_calls(self) -> list[ToolCall]:
        return [
            ToolCall(tool_use_id=call.call_id, name=call.name, input=_parse_arguments(call.arguments))
            for call in self.calls
            if call.name
        ]


async def _aclose(stream: Any) -> None:
    """Close an SDK stream (or a stand-in) if it can be closed."""
    close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class OpenAIResponsesTransport:
    """Transport for the OpenAI Responses API (``POST /v1/responses``).

    Implements :class:`~lauren_ai._transport.Transport`: ``complete`` (streaming
    and not), ``count_tokens`` (an estimate), and ``embed`` (unsupported).  See the
    module docstring for how a call maps onto the request, and
    :class:`~lauren_ai._config.ResponsesOptions` for the adjustable mechanics.

    :param config: LLM configuration.  ``config.api_key`` may be an
        :data:`~lauren_ai._config.ApiKeyProvider`, which is asked for the key
        before every request.
    :param reasoning_effort: Reasoning effort sent as ``reasoning: {"effort": ...}``.
    :param client: A ready ``AsyncOpenAI`` client (its lifecycle stays with the caller).
    :param client_factory: A callable that builds the client lazily.
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        reasoning_effort: str | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._config = config
        self._options: ResponsesOptions = config.responses_options or ResponsesOptions()
        self._reasoning_effort = reasoning_effort
        self._client: Any = client
        self._client_factory = client_factory
        self._owns_client = client is None and client_factory is None
        self._warned_stop_sequences = False

    # -- client ----------------------------------------------------------

    def _get_client(self) -> Any:
        """Return the cached async client, creating it lazily.

        :raises ImportError: If ``openai`` is not installed.
        :raises AgentConfigError: If the installed SDK predates the Responses API.
        """
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory()
            else:
                openai = _require_openai()
                version = _openai_version(openai)
                if version is not None and version < _RESPONSES_MIN_OPENAI:
                    raise AgentConfigError(
                        f"provider='openai_responses' needs openai>={_floor_text()} "
                        f"(installed: {openai.__version__}). Upgrade with: pip install -U openai"
                    )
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
        if getattr(self._client, "responses", None) is None:
            raise AgentConfigError(
                "provider='openai_responses' needs a client with a 'responses' resource "
                f"(openai>={_floor_text()}). Upgrade with: pip install -U openai"
            )
        return self._client

    def get_client(self) -> Any:
        """Return the underlying async client, creating it lazily."""
        return self._get_client()

    async def close(self) -> None:
        """Close a Lauren-owned client; caller-supplied and factory clients stay open."""
        if self._client is None or not self._owns_client:
            return
        close = getattr(self._client, "close", None)
        if close is not None:
            result = close()
            if isinstance(result, Awaitable):
                await result
        self._client = None

    def _classify_exception(self, exc: Exception) -> TransportError | None:
        """Classify an OpenAI SDK exception exactly as :class:`OpenAITransport` does.

        One addition: a stream can carry ``{"error": {...}}`` data, which the SDK
        raises as a bare ``openai.APIError`` (no HTTP status).  The Responses
        transport reads streams to the end on every path, so it classifies that
        error by its ``code`` like any other in-stream failure instead of leaking
        the SDK exception.  The SDK error stays as ``__cause__``.
        """
        classified = _classify_openai_exception(exc, provider=PROVIDER)
        if classified is not None:
            return classified
        try:
            import openai as _openai  # noqa: PLC0415
        except ImportError:
            return None
        if isinstance(exc, _openai.APIError):
            code = getattr(exc, "code", None)
            param = getattr(exc, "param", None)
            return _error_for(
                code if isinstance(code, str) else None,
                str(getattr(exc, "message", None) or exc),
                param=param if isinstance(param, str) else None,
            )
        return None

    # -- request ---------------------------------------------------------

    def _build_body(
        self,
        *,
        messages: list[Message],
        model: str,
        system: str | None,
        tools: list[ToolSchema] | None,
        tool_choice: ToolChoice | None,
        max_tokens: int,
        temperature: float,
        stop_sequences: list[str] | None,
        top_p: float | None,
        max_completion_tokens: int | None,
        request_options: RequestOptions,
        wire_stream: bool,
    ) -> dict[str, Any]:
        """Build the finished request body: JSON fields only, after ``omit`` and the transform."""
        input_items: list[dict[str, Any]] = []
        instructions: list[str] = [system] if system else []
        for message in messages:
            items, extra_instructions = _message_to_items(message)
            input_items.extend(items)
            instructions.extend(extra_instructions)

        body: dict[str, Any] = {"model": model, "input": input_items, "stream": wire_stream}
        if instructions:
            body["instructions"] = "\n\n".join(instructions)
        body["max_output_tokens"] = max_completion_tokens if max_completion_tokens is not None else max_tokens
        # 1.0 is the API default; reasoning models reject the field outright.
        if temperature != 1.0 and not model.startswith(_NO_TEMPERATURE_PREFIXES):
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if tools:
            body["tools"] = [_tool_schema_to_responses(t) for t in tools]
            if tool_choice is not None:
                body["tool_choice"] = _tool_choice_to_responses(tool_choice)
        if stop_sequences and not self._warned_stop_sequences:
            self._warned_stop_sequences = True
            logger.warning("openai_responses: the Responses API has no stop sequences; stop_sequences are not sent")
        if self._options.store is not None:
            body["store"] = self._options.store

        provider_options = dict(request_options.provider or {})
        effort = provider_options.pop("reasoning_effort", None)
        if effort is not None and self._reasoning_effort is not None:
            raise ValueError("Duplicate OpenAI request option 'reasoning_effort'")
        effort = effort if effort is not None else self._reasoning_effort
        if effort is not None:
            reasoning = dict(provider_options.pop("reasoning", None) or {})
            if "effort" in reasoning:
                raise ValueError("Duplicate OpenAI request option 'reasoning.effort'")
            reasoning["effort"] = effort
            provider_options["reasoning"] = reasoning
        extra_body = dict(request_options.extra_body or {})
        for key, value in provider_options.items():
            if key in body:
                raise ValueError(f"Duplicate OpenAI request option {key!r}")
            if key in extra_body:
                raise ValueError(f"Duplicate OpenAI request option {key!r} in provider and extra_body")
            body[key] = value
        duplicates = set(extra_body).intersection(body)
        if duplicates:
            raise ValueError(f"Duplicate OpenAI request option(s) in extra_body: {', '.join(sorted(duplicates))}")
        body.update(extra_body)

        omitted_required = {"model", "input", "stream"}.intersection(self._options.omit)
        if omitted_required:
            raise ValueError(f"ResponsesOptions.omit cannot remove required field(s): {sorted(omitted_required)}")
        for name in sorted(self._options.omit):
            if name in body:
                logger.debug("openai_responses: omitting request field %r", name)
                del body[name]

        transform = self._options.request_transform
        if transform is not None:
            transformed = transform(body)
            if not isinstance(transformed, dict):
                raise TypeError("ResponsesOptions.request_transform must return a dict")
            if bool(transformed.get("stream")) != wire_stream:
                raise ValueError("ResponsesOptions.request_transform must not change 'stream'")
            body = transformed
        return body

    @staticmethod
    def _sdk_kwargs(
        create: Callable[..., Any], body: dict[str, Any], request_options: RequestOptions
    ) -> dict[str, Any]:
        """Split the wire body into the SDK's keyword arguments and ``extra_body``.

        ``responses.create`` has a fixed signature and rejects a field it does not
        know.  Fields the installed SDK has no parameter for (new API fields, or
        ones a ``request_transform`` added) travel in ``extra_body``, so the body
        that reaches the wire is exactly *body*.
        """
        call: dict[str, Any] = {}
        if request_options.extra_headers:
            call["extra_headers"] = dict(request_options.extra_headers)
        if request_options.extra_query:
            call["extra_query"] = dict(request_options.extra_query)
        if request_options.timeout is not None:
            call["timeout"] = request_options.timeout
        try:
            parameters = inspect.signature(create).parameters
        except (TypeError, ValueError):
            parameters = None
        if parameters is None or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return {**body, **call}
        known = {key: value for key, value in body.items() if key in parameters}
        unknown = {key: value for key, value in body.items() if key not in parameters}
        if unknown:
            known["extra_body"] = unknown
        return {**known, **call}

    # -- complete --------------------------------------------------------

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
        """Send *messages* to the Responses API and return the result.

        :param stream: ``True`` returns an async iterator of
            :class:`~lauren_ai._transport.CompletionChunk`.  ``False`` returns a
            :class:`~lauren_ai._transport.Completion`; with
            ``ResponsesOptions.stream_only`` that completion is assembled from a
            stream, otherwise it comes from one non-streaming request.
        :param thinking: Ignored; included for protocol compatibility.
        :param thinking_budget_tokens: Ignored.
        :raises TransientTransportError: On 429 / 5xx / dropped connections, after retries.
        :raises AuthTransportError: On 401 / 403.
        :raises TransportError: On other provider errors.
        :raises ToolConversationIntegrityError: On malformed tool history.
        """
        from lauren_ai._memory import _validate_tool_history  # noqa: PLC0415

        report = _validate_tool_history(messages)
        if not report.ok:
            issue = report.first_issue
            assert issue is not None
            raise ToolConversationIntegrityError(
                (
                    "OpenAI Responses request blocked by invalid tool history: "
                    f"code={issue.code} expected={issue.expected_count} observed={issue.observed_count}"
                ),
                code=issue.code,
                expected_count=issue.expected_count,
                observed_count=issue.observed_count,
                assistant_index=issue.assistant_index,
                repairable=issue.repairable,
                provider=PROVIDER,
            )

        client = self._get_client()
        effective = (self._config.request_options or RequestOptions()).merged(request_options)
        wire_stream = stream or self._options.stream_only
        body = self._build_body(
            messages=messages,
            model=model,
            system=system,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=stop_sequences,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
            request_options=effective,
            wire_stream=wire_stream,
        )
        kwargs = self._sdk_kwargs(client.responses.create, body, effective)

        if stream:
            return self._stream(client, kwargs, include_raw=effective.include_raw_response)
        max_retries = max(0, self._config.max_retries if effective.max_retries is None else effective.max_retries)
        if wire_stream:
            return await self._retrying(
                lambda: self._assemble(client, kwargs, model=model, include_raw=effective.include_raw_response),
                max_retries,
            )
        return await self._retrying(
            lambda: self._complete_once(client, kwargs, model=model, include_raw=effective.include_raw_response),
            max_retries,
        )

    async def _retrying(self, operation: Callable[[], Awaitable[_T]], max_retries: int) -> _T:
        """Run *operation*, retrying transient failures with exponential back-off."""
        for attempt in range(max_retries + 1):
            try:
                return await operation()
            except Exception as exc:  # noqa: BLE001
                classified = exc if isinstance(exc, TransportError) else self._classify_exception(exc)
                if classified is None:
                    raise
                if isinstance(classified, TransientTransportError) and attempt < max_retries:
                    await asyncio.sleep((2**attempt) * 0.5)
                    continue
                if classified is exc:
                    raise
                raise classified from exc
        raise TransportError("Unexpected retry loop exit", provider=PROVIDER)  # pragma: no cover

    async def _complete_once(self, client: Any, kwargs: dict[str, Any], *, model: str, include_raw: bool) -> Completion:
        """One non-streaming request."""
        response = await client.responses.create(**kwargs)
        return self._response_to_completion(response, model=model, include_raw=include_raw)

    async def _assemble(self, client: Any, kwargs: dict[str, Any], *, model: str, include_raw: bool) -> Completion:
        """One streaming request, read to its end and folded into a :class:`Completion`."""
        translator = _StreamTranslator(include_raw=include_raw)
        stream = await client.responses.create(**kwargs)
        try:
            async for event in stream:
                translator.feed(event)
        finally:
            await _aclose(stream)
        if not translator.completed:
            raise TransientTransportError("The Responses stream ended before response.completed", provider=PROVIDER)
        metadata: dict[str, Any] = {"model": translator.model or model}
        return Completion(
            id=translator.response_id or f"resp_{uuid.uuid4().hex[:16]}",
            model=translator.model or model,
            content=translator.text,
            tool_calls=translator.tool_calls(),
            stop_reason=translator.stop_reason,
            usage=translator.usage or _usage_from(None),
            reasoning_content=translator.reasoning or None,
            provider=PROVIDER,
            request_id=translator.response_id,
            provider_metadata=metadata,
            raw_response=translator.final_response if include_raw else None,
        )

    def _response_to_completion(self, response: Any, *, model: str, include_raw: bool) -> Completion:
        """Convert a non-streaming ``Response`` to a :class:`Completion`."""
        status = _field(response, "status")
        if status == "failed":
            error = _field(response, "error")
            raise _error_for(
                _field(error, "code"),
                _field(error, "message") or "the response failed",
                param=_field(error, "param"),
                response_id=_field(response, "id"),
            )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for item in _output_items(response):
            item_type = _field(item, "type")
            if item_type == "message":
                for part in _field(item, "content", None) or []:
                    text = _field(part, "text") or _field(part, "refusal") or ""
                    if isinstance(text, str):
                        text_parts.append(text)
            elif item_type == "function_call":
                tool_calls.append(
                    ToolCall(
                        tool_use_id=_field(item, "call_id") or _field(item, "id") or f"call_{uuid.uuid4().hex[:16]}",
                        name=_field(item, "name", "") or "",
                        input=_parse_arguments(_field(item, "arguments", "") or ""),
                    )
                )
            elif item_type == "reasoning":
                text = _reasoning_text(item)
                if text:
                    reasoning_parts.append(text)
        details = _field(response, "incomplete_details")
        reason = _field(details, "reason") if details else None
        metadata: dict[str, Any] = {}
        for name in ("model", "service_tier"):
            value = _field(response, name)
            if value is not None:
                metadata[name] = value
        if reason:
            metadata["incomplete_reason"] = reason
        return Completion(
            id=_field(response, "id") or f"resp_{uuid.uuid4().hex[:16]}",
            model=_field(response, "model") or model,
            content="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=_stop_reason_for(status, reason, bool(tool_calls)),
            usage=_usage_from(_field(response, "usage")),
            reasoning_content="\n\n".join(reasoning_parts) or None,
            provider=PROVIDER,
            request_id=_field(response, "id"),
            provider_metadata=metadata,
            raw_response=response if include_raw else None,
        )

    async def _stream(
        self, client: Any, kwargs: dict[str, Any], *, include_raw: bool
    ) -> AsyncIterator[CompletionChunk]:
        """Yield chunks from one streaming request.

        Nothing is retried here: chunks may already have reached the caller.
        """
        translator = _StreamTranslator(include_raw=include_raw)
        try:
            stream = await client.responses.create(**kwargs)
            try:
                async for event in stream:
                    for chunk in translator.feed(event):
                        yield chunk
            finally:
                await _aclose(stream)
            if not translator.completed:
                raise TransientTransportError("The Responses stream ended before response.completed", provider=PROVIDER)
        except TransportError:
            raise
        except Exception as exc:  # noqa: BLE001
            classified = self._classify_exception(exc)
            if classified is not None:
                raise classified from exc
            raise

    # -- the rest of the Transport protocol --------------------------------

    async def embed(
        self,
        inputs: list[str],
        *,
        model: str,
        dimensions: int | None = None,
    ) -> list[Embedding]:
        """Not supported: the Responses API has no embeddings endpoint.

        :raises NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Embeddings are not supported by the OpenAI Responses transport "
            "(provider='openai_responses'). Use a separate LLMConfig.for_openai(...) "
            "config for embeddings."
        )

    async def count_tokens(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> int:
        """Estimate the token count (about four characters per token).

        There is no token-counting call to rely on, so this is a heuristic, like
        :meth:`OpenAITransport.count_tokens`.
        """
        return estimate_message_tokens(messages, system, tools)
