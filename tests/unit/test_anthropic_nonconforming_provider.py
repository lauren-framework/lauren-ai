"""The Anthropic transport survives Anthropic-compatible providers that omit or null fields.

A proxy that serves another vendor's model over Anthropic's wire format often leaves out a
field Anthropic itself always sends (``usage``, a text or thinking block's initial value).
The SDK's ``messages.stream()`` helper folds every event into a running message snapshot and
raises ``AttributeError``/``TypeError`` on such a stream, ending every turn identically. The
transport reads events directly and never needs that snapshot, so it consumes the raw
stream. These tests drive the real SDK over an in-process HTTP transport (no network).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace as dc_replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from lauren_ai import LLMConfig
from lauren_ai._transport import CompletionChunk
from lauren_ai._transport._anthropic import AnthropicTransport

# The Anthropic SDK is an optional extra: the sessions that do not install it skip this module.
anthropic = pytest.importorskip("anthropic")


def _sse(events: list[tuple[str, dict[str, object]]]) -> bytes:
    return b"".join(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events)


@contextmanager
def _provider(body: bytes) -> Iterator[str]:
    """A local HTTP server that answers every POST with *body* as a server-sent-event stream.

    A real socket, not an SDK-specific HTTP transport: the SDK's HTTP library changed between
    major versions (``httpx`` to ``httpx2``), and this test must hold on either.
    """

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
            self.rfile.read(int(self.headers.get("content-length", "0")))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _transport() -> AnthropicTransport:
    config, _ = LLMConfig.for_testing()
    return AnthropicTransport(dc_replace(config, provider="anthropic"))


async def _chunks(body: bytes) -> list[CompletionChunk]:
    kwargs = {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    with _provider(body) as base_url:
        client = anthropic.AsyncAnthropic(api_key="test-key", base_url=base_url, max_retries=0)
        return [c async for c in _transport()._stream(client, kwargs)]


def _message_start(**extra: object) -> tuple[str, dict[str, object]]:
    message: dict[str, object] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        **extra,
    }
    return ("message_start", {"type": "message_start", "message": message})


def _text_block() -> list[tuple[str, dict[str, object]]]:
    start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}}
    stop: dict[str, object] = {"type": "content_block_stop", "index": 0}
    return [("content_block_start", start), ("content_block_delta", delta), ("content_block_stop", stop)]


def _message_stop() -> list[tuple[str, dict[str, object]]]:
    return [("message_stop", {"type": "message_stop"})]


def _delta(**usage: object) -> tuple[str, dict[str, object]]:
    data: dict[str, object] = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
    }
    if usage:
        data["usage"] = usage
    return ("message_delta", data)


@pytest.mark.asyncio
async def test_a_stream_with_no_usage_anywhere_completes() -> None:
    body = _sse([_message_start(), *_text_block(), _delta(), *_message_stop()])
    chunks = await _chunks(body)
    assert "".join(c.delta or "" for c in chunks) == "hello"
    assert chunks[-1].stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_a_null_output_token_count_becomes_zero_not_none() -> None:
    body = _sse(
        [
            _message_start(usage={"input_tokens": None, "output_tokens": None}),
            *_text_block(),
            _delta(output_tokens=None),
            *_message_stop(),
        ]
    )
    final = (await _chunks(body))[-1]
    assert final.usage is not None
    assert final.usage.output_tokens == 0
    assert isinstance(final.usage.output_tokens, int)


@pytest.mark.asyncio
async def test_a_text_or_thinking_block_that_starts_null_is_survived() -> None:
    start_text = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": None}}
    start_think = {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "thinking", "thinking": None, "signature": None},
    }
    think = {"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "hm"}}
    text = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}
    body = _sse(
        [
            _message_start(),
            ("content_block_start", start_text),
            ("content_block_start", start_think),
            ("content_block_delta", think),
            ("content_block_delta", text),
            _delta(output_tokens=2),
            *_message_stop(),
        ]
    )
    chunks = await _chunks(body)
    assert any(c.thinking_delta == "hm" for c in chunks)
    assert "".join(c.delta or "" for c in chunks) == "ok"


@pytest.mark.asyncio
async def test_a_conforming_stream_still_yields_text_tool_calls_and_usage() -> None:
    tool_start: dict[str, object] = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}},
    }
    tool_delta: dict[str, object] = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"q": "x"}'},
    }
    stop = {"type": "content_block_stop", "index": 0}
    final: tuple[str, dict[str, object]] = (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 7},
        },
    )
    body = _sse(
        [
            _message_start(usage={"input_tokens": 5, "output_tokens": 1}),
            ("content_block_start", tool_start),
            ("content_block_delta", tool_delta),
            ("content_block_stop", stop),
            final,
            *_message_stop(),
        ]
    )
    chunks = await _chunks(body)
    deltas = [c.tool_call_delta for c in chunks if c.tool_call_delta is not None]
    assert deltas[0].name == "search" and deltas[0].tool_use_id == "toolu_1"
    assert deltas[1].input_delta == '{"q": "x"}'
    assert chunks[-1].stop_reason == "tool_use"
    assert chunks[-1].usage is not None and chunks[-1].usage.output_tokens == 7


def test_a_non_streaming_response_with_null_token_counts_reports_zero() -> None:
    usage = SimpleNamespace(
        input_tokens=None,
        output_tokens=None,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )
    response = SimpleNamespace(id="msg_1", model="m", content=[], stop_reason="end_turn", usage=usage)
    completion = _transport()._response_to_completion(response, model="m")
    assert completion.usage.input_tokens == 0
    assert completion.usage.output_tokens == 0
