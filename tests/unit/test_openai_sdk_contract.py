"""A per-request ``api_key`` provider driven through the *real* ``openai`` SDK.

``test_api_key_provider.py`` proves Lauren's own logic against a stand-in
module.  It cannot prove what the SDK does with the callable, and that is the
part that differs by release: ``openai`` 1.106.0 is the first whose async client
calls a callable ``api_key`` before each request.  Earlier releases accept the
callable without complaint and send ``str(callable)`` as the bearer token.

Here the installed SDK, whichever line it is, talks to a mock HTTP server and
the assertions are on the ``Authorization`` header that reaches it.  CI runs
this module on each SDK line: ``nox -s tests_openai_sdk``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from lauren_ai import LLMConfig
from lauren_ai._exceptions import AgentConfigError
from lauren_ai._providers import OpenAIClient
from lauren_ai._transport import Message
from lauren_ai._transport._openai import (
    _CALLABLE_API_KEY_MIN_OPENAI,
    OpenAITransport,
    _openai_version,
)

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

SDK_VERSION = _openai_version(openai)
SUPPORTS_PROVIDER = SDK_VERSION is not None and SDK_VERSION >= _CALLABLE_API_KEY_MIN_OPENAI

needs_provider_support = pytest.mark.skipif(
    not SUPPORTS_PROVIDER, reason=f"openai {openai.__version__} has no callable api_key"
)
needs_old_sdk = pytest.mark.skipif(SUPPORTS_PROVIDER, reason=f"openai {openai.__version__} supports a callable api_key")

_COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-x",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


def _sse(*events: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


_STREAM = _sse(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-x",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-x",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
)


class Server:
    """Records the ``Authorization`` header of every request it answers."""

    def __init__(self) -> None:
        self.authorization: list[str | None] = []

    def __call__(self, request: Any) -> Any:
        self.authorization.append(request.headers.get("authorization"))
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, content=_STREAM, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=_COMPLETION)

    def config(self, api_key: Any) -> LLMConfig:
        return LLMConfig.for_openai(
            model="gpt-x",
            api_key=api_key,
            base_url="https://openai.invalid/v1",
            max_retries=0,
            client_options={"http_client": httpx.AsyncClient(transport=httpx.MockTransport(self))},
        )


class Counter:
    def __init__(self) -> None:
        self.calls = 0

    def sync(self) -> str:
        self.calls += 1
        return f"tok-{self.calls}"

    async def asynchronous(self) -> str:
        return self.sync()


_MESSAGES = [Message(role="user", content="hi")]


async def _complete(transport: OpenAITransport, *, stream: bool = False) -> str:
    result = await transport.complete(_MESSAGES, model="gpt-x", stream=stream)
    if not stream:
        return result.content  # type: ignore[union-attr]
    text = ""
    async for chunk in result:  # type: ignore[union-attr]
        text += chunk.delta or ""
    return text


# ---------------------------------------------------------------------------
# Every SDK line: a string key is untouched
# ---------------------------------------------------------------------------


async def test_a_string_key_is_sent_as_before() -> None:
    server = Server()
    transport = OpenAITransport(server.config("sk-static"))

    assert await _complete(transport) == "hello"
    assert await _complete(transport, stream=True) == "hello"
    assert server.authorization == ["Bearer sk-static", "Bearer sk-static"]


# ---------------------------------------------------------------------------
# openai >= 1.106.0: the provider is asked before every request
# ---------------------------------------------------------------------------


@needs_provider_support
@pytest.mark.parametrize("kind", ["asynchronous", "sync"])
async def test_each_request_carries_a_fresh_key(kind: str) -> None:
    server, counter = Server(), Counter()
    transport = OpenAITransport(server.config(getattr(counter, kind)))

    assert await _complete(transport) == "hello"
    assert await _complete(transport) == "hello"

    assert server.authorization == ["Bearer tok-1", "Bearer tok-2"]
    assert counter.calls == 2  # once per request: no caching, no extra calls


@needs_provider_support
async def test_a_streaming_request_carries_a_fresh_key_too() -> None:
    server, counter = Server(), Counter()
    transport = OpenAITransport(server.config(counter.asynchronous))

    assert await _complete(transport, stream=True) == "hello"
    assert await _complete(transport, stream=True) == "hello"

    assert server.authorization == ["Bearer tok-1", "Bearer tok-2"]


@needs_provider_support
async def test_the_native_client_uses_the_provider_as_well() -> None:
    server, counter = Server(), Counter()
    client = OpenAIClient(server.config(counter.asynchronous)).raw

    for _ in range(2):
        await client.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "hi"}])

    assert server.authorization == ["Bearer tok-1", "Bearer tok-2"]


@needs_provider_support
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_a_failing_provider_sends_nothing_and_its_error_is_not_wrapped(stream: bool) -> None:
    class SignInAgain(Exception):
        pass

    calls = 0

    async def provider() -> str:
        nonlocal calls
        calls += 1
        raise SignInAgain("the session expired")

    server = Server()
    transport = OpenAITransport(server.config(provider))

    with pytest.raises(SignInAgain, match="the session expired"):
        await _complete(transport, stream=stream)

    assert server.authorization == []
    assert calls == 1  # not retried behind the caller's back


@needs_provider_support
@pytest.mark.parametrize("bad", [None, 42, ""])
async def test_a_provider_returning_no_usable_key_sends_nothing(bad: object) -> None:
    server = Server()
    transport = OpenAITransport(server.config(lambda: bad))

    with pytest.raises(TypeError, match="must return a non-empty str"):
        await _complete(transport)

    assert server.authorization == []


# ---------------------------------------------------------------------------
# openai < 1.106.0: refused, instead of sending the callable's repr
# ---------------------------------------------------------------------------


@needs_old_sdk
async def test_an_old_sdk_refuses_a_provider_before_any_request() -> None:
    server, counter = Server(), Counter()
    transport = OpenAITransport(server.config(counter.asynchronous))

    with pytest.raises(AgentConfigError) as caught:
        await _complete(transport)

    assert "openai>=1.106.0" in caught.value.message
    assert openai.__version__ in caught.value.message
    assert server.authorization == []
    assert counter.calls == 0


@needs_old_sdk
async def test_an_old_sdk_would_have_sent_the_callable_as_the_token() -> None:
    """Why the refusal exists: without Lauren's guard the SDK sends ``str(callable)``."""
    server, counter = Server(), Counter()
    client = openai.AsyncOpenAI(
        api_key=counter.asynchronous,
        base_url="https://openai.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
    )

    await client.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "hi"}])

    (header,) = server.authorization
    assert header is not None and "Counter.asynchronous" in header
    assert counter.calls == 0
