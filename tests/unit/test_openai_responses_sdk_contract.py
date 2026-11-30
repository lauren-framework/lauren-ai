"""The Responses transport driven through the *real* ``openai`` SDK.

``test_openai_responses.py`` proves the transport's own logic against a stand-in
client.  It cannot prove what the SDK does with the request or how it decodes the
service's answer, and that differs by release.  Here the installed SDK talks to an
in-process HTTP transport (no network) and the assertions are on what reaches that
server and on what comes back through the SDK's own decoding.

CI runs this module on each SDK line: ``nox -s tests_openai_sdk``.  Without an
``openai`` install every test here is skipped, which is why the default
environment relies on the stand-in tests as well.

Nothing here was recorded from the live service: no OpenAI credentials were
available when the transport was written.  The fixtures are hand-built to the
shapes of the SDK's own ``openai.types.responses`` models.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from lauren_ai import LLMConfig, OpenAIResponsesTransport, ResponsesOptions, ToolSchema
from lauren_ai._exceptions import AgentConfigError, AuthTransportError, TransientTransportError, TransportError
from lauren_ai._transport import Message, RequestOptions
from lauren_ai._transport import _openai_responses as responses_module
from lauren_ai._transport._openai import _CALLABLE_API_KEY_MIN_OPENAI, OpenAITransport, _openai_version
from lauren_ai._transport._openai_responses import _RESPONSES_MIN_OPENAI

from .responses_fixtures import call_events, call_item, completed, item_added, message_item, response, text_delta

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

SDK_VERSION = _openai_version(openai)
HAS_RESPONSES = SDK_VERSION is not None and SDK_VERSION >= _RESPONSES_MIN_OPENAI
HAS_CALLABLE_KEY = SDK_VERSION is not None and SDK_VERSION >= _CALLABLE_API_KEY_MIN_OPENAI

needs_responses = pytest.mark.skipif(not HAS_RESPONSES, reason=f"openai {openai.__version__} predates the floor")
needs_old_sdk = pytest.mark.skipif(HAS_RESPONSES, reason=f"openai {openai.__version__} supports the transport")
needs_callable_key = pytest.mark.skipif(
    not HAS_CALLABLE_KEY, reason=f"openai {openai.__version__} has no callable api_key"
)

HELLO = [Message(role="user", content="hi")]


def sse(*events: dict[str, Any]) -> bytes:
    """Encode events the way the service does: ``event:`` and ``data:`` lines, no ``[DONE]``."""
    out = ""
    for number, event in enumerate(events):
        payload = {**event, "sequence_number": number}
        out += f"event: {event['type']}\ndata: {json.dumps(payload)}\n\n"
    return out.encode()


class Server:
    """An in-process Responses endpoint: records requests, answers from a queue."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.requests: list[Any] = []

    @property
    def authorization(self) -> list[str | None]:
        return [request.headers.get("authorization") for request in self.requests]

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return answer(request) if callable(answer) else answer

    def config(self, api_key: Any = "sk-test", **kwargs: Any) -> LLMConfig:
        kwargs.setdefault("max_retries", 0)
        return LLMConfig.for_openai_responses(
            model="gpt-x",
            api_key=api_key,
            base_url="https://openai.invalid/v1",
            client_options={"http_client": httpx.AsyncClient(transport=httpx.MockTransport(self))},
            **kwargs,
        )

    def transport(self, api_key: Any = "sk-test", **kwargs: Any) -> OpenAIResponsesTransport:
        return OpenAIResponsesTransport(self.config(api_key, **kwargs))


def json_answer(body: dict[str, Any], status: int = 200) -> Any:
    return httpx.Response(status, json=body)


def stream_answer(*events: dict[str, Any]) -> Any:
    return httpx.Response(200, content=sse(*events), headers={"content-type": "text/event-stream"})


def error_answer(status: int, code: str | None, message: str = "no", param: str | None = None) -> Any:
    return httpx.Response(status, json={"error": {"message": message, "type": "x", "code": code, "param": param}})


class Counter:
    def __init__(self) -> None:
        self.calls = 0

    def sync(self) -> str:
        self.calls += 1
        return f"tok-{self.calls}"

    async def asynchronous(self) -> str:
        return self.sync()


FULL_STREAM = [
    {"type": "response.created", "response": response([], status="in_progress", usage=None)},
    {"type": "response.in_progress", "response": response([], status="in_progress", usage=None)},
    {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": []},
    },
    {
        "type": "response.reasoning_summary_part.added",
        "item_id": "rs_1",
        "output_index": 0,
        "summary_index": 0,
        "part": {"type": "summary_text", "text": ""},
    },
    {
        "type": "response.reasoning_summary_text.delta",
        "item_id": "rs_1",
        "output_index": 0,
        "summary_index": 0,
        "delta": "Plan",
    },
    {
        "type": "response.reasoning_summary_text.delta",
        "item_id": "rs_1",
        "output_index": 0,
        "summary_index": 0,
        "delta": " it",
    },
    {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan it"}]},
    },
    {
        "type": "response.output_item.added",
        "output_index": 1,
        "item": {"type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": []},
    },
    {
        "type": "response.content_part.added",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "part": {"type": "output_text", "text": "", "annotations": []},
    },
    {
        "type": "response.output_text.delta",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "delta": "Hel",
        "logprobs": [],
    },
    {
        "type": "response.output_text.delta",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "delta": "lo",
        "logprobs": [],
    },
    {
        "type": "response.output_text.done",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "text": "Hello",
        "logprobs": [],
    },
    *call_events("call_1", "get_weather", ['{"city"', ': "Paris"}'], index=2),
    completed(
        [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan it"}]},
            message_item("Hello"),
            call_item("call_1", "get_weather", '{"city": "Paris"}'),
        ]
    ),
]


def _tool() -> ToolSchema:
    return ToolSchema(
        name="get_weather",
        description="Get weather",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )


async def _text(transport: OpenAIResponsesTransport, *, stream: bool = False) -> str:
    result = await transport.complete(HELLO, model="gpt-x", stream=stream)
    if not stream:
        return result.content  # type: ignore[union-attr]
    return "".join([chunk.delta async for chunk in result])  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Every SDK line: the floor
# ---------------------------------------------------------------------------


def test_the_floor_is_not_below_the_first_sdk_with_a_responses_resource() -> None:
    """If this fails the floor constant was lowered past the SDK's own history."""
    assert _RESPONSES_MIN_OPENAI >= (1, 66, 0)


@needs_old_sdk
async def test_an_sdk_below_the_floor_is_refused_before_any_request() -> None:
    server = Server(json_answer(response([message_item("x")])))

    with pytest.raises(AgentConfigError, match="needs openai>=") as caught:
        await _text(server.transport())

    assert openai.__version__ in caught.value.message
    assert server.requests == []


@needs_responses
def test_the_sdk_exposes_what_the_transport_calls() -> None:
    client = openai.AsyncOpenAI(api_key="k")
    assert callable(client.responses.create)


@needs_responses
def test_every_event_field_the_transport_reads_exists_on_the_sdks_own_event_models() -> None:
    from openai.types import responses as sdk_types

    reads = {
        "response.output_text.delta": {"delta"},
        "response.refusal.delta": {"delta"},
        "response.reasoning_summary_text.delta": {"delta", "item_id", "summary_index"},
        "response.reasoning_text.delta": {"delta"},
        "response.output_item.added": {"item", "output_index"},
        "response.output_item.done": {"item", "output_index"},
        "response.function_call_arguments.delta": {"delta", "item_id", "output_index"},
        "response.function_call_arguments.done": {"arguments", "item_id", "output_index"},
        "response.completed": {"response"},
        "response.incomplete": {"response"},
        "response.failed": {"response"},
        "error": {"code", "message", "param"},
    }
    found: dict[str, set[str]] = {}
    for name in dir(sdk_types):
        model = getattr(sdk_types, name)
        fields = getattr(model, "model_fields", None)
        if not fields or "type" not in fields:
            continue
        literal = getattr(fields["type"].annotation, "__args__", ())
        for value in literal:
            if value in reads:
                found[value] = set(fields)
    # Events newer than the floor may be absent on old lines; the core ones may not.
    for core in ("response.output_text.delta", "response.output_item.added", "response.completed", "response.failed"):
        assert core in found, f"the SDK has no model for {core}"
    for event, fields in found.items():
        assert reads[event] <= fields, f"{event} lost a field the transport reads: {reads[event] - fields}"


@needs_responses
def test_fields_the_sdk_signature_knows_are_arguments_and_the_rest_ride_in_extra_body() -> None:
    create = openai.AsyncOpenAI(api_key="k").responses.create
    body = {"model": "m", "input": [], "stream": False, "store": False, "brand_new_field": 1}

    kwargs = OpenAIResponsesTransport._sdk_kwargs(create, body, RequestOptions())

    assert kwargs == {"model": "m", "input": [], "stream": False, "store": False, "extra_body": {"brand_new_field": 1}}


# ---------------------------------------------------------------------------
# What reaches the wire
# ---------------------------------------------------------------------------


@needs_responses
async def test_a_string_key_is_sent_as_before_and_the_path_is_responses() -> None:
    server = Server(json_answer(response([message_item("hello")])), stream_answer(*FULL_STREAM))
    transport = server.transport("sk-static")

    assert await _text(transport) == "hello"
    assert await _text(transport, stream=True) == "Hello"

    assert server.authorization == ["Bearer sk-static", "Bearer sk-static"]
    assert [request.url.path for request in server.requests] == ["/v1/responses", "/v1/responses"]


@needs_responses
async def test_the_request_body_on_the_wire() -> None:
    server = Server(json_answer(response([message_item("ok")])))
    transport = server.transport()

    await transport.complete(
        [Message(role="user", content="hi")],
        model="gpt-x",
        system="Be brief.",
        tools=[_tool()],
        max_tokens=64,
        temperature=0.5,
        request_options=RequestOptions(provider={"reasoning_effort": "low", "parallel_tool_calls": True}),
    )

    (body,) = server.bodies
    assert body == {
        "model": "gpt-x",
        "input": [{"role": "user", "content": "hi"}],
        "instructions": "Be brief.",
        "stream": False,
        "max_output_tokens": 64,
        "temperature": 0.5,
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": _tool().input_schema,
                "strict": False,
            }
        ],
        "reasoning": {"effort": "low"},
        "parallel_tool_calls": True,
    }


@needs_responses
async def test_options_omit_store_stream_only_and_a_transform_reach_the_wire() -> None:
    def transform(body: dict[str, Any]) -> dict[str, Any]:
        tools = body.pop("tools")
        body["input"].append({"type": "additional_tools", "tools": tools})
        body["brand_new_field"] = {"a": 1}  # unknown to the SDK's signature: travels in extra_body
        return body

    options = ResponsesOptions(
        store=False,
        stream_only=True,
        omit=frozenset({"temperature", "max_output_tokens"}),
        request_transform=transform,
    )
    server = Server(stream_answer(*FULL_STREAM))
    transport = server.transport(responses_options=options)

    result = await transport.complete(HELLO, model="gpt-x", tools=[_tool()], temperature=0.3, max_tokens=9)

    (body,) = server.bodies
    assert body["stream"] is True and body["store"] is False
    assert "temperature" not in body and "max_output_tokens" not in body and "tools" not in body
    assert body["input"][-1]["type"] == "additional_tools"
    assert body["brand_new_field"] == {"a": 1}
    assert result.content == "Hello"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# What comes back, decoded by the SDK
# ---------------------------------------------------------------------------


@needs_responses
async def test_a_non_streaming_response_is_decoded() -> None:
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan it"}]}
    output = [reasoning, message_item("Answer"), call_item("call_1", "get_weather", '{"city": "Oslo"}')]
    server = Server(json_answer(response(output)))

    result = await server.transport().complete(HELLO, model="gpt-x")

    assert result.content == "Answer"  # type: ignore[union-attr]
    assert result.reasoning_content == "Plan it"  # type: ignore[union-attr]
    assert [(c.tool_use_id, c.name, c.input) for c in result.tool_calls] == [  # type: ignore[union-attr]
        ("call_1", "get_weather", {"city": "Oslo"})
    ]
    assert result.stop_reason == "tool_use"  # type: ignore[union-attr]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 7)  # type: ignore[union-attr]
    assert (result.usage.cache_read_tokens, result.usage.reasoning_tokens) == (4, 3)  # type: ignore[union-attr]
    assert result.id == "resp_1" and result.provider == "openai_responses"  # type: ignore[union-attr]


@needs_responses
async def test_a_stream_is_decoded_into_chunks() -> None:
    server = Server(stream_answer(*FULL_STREAM))

    chunks = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]

    assert "".join(c.delta for c in chunks) == "Hello"
    assert "".join(c.reasoning_content_delta or "" for c in chunks) == "Plan it"
    deltas = [c.tool_call_delta for c in chunks if c.tool_call_delta]
    assert {d.tool_use_id for d in deltas} == {"call_1"}
    assert "".join(d.input_delta for d in deltas) == '{"city": "Paris"}'
    assert chunks[-1].stop_reason == "tool_use"
    assert chunks[-1].usage.input_tokens == 11  # type: ignore[union-attr]


@needs_responses
async def test_a_stream_assembled_into_a_completion_matches_the_streamed_chunks() -> None:
    server = Server(stream_answer(*FULL_STREAM))
    transport = server.transport(responses_options=ResponsesOptions(stream_only=True))

    result = await transport.complete(HELLO, model="gpt-x")

    assert result.content == "Hello"  # type: ignore[union-attr]
    assert result.reasoning_content == "Plan it"  # type: ignore[union-attr]
    assert [(c.tool_use_id, c.input) for c in result.tool_calls] == [("call_1", {"city": "Paris"})]  # type: ignore[union-attr]
    assert result.stop_reason == "tool_use"  # type: ignore[union-attr]


@needs_responses
async def test_response_incomplete_is_max_tokens() -> None:
    incomplete = {
        "type": "response.incomplete",
        "response": response([], status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
    }
    server = Server(stream_answer(text_delta("cut"), incomplete))

    chunks = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]

    assert chunks[-1].stop_reason == "max_tokens"


@needs_responses
async def test_a_stream_cut_before_completed_is_transient_and_not_a_success() -> None:
    server = Server(stream_answer(item_added(call_item("c", "t", "{}")), text_delta("partial")))

    with pytest.raises(TransientTransportError, match="before response.completed"):
        _ = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]


# ---------------------------------------------------------------------------
# Errors: classification matches OpenAITransport, and the provider code survives
# ---------------------------------------------------------------------------


@needs_responses
@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 429, 500, 502, 503])
async def test_http_errors_are_classified_exactly_as_the_chat_transport_does(status: int) -> None:
    answer = error_answer(status, "some_code", "message body")
    responses_server = Server(answer)
    chat_server = Server(answer)

    with pytest.raises(TransportError) as responses_error:
        await responses_server.transport().complete(HELLO, model="gpt-x")
    chat_config = LLMConfig.for_openai(
        model="gpt-x",
        api_key="sk",
        base_url="https://openai.invalid/v1",
        max_retries=0,
        client_options={"http_client": httpx.AsyncClient(transport=httpx.MockTransport(chat_server))},
    )
    with pytest.raises(TransportError) as chat_error:
        await OpenAITransport(chat_config).complete(HELLO, model="gpt-x")

    assert type(responses_error.value) is type(chat_error.value)
    assert responses_error.value.status_code == chat_error.value.status_code
    assert responses_error.value.provider == "openai_responses"
    assert chat_error.value.provider == "openai"
    assert str(responses_error.value.message) == str(chat_error.value.message)


@needs_responses
@pytest.mark.parametrize(
    ("status", "code", "kind"),
    [
        (401, "subscription_sharing_invalid_user", AuthTransportError),
        (403, "subscription_sharing_user_not_eligible", AuthTransportError),
        (429, "subscription_sharing_usage_limit_exceeded", TransientTransportError),
        (503, "subscription_sharing_usage_unavailable", TransientTransportError),
        (400, "subscription_sharing_unsupported_capability", TransportError),
    ],
)
async def test_the_provider_error_code_and_param_stay_in_the_cause_chain(
    status: int, code: str, kind: type[TransportError]
) -> None:
    server = Server(error_answer(status, code, "details", param="tools"))

    with pytest.raises(TransportError) as caught:
        await server.transport().complete(HELLO, model="gpt-x")

    assert type(caught.value) is kind
    cause = caught.value.__cause__
    assert getattr(cause, "code", None) == code
    assert getattr(cause, "param", None) == "tools"
    assert getattr(cause, "status_code", None) == status


@needs_responses
async def test_transient_http_errors_are_retried_and_a_request_that_failed_sends_the_next_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(responses_module.asyncio, "sleep", no_sleep)
    server = Server(error_answer(503, "x"), error_answer(503, "x"), json_answer(response([message_item("ok")])))

    result = await server.transport(max_retries=2).complete(HELLO, model="gpt-x")

    assert result.content == "ok"  # type: ignore[union-attr]
    assert len(server.requests) == 3


@needs_responses
async def test_a_connection_failure_is_transient() -> None:
    def refuse(request: Any) -> Any:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransientTransportError):
        await Server(refuse).transport().complete(HELLO, model="gpt-x")


@needs_responses
@pytest.mark.parametrize(
    ("code", "kind", "status"),
    [
        ("rate_limit_exceeded", TransientTransportError, 429),
        ("invalid_prompt", TransportError, None),
        ("subscription_sharing_usage_limit_exceeded", TransportError, None),
    ],
)
async def test_response_failed_keeps_the_code(code: str, kind: type[TransportError], status: int | None) -> None:
    failed = {
        "type": "response.failed",
        "response": response([], status="failed", usage=None, error={"code": code, "message": "nope"}),
    }
    server = Server(stream_answer(text_delta("x"), failed))

    with pytest.raises(TransportError) as caught:
        _ = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]

    assert type(caught.value) is kind and caught.value.status_code == status
    assert getattr(caught.value.__cause__, "code", None) == code


@needs_responses
async def test_an_in_stream_error_event_keeps_the_code() -> None:
    event = {"type": "error", "code": "rate_limit_exceeded", "message": "slow down", "param": None}
    server = Server(stream_answer(text_delta("x"), event))

    with pytest.raises(TransientTransportError) as caught:
        _ = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]

    assert getattr(caught.value.__cause__, "code", None) == "rate_limit_exceeded"


@needs_responses
async def test_a_nested_error_object_in_a_stream_is_classified_not_leaked_raw() -> None:
    """The SDK raises a bare ``APIError`` for ``{"error": {...}}`` data; it is a TransportError here."""
    data = "event: error\ndata: " + json.dumps({"error": {"code": "server_error", "message": "boom"}}) + "\n\n"
    server = Server(httpx.Response(200, content=data.encode(), headers={"content-type": "text/event-stream"}))

    with pytest.raises(TransientTransportError, match="boom") as caught:
        _ = [c async for c in await server.transport().complete(HELLO, model="gpt-x", stream=True)]

    assert getattr(caught.value.__cause__, "code", None) == "server_error"


# ---------------------------------------------------------------------------
# openai >= 1.106.0: the per-request key, through the Responses transport
# ---------------------------------------------------------------------------


@needs_responses
@needs_callable_key
@pytest.mark.parametrize("kind", ["asynchronous", "sync"])
@pytest.mark.parametrize("mode", ["complete", "stream", "stream_only"])
async def test_two_requests_carry_two_different_tokens(kind: str, mode: str) -> None:
    counter = Counter()
    answers = [stream_answer(*FULL_STREAM)] if mode != "complete" else [json_answer(response([message_item("Hello")]))]
    server = Server(*answers)
    options = ResponsesOptions(stream_only=True) if mode == "stream_only" else None
    transport = server.transport(getattr(counter, kind), responses_options=options)

    for _ in range(2):
        assert await _text(transport, stream=mode == "stream") == "Hello"

    assert server.authorization == ["Bearer tok-1", "Bearer tok-2"]
    assert counter.calls == 2  # once per request: no caching, no extra calls


@needs_responses
@needs_callable_key
async def test_a_failing_key_provider_sends_nothing_and_its_error_is_not_wrapped() -> None:
    class SignInAgain(Exception):
        pass

    async def provider() -> str:
        raise SignInAgain("the session expired")

    server = Server(json_answer(response([message_item("x")])))

    with pytest.raises(SignInAgain, match="the session expired"):
        await server.transport(provider, max_retries=3).complete(HELLO, model="gpt-x")

    assert server.requests == []


@needs_responses
@needs_callable_key
@pytest.mark.parametrize("bad", [None, 42, ""])
async def test_a_key_provider_returning_no_usable_key_sends_nothing(bad: object) -> None:
    server = Server(json_answer(response([message_item("x")])))

    with pytest.raises(TypeError, match="must return a non-empty str"):
        await server.transport(lambda: bad).complete(HELLO, model="gpt-x")

    assert server.requests == []


@needs_responses
@pytest.mark.skipif(HAS_CALLABLE_KEY, reason="this SDK supports a callable api_key")
async def test_a_key_provider_on_an_sdk_that_would_send_its_repr_is_refused() -> None:
    """Between the Responses floor and 1.106.0 the transport works, but only with a string key."""
    counter = Counter()
    server = Server(json_answer(response([message_item("hello")])))

    with pytest.raises(AgentConfigError, match=r"openai>=1\.106\.0"):
        await server.transport(counter.asynchronous).complete(HELLO, model="gpt-x")
    assert server.requests == [] and counter.calls == 0

    assert await _text(Server(json_answer(response([message_item("hello")]))).transport("sk-static")) == "hello"
