"""The OpenAI Responses transport, driven through a stand-in client.

No provider SDK is installed in the default environment and no network is used:
``client.responses.create`` is replaced by a recording fake that returns Response
objects and event streams shaped like the ones the API sends (the field names are
the ones in the SDK's own ``openai.types.responses`` models; the real SDK is
checked against the same shapes in ``test_openai_responses_sdk_contract.py``).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

import lauren_ai
from lauren_ai import (
    LLMConfig,
    LLMModule,
    Message,
    OpenAIResponsesTransport,
    RequestOptions,
    ResponsesOptions,
    ToolSchema,
)
from lauren_ai._exceptions import (
    AgentConfigError,
    AuthTransportError,
    ToolConversationIntegrityError,
    TransientTransportError,
    TransportError,
)
from lauren_ai._module import _build_transport
from lauren_ai._transport import ContentBlock, ToolChoice
from lauren_ai._transport import _openai_responses as responses_module
from lauren_ai._transport._multimodal import AudioContent, ImageContent, UnsupportedContentError
from lauren_ai._transport._openai_responses import ResponsesStreamError

from .responses_fixtures import (
    args_delta,
    call_events,
    call_item,
    completed,
    item_added,
    message_item,
    response,
    text_delta,
)

# ---------------------------------------------------------------------------
# Stand-ins and wire-shaped fixtures
# ---------------------------------------------------------------------------


class FakeStream:
    """An async event stream that records whether it was closed."""

    def __init__(self, events: list[Any]) -> None:
        self._events = events
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for event in self._events:
            if isinstance(event, BaseException):
                raise event
            yield event

    async def close(self) -> None:
        self.closed = True


class FakeResponses:
    """Records every ``create`` call and answers from a script of responses."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.streams: list[FakeStream] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if kwargs.get("stream"):
            stream = FakeStream(item)
            self.streams.append(stream)
            return stream
        return item


class FakeClient:
    def __init__(self, *script: Any) -> None:
        self.responses = FakeResponses(*script)


def make_transport(*script: Any, **config: Any) -> tuple[OpenAIResponsesTransport, FakeResponses]:
    client = FakeClient(*script)
    config.setdefault("max_retries", 0)
    transport = OpenAIResponsesTransport(
        LLMConfig.for_openai_responses(model="gpt-x", api_key="sk-test", **config), client=client
    )
    return transport, client.responses


async def drain(result: Any) -> list[Any]:
    return [chunk async for chunk in result]


HELLO = [Message(role="user", content="hi")]


def tool_use(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    """A tool_use block as ShortTermMemory stores it (the runtime's message shape)."""
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def tool_result(call_id: str, content: Any) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


# ---------------------------------------------------------------------------
# LLMConfig, ResponsesOptions, registration
# ---------------------------------------------------------------------------


def test_the_public_names_are_exported() -> None:
    assert lauren_ai.OpenAIResponsesTransport is OpenAIResponsesTransport
    assert lauren_ai.ResponsesOptions is ResponsesOptions
    assert "OpenAIResponsesTransport" in lauren_ai.__all__
    assert "ResponsesOptions" in lauren_ai.__all__


def test_the_provider_is_accepted_and_the_factory_sets_it() -> None:
    assert LLMConfig(provider="openai_responses", model="m").provider == "openai_responses"
    config = LLMConfig.for_openai_responses("gpt-x", api_key="sk-1")
    assert (config.provider, config.model, config.api_key) == ("openai_responses", "gpt-x", "sk-1")


def test_the_factory_reads_the_environment_when_no_key_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert LLMConfig.for_openai_responses().api_key == "sk-env"


async def test_a_key_provider_is_accepted_for_this_provider_and_never_called_by_the_config() -> None:
    calls: list[int] = []

    async def provider() -> str:
        calls.append(1)
        return "tok"

    config = LLMConfig.for_openai_responses(api_key=provider)
    assert config.api_key is provider
    assert calls == []


@pytest.mark.parametrize("provider", ["anthropic", "ollama", "litellm"])
def test_other_providers_still_reject_a_callable_key(provider: str) -> None:
    with pytest.raises(ValueError, match="callable only for provider='openai' or provider='openai_responses'"):
        LLMConfig(provider=provider, model="m", api_key=lambda: "x")  # type: ignore[arg-type]


def test_responses_options_belong_to_this_provider_only() -> None:
    with pytest.raises(ValueError, match="only to provider='openai_responses'"):
        LLMConfig(provider="openai", model="m", responses_options=ResponsesOptions())
    with pytest.raises(TypeError, match="ResponsesOptions instance"):
        LLMConfig(provider="openai_responses", model="m", responses_options={"store": False})  # type: ignore[arg-type]


def test_responses_options_validate_and_freeze() -> None:
    options = ResponsesOptions(omit={"temperature", "top_p"})  # type: ignore[arg-type]
    assert options.omit == frozenset({"temperature", "top_p"})
    assert (options.store, options.stream_only, options.request_transform) == (None, False, None)
    for bad in (
        lambda: ResponsesOptions(omit="temperature"),  # type: ignore[arg-type]
        lambda: ResponsesOptions(omit={""}),
        lambda: ResponsesOptions(omit={1}),  # type: ignore[arg-type]
        lambda: ResponsesOptions(store="no"),  # type: ignore[arg-type]
        lambda: ResponsesOptions(stream_only=1),  # type: ignore[arg-type]
        lambda: ResponsesOptions(request_transform=5),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError):
            bad()


def test_build_transport_returns_the_responses_transport() -> None:
    config = LLMConfig.for_openai_responses(api_key="sk")
    assert isinstance(_build_transport(config), OpenAIResponsesTransport)


def test_build_transport_passes_a_supplied_client_through() -> None:
    client = FakeClient()
    transport = _build_transport(LLMConfig.for_openai_responses(api_key="sk"), client_override=client)
    assert transport.get_client() is client


async def test_llm_module_reports_responses_capabilities() -> None:
    module = LLMModule.for_root(LLMConfig.for_openai_responses(api_key="sk"))
    caps = await module.llm_service_instance.capabilities()
    assert caps.provider == "openai_responses"
    assert caps.supports_responses and caps.supports_tools and caps.supports_streaming
    assert not caps.supports_embeddings and not caps.supports_realtime


def test_llm_module_registers_the_native_openai_services_without_realtime() -> None:
    module = LLMModule.for_root(LLMConfig.for_openai_responses(api_key="sk"))
    assert set(module.native_services) == {"OpenAIClient", "OpenAIResponsesService"}
    assert isinstance(module.transport_instance, OpenAIResponsesTransport)


# ---------------------------------------------------------------------------
# Request mapping
# ---------------------------------------------------------------------------


async def test_a_plain_turn_maps_system_to_instructions_and_never_to_a_system_item() -> None:
    transport, responses = make_transport(response([message_item("hello")]))

    result = await transport.complete(HELLO, model="gpt-x", system="Be brief.")

    (body,) = responses.calls
    assert body["model"] == "gpt-x"
    assert body["instructions"] == "Be brief."
    assert body["input"] == [{"role": "user", "content": "hi"}]
    assert body["stream"] is False
    assert all(item.get("role") != "system" for item in body["input"])
    assert result.content == "hello"  # type: ignore[union-attr]


async def test_system_and_developer_messages_in_history_fold_into_instructions() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    history = [
        {"role": "system", "content": "From history."},
        {"role": "developer", "content": [{"type": "text", "text": "Also this."}]},
        {"role": "user", "content": "hi"},
    ]

    await transport.complete(history, model="gpt-x", system="Primary.")  # type: ignore[arg-type]

    (body,) = responses.calls
    assert body["instructions"] == "Primary.\n\nFrom history.\n\nAlso this."
    assert body["input"] == [{"role": "user", "content": "hi"}]


async def test_no_instructions_field_without_a_system_prompt() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    await transport.complete(HELLO, model="gpt-x")
    assert "instructions" not in responses.calls[0]


async def test_tool_history_round_trips_as_function_call_items_matched_by_call_id() -> None:
    transport, responses = make_transport(response([message_item("done")]))
    history: list[Any] = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                tool_use("call_1", "get_weather", city="Paris"),
                tool_use("call_2", "get_time"),
            ],
        },
        {
            "role": "user",
            "content": [tool_result("call_1", "18C"), tool_result("call_2", [{"type": "text", "text": "noon"}])],
        },
    ]

    await transport.complete(history, model="gpt-x")

    assert responses.calls[0]["input"] == [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "Checking."},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call", "call_id": "call_2", "name": "get_time", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "18C"},
        {"type": "function_call_output", "call_id": "call_2", "output": "noon"},
    ]


async def test_stored_dict_messages_and_tool_role_messages_are_understood() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    history: list[Any] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "t", "input": {"a": 1}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]

    await transport.complete(history, model="gpt-x")

    assert responses.calls[0]["input"][1:] == [
        {"type": "function_call", "call_id": "c1", "name": "t", "arguments": '{"a": 1}'},
        {"type": "function_call_output", "call_id": "c1", "output": "result"},
    ]


async def test_tool_results_come_before_the_text_of_the_same_user_message() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    history: list[Any] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [tool_use("c1", "t")]},
        {"role": "user", "content": [{"type": "text", "text": "also this"}, tool_result("c1", "r")]},
    ]

    await transport.complete(history, model="gpt-x")

    assert responses.calls[0]["input"][-2:] == [
        {"type": "function_call_output", "call_id": "c1", "output": "r"},
        {"role": "user", "content": "also this"},
    ]


async def test_a_reasoning_content_field_on_history_is_not_replayed() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    history: list[Any] = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "secret summary"},
        {"role": "user", "content": "q2"},
    ]

    await transport.complete(history, model="gpt-x")

    assert "secret summary" not in json.dumps(responses.calls[0])


@pytest.mark.parametrize("field", ["tool_call", "tool_result"])
async def test_a_tool_item_without_an_id_is_refused_before_any_request(field: str) -> None:
    transport, responses = make_transport()
    if field == "tool_call":
        history: list[Any] = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [tool_use("", "t")]},
        ]
    else:
        history = [{"role": "user", "content": [tool_result("", "x")]}]

    with pytest.raises(ToolConversationIntegrityError) as info:
        await transport.complete(history, model="gpt-x")

    assert info.value.code in ("empty_call_id", "empty_result_id", "orphan_result")
    assert responses.calls == []


@pytest.mark.parametrize("field", ["tool_call", "tool_result"])
def test_the_converter_itself_refuses_a_tool_item_without_an_id(field: str) -> None:
    """Defence in depth: the converter checks even when history validation is bypassed."""
    if field == "tool_call":
        message: Any = {"role": "assistant", "content": [tool_use("", "t")]}
    else:
        message = {"role": "user", "content": [tool_result("", "x")]}
    with pytest.raises(ToolConversationIntegrityError) as info:
        responses_module._message_to_items(message)
    assert info.value.provider == "openai_responses"
    with pytest.raises(ToolConversationIntegrityError, match="tool result without an ID"):
        responses_module._message_to_items({"role": "tool", "content": "x"})


async def test_orphaned_tool_history_is_blocked_before_any_request() -> None:
    transport, responses = make_transport()
    history: list[Any] = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [tool_use("c1", "t")]},
        {"role": "user", "content": "no result for c1"},
    ]

    with pytest.raises(ToolConversationIntegrityError, match="invalid tool history") as info:
        await transport.complete(history, model="gpt-x")

    assert info.value.provider == "openai_responses"
    assert responses.calls == []


async def test_images_become_input_image_parts_and_audio_is_refused() -> None:
    transport, responses = make_transport(response([message_item("ok")]), response([message_item("ok")]))
    image = ImageContent.from_url("https://example.invalid/cat.png")

    await transport.complete([Message.from_multimodal("user", ["look", image])], model="gpt-x")

    assert responses.calls[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "https://example.invalid/cat.png"},
            ],
        }
    ]
    audio = AudioContent(b"\x00", "audio/wav")
    with pytest.raises(UnsupportedContentError, match="audio"):
        await transport.complete([Message.from_multimodal("user", [audio])], model="gpt-x")


async def test_a_base64_image_block_becomes_a_data_url() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    block = ContentBlock(type="image", source={"type": "base64", "media_type": "image/png", "data": "AAAA"})

    await transport.complete([Message.user([block])], model="gpt-x")

    part = responses.calls[0]["input"][0]["content"][0]
    assert part == {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}


def _tool(name: str = "get_weather") -> ToolSchema:
    return ToolSchema(
        name=name,
        description="Get weather",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )


async def test_tools_are_flat_non_strict_function_entries() -> None:
    transport, responses = make_transport(response([message_item("ok")]))

    await transport.complete(HELLO, model="gpt-x", tools=[_tool()], tool_choice=ToolChoice.auto())

    (body,) = responses.calls
    assert body["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": _tool().input_schema,
            "strict": False,
        }
    ]
    assert "function" not in body["tools"][0]
    assert body["tool_choice"] == "auto"


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        (ToolChoice.auto(), "auto"),
        (ToolChoice.required(), "required"),
        (ToolChoice.specific("get_weather"), {"type": "function", "name": "get_weather"}),
    ],
)
async def test_tool_choice_mapping(choice: ToolChoice, expected: Any) -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    await transport.complete(HELLO, model="gpt-x", tools=[_tool()], tool_choice=choice)
    assert responses.calls[0]["tool_choice"] == expected


async def test_tool_choice_without_tools_is_not_sent() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    await transport.complete(HELLO, model="gpt-x", tool_choice=ToolChoice.required())
    assert "tool_choice" not in responses.calls[0] and "tools" not in responses.calls[0]


async def test_a_non_function_tool_keeps_its_provider_options() -> None:
    hosted = ToolSchema(
        name="",
        description="",
        input_schema={},
        kind="hosted",
        provider_options={"type": "web_search"},
    )
    transport, responses = make_transport(response([message_item("ok")]))

    await transport.complete(HELLO, model="gpt-x", tools=[hosted])

    assert responses.calls[0]["tools"] == [{"type": "web_search"}]


async def test_sampling_and_limits() -> None:
    transport, responses = make_transport(response([message_item("ok")]), response([message_item("ok")]))

    await transport.complete(HELLO, model="gpt-x", max_tokens=100, temperature=0.2, top_p=0.9)
    await transport.complete(HELLO, model="gpt-x", max_tokens=100, max_completion_tokens=50)

    first, second = responses.calls
    assert (first["max_output_tokens"], first["temperature"], first["top_p"]) == (100, 0.2, 0.9)
    assert second["max_output_tokens"] == 50  # max_completion_tokens wins
    assert "temperature" not in second  # 1.0 is the API default and is not sent
    assert "max_tokens" not in first and "stop" not in first


@pytest.mark.parametrize("model", ["o3-mini", "o1", "o4-mini", "gpt-5", "gpt-5-codex"])
async def test_reasoning_models_never_get_a_temperature(model: str) -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    await transport.complete(HELLO, model=model, temperature=0.3)
    assert "temperature" not in responses.calls[0]


async def test_stop_sequences_are_not_sent_and_warn_once(caplog: pytest.LogCaptureFixture) -> None:
    transport, responses = make_transport(response([message_item("ok")]), response([message_item("ok")]))

    with caplog.at_level("WARNING", logger=responses_module.logger.name):
        await transport.complete(HELLO, model="gpt-x", stop_sequences=["END"])
        await transport.complete(HELLO, model="gpt-x", stop_sequences=["END"])

    assert all("stop" not in call for call in responses.calls)
    assert [r.getMessage() for r in caplog.records if "stop sequences" in r.getMessage()].__len__() == 1


async def test_reasoning_effort_from_the_constructor_and_from_provider_options() -> None:
    client = FakeClient(response([message_item("ok")]), response([message_item("ok")]))
    config = LLMConfig.for_openai_responses(model="gpt-x", api_key="sk")
    transport = OpenAIResponsesTransport(config, client=client, reasoning_effort="low")
    await transport.complete(HELLO, model="gpt-x")
    assert client.responses.calls[0]["reasoning"] == {"effort": "low"}

    transport, responses = make_transport(response([message_item("ok")]))
    options = RequestOptions(provider={"reasoning_effort": "high", "reasoning": {"summary": "auto"}})
    await transport.complete(HELLO, model="gpt-x", request_options=options)
    assert responses.calls[0]["reasoning"] == {"summary": "auto", "effort": "high"}
    assert "reasoning_effort" not in responses.calls[0]


async def test_duplicate_effort_settings_are_rejected() -> None:
    client = FakeClient()
    transport = OpenAIResponsesTransport(
        LLMConfig.for_openai_responses(api_key="sk"), client=client, reasoning_effort="low"
    )
    with pytest.raises(ValueError, match="reasoning_effort"):
        await transport.complete(
            HELLO, model="gpt-x", request_options=RequestOptions(provider={"reasoning_effort": "high"})
        )
    transport, _ = make_transport()
    with pytest.raises(ValueError, match=r"reasoning\.effort"):
        await transport.complete(
            HELLO,
            model="gpt-x",
            request_options=RequestOptions(provider={"reasoning_effort": "high", "reasoning": {"effort": "low"}}),
        )


async def test_provider_options_and_extra_body_reach_the_body_and_collisions_are_errors() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    options = RequestOptions(
        provider={"parallel_tool_calls": False, "include": ["reasoning.encrypted_content"]},
        extra_body={"vendor_flag": True},
    )

    await transport.complete(HELLO, model="gpt-x", request_options=options)

    body = responses.calls[0]
    assert body["parallel_tool_calls"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["vendor_flag"] is True

    transport, _ = make_transport()
    with pytest.raises(ValueError, match="Duplicate OpenAI request option 'model'"):
        await transport.complete(HELLO, model="gpt-x", request_options=RequestOptions(provider={"model": "other"}))
    with pytest.raises(ValueError, match="in provider and extra_body"):
        await transport.complete(
            HELLO,
            model="gpt-x",
            request_options=RequestOptions(provider={"x": 1}, extra_body={"x": 2}),
        )
    with pytest.raises(ValueError, match="in extra_body: input"):
        await transport.complete(HELLO, model="gpt-x", request_options=RequestOptions(extra_body={"input": []}))


async def test_per_call_headers_query_and_timeout_are_sdk_arguments() -> None:
    transport, responses = make_transport(response([message_item("ok")]))
    options = RequestOptions(extra_headers={"X-Trace": "1"}, extra_query={"a": "b"}, timeout=5.0)

    await transport.complete(HELLO, model="gpt-x", request_options=options)

    call = responses.calls[0]
    assert (call["extra_headers"], call["extra_query"], call["timeout"]) == ({"X-Trace": "1"}, {"a": "b"}, 5.0)
    assert "extra_body" not in call


async def test_config_level_request_options_are_merged_under_the_call_options() -> None:
    transport, responses = make_transport(
        response([message_item("ok")]),
        request_options=RequestOptions(provider={"service_tier": "flex"}),
    )

    await transport.complete(HELLO, model="gpt-x")

    assert responses.calls[0]["service_tier"] == "flex"


# ---------------------------------------------------------------------------
# ResponsesOptions: store, stream_only, omit, request_transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("store", [True, False])
async def test_store_is_sent_when_set_and_absent_when_not(store: bool) -> None:
    transport, responses = make_transport(
        response([message_item("ok")]), responses_options=ResponsesOptions(store=store)
    )
    await transport.complete(HELLO, model="gpt-x")
    assert responses.calls[0]["store"] is store

    transport, responses = make_transport(response([message_item("ok")]))
    await transport.complete(HELLO, model="gpt-x")
    assert "store" not in responses.calls[0]
    assert "previous_response_id" not in responses.calls[0]


async def test_stream_only_makes_a_non_streaming_call_read_a_stream_and_assemble_it() -> None:
    events = [
        {"type": "response.created", "response": response([], status="in_progress")},
        text_delta("Hel"),
        text_delta("lo"),
        *call_events("call_1", "get_weather", ['{"city"', ': "Paris"}']),
        completed([message_item("Hello"), call_item("call_1", "get_weather", '{"city": "Paris"}')]),
    ]
    transport, responses = make_transport(events, responses_options=ResponsesOptions(stream_only=True))

    result = await transport.complete(HELLO, model="gpt-x", tools=[_tool()])

    assert responses.calls[0]["stream"] is True
    assert responses.streams[0].closed
    assert result.content == "Hello"  # type: ignore[union-attr]
    assert result.tool_calls[0].tool_use_id == "call_1"  # type: ignore[union-attr]
    assert result.tool_calls[0].input == {"city": "Paris"}  # type: ignore[union-attr]
    assert result.stop_reason == "tool_use"  # type: ignore[union-attr]
    assert result.usage.input_tokens == 11  # type: ignore[union-attr]
    assert result.id == "resp_1" and result.provider == "openai_responses"  # type: ignore[union-attr]


async def test_stream_only_assembly_refuses_a_stream_that_never_completed() -> None:
    transport, _ = make_transport([text_delta("partial")], responses_options=ResponsesOptions(stream_only=True))

    with pytest.raises(TransientTransportError, match="ended before response.completed"):
        await transport.complete(HELLO, model="gpt-x")


async def test_stream_only_assembly_is_retried_on_a_transient_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(responses_module.asyncio, "sleep", fake_sleep)
    transport, responses = make_transport(
        [text_delta("x")],  # ends without response.completed: transient
        [text_delta("ok"), completed([message_item("ok")])],
        responses_options=ResponsesOptions(stream_only=True),
        max_retries=2,
    )

    result = await transport.complete(HELLO, model="gpt-x")

    assert result.content == "ok"  # type: ignore[union-attr]
    assert len(responses.calls) == 2 and sleeps == [0.5]


async def test_omit_removes_fields_however_they_were_set() -> None:
    options = ResponsesOptions(
        omit=frozenset({"temperature", "top_p", "max_output_tokens", "user", "metadata", "truncation"})
    )
    transport, responses = make_transport(response([message_item("ok")]), responses_options=options)
    request = RequestOptions(provider={"user": "u", "metadata": {"a": "b"}}, extra_body={"truncation": "auto"})

    await transport.complete(HELLO, model="gpt-x", temperature=0.5, top_p=0.8, max_tokens=64, request_options=request)

    body = responses.calls[0]
    for name in options.omit:
        assert name not in body
    assert body["input"] and body["model"] == "gpt-x"


async def test_omit_cannot_remove_what_the_call_needs() -> None:
    transport, responses = make_transport(responses_options=ResponsesOptions(omit=frozenset({"input"})))
    with pytest.raises(ValueError, match="cannot remove required"):
        await transport.complete(HELLO, model="gpt-x")
    assert responses.calls == []


async def test_the_fields_a_service_rejects_are_absent_when_they_are_all_omitted() -> None:
    """The generic mechanism a policy layer uses: list the rejected fields, none is ever sent."""
    rejected = frozenset(
        {
            "background", "conversation", "max_output_tokens", "max_tool_calls", "metadata", "moderation",
            "multi_agent", "prompt", "prompt_cache_retention", "safety_identifier", "temperature",
            "top_logprobs", "top_p", "truncation", "user", "previous_response_id",
        }
    )  # fmt: skip
    transport, responses = make_transport(
        response([message_item("ok")]), responses_options=ResponsesOptions(omit=rejected, store=False)
    )
    request = RequestOptions(
        provider={name: "x" for name in rejected if name not in ("temperature", "top_p", "max_output_tokens")}
    )

    await transport.complete(
        HELLO, model="gpt-x", system="s", temperature=0.4, top_p=0.5, max_tokens=10, request_options=request
    )

    assert not rejected.intersection(responses.calls[0])
    assert responses.calls[0]["store"] is False


async def test_request_transform_runs_last_on_the_finished_body() -> None:
    seen: list[dict[str, Any]] = []

    def transform(body: dict[str, Any]) -> dict[str, Any]:
        seen.append(json.loads(json.dumps(body)))
        tools = body.pop("tools")
        body["input"] = [*body["input"], {"type": "additional_tools", "tools": tools}]
        body["extra_marker"] = True
        return body

    options = ResponsesOptions(store=False, omit=frozenset({"max_output_tokens"}), request_transform=transform)
    transport, responses = make_transport(response([message_item("ok")]), responses_options=options)

    await transport.complete(HELLO, model="gpt-x", tools=[_tool()], max_tokens=33)

    (before,) = seen
    assert before["store"] is False and "max_output_tokens" not in before  # options applied first
    assert before["tools"][0]["name"] == "get_weather"
    sent = responses.calls[0]
    assert "tools" not in sent
    assert sent["input"][-1]["type"] == "additional_tools"
    assert sent["extra_marker"] is True


async def test_request_transform_may_return_a_new_dict_but_it_must_be_a_dict() -> None:
    options = ResponsesOptions(request_transform=lambda body: {**body, "marker": 1})
    transport, responses = make_transport(response([message_item("ok")]), responses_options=options)
    await transport.complete(HELLO, model="gpt-x")
    assert responses.calls[0]["marker"] == 1

    transport, _ = make_transport(responses_options=ResponsesOptions(request_transform=lambda body: None))  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError, match="must return a dict"):
        await transport.complete(HELLO, model="gpt-x")


@pytest.mark.parametrize("stream", [False, True])
async def test_request_transform_must_not_flip_stream(stream: bool) -> None:
    options = ResponsesOptions(request_transform=lambda body: {**body, "stream": not body["stream"]})
    transport, responses = make_transport(responses_options=options)

    with pytest.raises(ValueError, match="must not change 'stream'"):
        await transport.complete(HELLO, model="gpt-x", stream=stream)

    assert responses.calls == []


class _StrictCreate:
    """A ``responses.create`` with a fixed signature, like the SDK's."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(
        self,
        *,
        model: str,
        input: Any,
        stream: bool = False,
        instructions: str | None = None,
        store: bool | None = None,
    ) -> Any:
        self.calls.append({"model": model, "input": input, "stream": stream, "instructions": instructions})
        return response([message_item("ok")])


async def test_fields_the_sdk_signature_lacks_travel_in_extra_body() -> None:
    fake = _StrictCreate()

    class Client:
        responses = fake

    options = ResponsesOptions(request_transform=lambda body: {**body, "brand_new_field": {"a": 1}})
    transport = OpenAIResponsesTransport(
        LLMConfig.for_openai_responses(api_key="sk", responses_options=options), client=Client()
    )
    kwargs = transport._sdk_kwargs(
        fake.create,
        {"model": "m", "input": [], "stream": False, "brand_new_field": {"a": 1}, "max_output_tokens": 5},
        RequestOptions(),
    )

    assert kwargs == {
        "model": "m",
        "input": [],
        "stream": False,
        "extra_body": {"brand_new_field": {"a": 1}, "max_output_tokens": 5},
    }


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def test_text_reasoning_usage_and_stop_reason_chunks() -> None:
    events = [
        {"type": "response.created", "response": response([], status="in_progress")},
        {"type": "response.in_progress", "response": response([], status="in_progress")},
        {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "summary_index": 0, "delta": "Think"},
        {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "summary_index": 0, "delta": "ing"},
        {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "summary_index": 1, "delta": "More"},
        text_delta("Hel"),
        text_delta("lo"),
        {"type": "response.output_text.done", "item_id": "msg_1", "text": "Hello"},
        {"type": "response.content_part.done"},
        completed([message_item("Hello")]),
    ]
    transport, responses = make_transport(events)

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert "".join(c.delta for c in chunks) == "Hello"
    assert [c.reasoning_content_delta for c in chunks if c.reasoning_content_delta is not None] == [
        "Think",
        "ing",
        "\n\nMore",
    ]
    final = chunks[-1]
    assert final.stop_reason == "end_turn"
    assert (final.usage.input_tokens, final.usage.output_tokens) == (11, 7)  # type: ignore[union-attr]
    assert final.usage.cache_read_tokens == 4 and final.usage.reasoning_tokens == 3  # type: ignore[union-attr]
    assert responses.calls[0]["stream"] is True
    assert responses.streams[0].closed


async def test_function_call_arguments_stream_as_tool_call_deltas_keyed_by_call_id() -> None:
    events = [
        *call_events("call_1", "get_weather", ['{"ci', 'ty": "Pa', 'ris"}'], index=0),
        completed([call_item("call_1", "get_weather", '{"city": "Paris"}')]),
    ]
    transport, _ = make_transport(events)

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True, tools=[_tool()]))

    deltas = [c.tool_call_delta for c in chunks if c.tool_call_delta is not None]
    assert {d.tool_use_id for d in deltas} == {"call_1"}  # never the fc_ item id
    assert all(d.name == "get_weather" for d in deltas)
    assert "".join(d.input_delta for d in deltas) == '{"city": "Paris"}'
    assert chunks[-1].stop_reason == "tool_use"


async def test_parallel_calls_keep_their_own_arguments() -> None:
    first = call_events("call_a", "get_weather", ['{"city":', '"A"}'], index=0)
    second = call_events("call_b", "get_time", ['{"tz":"UTC"}'], index=1)
    interleaved = [first[0], second[0], first[1], second[1], first[2], *first[3:], *second[2:]]
    transport, _ = make_transport([*interleaved, completed([])])

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    args: dict[str, str] = {}
    for chunk in chunks:
        if chunk.tool_call_delta is not None:
            args[chunk.tool_call_delta.tool_use_id] = args.get(chunk.tool_call_delta.tool_use_id, "") + (
                chunk.tool_call_delta.input_delta
            )
    assert args == {"call_a": '{"city":"A"}', "call_b": '{"tz":"UTC"}'}


async def test_arguments_that_only_arrive_in_the_done_events_are_still_delivered() -> None:
    item = call_item("call_1", "t", '{"a": 1}')
    events = [
        item_added(item),
        {
            "type": "response.function_call_arguments.done",
            "item_id": item["id"],
            "output_index": 0,
            "arguments": '{"a": 1}',
        },
        completed([item]),
    ]
    transport, _ = make_transport([*events])

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert "".join(c.tool_call_delta.input_delta for c in chunks if c.tool_call_delta) == '{"a": 1}'


async def test_arguments_before_the_item_announcement_wait_for_the_name() -> None:
    item = call_item("call_1", "t", '{"a": 1}')
    events = [
        args_delta(item["id"], '{"a":'),
        args_delta(item["id"], " 1}"),
        item_added(item),
        completed([item]),
    ]
    transport, _ = make_transport(events)

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    deltas = [c.tool_call_delta for c in chunks if c.tool_call_delta]
    assert all(d.name == "t" and d.tool_use_id == "call_1" for d in deltas)
    assert "".join(d.input_delta for d in deltas) == '{"a": 1}'


async def test_the_final_response_fills_in_what_the_deltas_did_not_carry() -> None:
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan it"}]}
    events = [completed([reasoning, message_item("Only in final"), call_item("call_9", "t", "{}")])]
    transport, _ = make_transport(events)

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert "".join(c.delta for c in chunks) == "Only in final"
    assert [c.reasoning_content_delta for c in chunks if c.reasoning_content_delta] == ["Plan it"]
    assert [c.tool_call_delta.tool_use_id for c in chunks if c.tool_call_delta] == ["call_9"]
    assert chunks[-1].stop_reason == "tool_use"


async def test_a_refusal_is_surfaced_as_text() -> None:
    events = [{"type": "response.refusal.delta", "item_id": "m", "delta": "I can't."}, completed([])]
    transport, _ = make_transport(events)

    chunks = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert "".join(c.delta for c in chunks) == "I can't."


async def test_incomplete_maps_to_max_tokens_and_a_content_filter_does_not() -> None:
    def incomplete(reason: str) -> dict[str, Any]:
        return {
            "type": "response.incomplete",
            "response": response([], status="incomplete", incomplete_details={"reason": reason}),
        }

    transport, _ = make_transport([text_delta("cut"), incomplete("max_output_tokens")], [incomplete("content_filter")])

    first = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))
    second = await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert first[-1].stop_reason == "max_tokens"
    assert first[-1].provider_metadata["incomplete_reason"] == "max_output_tokens"  # type: ignore[index]
    assert second[-1].stop_reason == "end_turn"


async def test_a_stream_that_ends_without_completed_is_not_a_successful_turn() -> None:
    transport, responses = make_transport([text_delta("partial")])

    chunks: list[Any] = []
    with pytest.raises(TransientTransportError, match="ended before response.completed"):
        async for chunk in await transport.complete(HELLO, model="gpt-x", stream=True):
            chunks.append(chunk)

    assert [c.delta for c in chunks] == ["partial"]
    assert responses.streams[0].closed


@pytest.mark.parametrize(
    ("code", "kind", "status"),
    [
        ("rate_limit_exceeded", TransientTransportError, 429),
        ("server_error", TransientTransportError, 500),
        ("service_unavailable", TransientTransportError, 503),
        ("invalid_api_key", AuthTransportError, 401),
        ("subscription_sharing_usage_limit_exceeded", TransportError, None),
        ("invalid_prompt", TransportError, None),
        (None, TransportError, None),
    ],
)
async def test_a_failed_response_raises_a_classified_error_that_keeps_the_provider_code(
    code: str | None, kind: type[TransportError], status: int | None
) -> None:
    failed = {
        "type": "response.failed",
        "response": response([], status="failed", error={"code": code, "message": "nope", "param": "tools"}),
    }
    transport, _ = make_transport([text_delta("x"), failed])

    with pytest.raises(kind) as info:
        await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    error = info.value
    assert type(error) is kind
    assert error.status_code == status and error.provider == "openai_responses"
    cause = error.__cause__
    assert isinstance(cause, ResponsesStreamError)
    assert (cause.code, cause.param, cause.response_id) == (code, "tools", "resp_1")


async def test_an_error_event_is_raised_the_same_way() -> None:
    event = {"type": "error", "code": "rate_limit_exceeded", "message": "slow down", "param": None}
    transport, _ = make_transport([event])

    with pytest.raises(TransientTransportError, match="slow down") as info:
        await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert info.value.__cause__.code == "rate_limit_exceeded"  # type: ignore[union-attr]


async def test_streaming_does_not_retry_and_non_sdk_errors_pass_through_unchanged() -> None:
    boom = RuntimeError("socket exploded")
    transport, responses = make_transport([boom], max_retries=3)

    with pytest.raises(RuntimeError, match="socket exploded"):
        await drain(await transport.complete(HELLO, model="gpt-x", stream=True))

    assert len(responses.calls) == 1


async def test_unknown_events_are_ignored_and_raw_events_are_kept_on_request() -> None:
    events = [{"type": "response.some_future_event", "x": 1}, text_delta("a"), completed([message_item("a")])]
    transport, _ = make_transport(events)

    chunks = await drain(
        await transport.complete(
            HELLO, model="gpt-x", stream=True, request_options=RequestOptions(include_raw_response=True)
        )
    )

    text = next(c for c in chunks if c.delta)
    assert text.raw_event == text_delta("a")
    plain, _ = make_transport([text_delta("a"), completed([])])
    assert all(c.raw_event is None for c in await drain(await plain.complete(HELLO, model="gpt-x", stream=True)))


# ---------------------------------------------------------------------------
# Non-streaming
# ---------------------------------------------------------------------------


async def test_a_non_streaming_response_becomes_a_completion() -> None:
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "First"}, {"type": "summary_text", "text": "Second"}],
    }
    output = [reasoning, message_item("Answer"), call_item("call_1", "get_weather", '{"city": "Oslo"}')]
    transport, _ = make_transport(response(output, service_tier="default"))

    result = await transport.complete(HELLO, model="gpt-x", request_options=RequestOptions(include_raw_response=True))

    assert result.content == "Answer"  # type: ignore[union-attr]
    assert result.reasoning_content == "First\n\nSecond"  # type: ignore[union-attr]
    assert [(c.tool_use_id, c.name, c.input) for c in result.tool_calls] == [  # type: ignore[union-attr]
        ("call_1", "get_weather", {"city": "Oslo"})
    ]
    assert result.stop_reason == "tool_use"  # type: ignore[union-attr]
    assert (result.usage.input_tokens, result.usage.cache_read_tokens) == (11, 4)  # type: ignore[union-attr]
    assert result.provider_metadata == {"model": "gpt-x", "service_tier": "default"}  # type: ignore[union-attr]
    assert result.raw_response["id"] == "resp_1"  # type: ignore[union-attr, index]


async def test_unparseable_arguments_are_kept_raw_not_dropped() -> None:
    transport, _ = make_transport(response([call_item("c", "t", "{not json")]))
    result = await transport.complete(HELLO, model="gpt-x")
    assert result.tool_calls[0].input == {"_raw": "{not json"}  # type: ignore[union-attr]


async def test_an_incomplete_response_reports_max_tokens() -> None:
    transport, _ = make_transport(
        response([message_item("cut")], status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    )
    result = await transport.complete(HELLO, model="gpt-x")
    assert result.stop_reason == "max_tokens"  # type: ignore[union-attr]
    assert result.provider_metadata["incomplete_reason"] == "max_output_tokens"  # type: ignore[union-attr]


async def test_a_failed_non_streaming_response_raises() -> None:
    transport, _ = make_transport(response([], status="failed", error={"code": "server_error", "message": "boom"}))
    with pytest.raises(TransientTransportError, match="boom"):
        await transport.complete(HELLO, model="gpt-x")


async def test_a_missing_usage_is_marked_estimated() -> None:
    transport, _ = make_transport(response([message_item("ok")], usage=None))
    result = await transport.complete(HELLO, model="gpt-x")
    assert result.usage.provider_metadata == {"estimated": True}  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------


class _Boom(TransientTransportError):
    pass


async def test_transient_failures_are_retried_with_back_off_then_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(responses_module.asyncio, "sleep", fake_sleep)
    failure = _Boom("busy", status_code=503)
    transport, responses = make_transport(failure, failure, response([message_item("ok")]), max_retries=2)
    assert (await transport.complete(HELLO, model="gpt-x")).content == "ok"  # type: ignore[union-attr]
    assert sleeps == [0.5, 1.0] and len(responses.calls) == 3

    transport, responses = make_transport(failure, failure, max_retries=1)
    with pytest.raises(_Boom):
        await transport.complete(HELLO, model="gpt-x")
    assert len(responses.calls) == 2


async def test_non_transient_failures_are_not_retried() -> None:
    transport, responses = make_transport(AuthTransportError("no", status_code=401), max_retries=3)
    with pytest.raises(AuthTransportError):
        await transport.complete(HELLO, model="gpt-x")
    assert len(responses.calls) == 1


async def test_a_per_call_max_retries_overrides_the_config() -> None:
    failure = TransientTransportError("busy", status_code=503)
    transport, responses = make_transport(failure, max_retries=5)
    with pytest.raises(TransientTransportError):
        await transport.complete(HELLO, model="gpt-x", request_options=RequestOptions(max_retries=0))
    assert len(responses.calls) == 1


async def test_errors_that_are_not_provider_errors_pass_through_unchanged() -> None:
    transport, _ = make_transport(KeyError("not a provider error"))
    with pytest.raises(KeyError):
        await transport.complete(HELLO, model="gpt-x")


# ---------------------------------------------------------------------------
# The rest of the Transport protocol, and client handling
# ---------------------------------------------------------------------------


async def test_embed_is_clearly_unsupported() -> None:
    transport, responses = make_transport()
    with pytest.raises(NotImplementedError, match="not supported by the OpenAI Responses transport"):
        await transport.embed(["x"], model="text-embedding-3-small")
    assert responses.calls == []


async def test_count_tokens_is_an_estimate() -> None:
    transport, _ = make_transport()
    count = await transport.count_tokens([Message.user("x" * 400)], model="gpt-x", system="y" * 40)
    assert count == 110


async def test_the_transport_satisfies_the_transport_protocol() -> None:
    from lauren_ai._transport import Transport

    transport, _ = make_transport()
    assert isinstance(transport, Transport)
    assert not hasattr(transport, "structured_complete")


async def test_close_leaves_a_supplied_client_alone() -> None:
    client = FakeClient()
    transport = OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key="sk"), client=client)
    await transport.close()
    assert transport.get_client() is client


class FakeOpenAIModule:
    def __init__(self, version: str) -> None:
        self.__version__ = version
        self.constructed: list[dict[str, Any]] = []
        module = self

        class AsyncOpenAI:
            responses = object()

            def __init__(self, **kwargs: Any) -> None:
                module.constructed.append(kwargs)

            async def close(self) -> None:
                module.closed = True

        self.AsyncOpenAI = AsyncOpenAI
        self.closed = False


def _install(monkeypatch: pytest.MonkeyPatch, version: str) -> FakeOpenAIModule:
    module = FakeOpenAIModule(version)
    monkeypatch.setattr(responses_module, "_require_openai", lambda: module)
    return module


async def test_the_client_is_built_from_the_config_and_closed_with_the_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _install(monkeypatch, "1.97.2")
    config = LLMConfig.for_openai_responses(
        model="gpt-x",
        api_key="sk-static",
        base_url="https://api.invalid/v1",
        default_headers={"X-A": "1"},
        default_query={"q": "1"},
        timeout=12.0,
        client_options={"follow_redirects": True},
    )
    transport = OpenAIResponsesTransport(config)

    transport.get_client()
    await transport.close()

    (kwargs,) = module.constructed
    assert kwargs == {
        "follow_redirects": True,
        "max_retries": 0,
        "timeout": 12.0,
        "api_key": "sk-static",
        "base_url": "https://api.invalid/v1",
        "default_headers": {"X-A": "1"},
        "default_query": {"q": "1"},
    }
    assert module.closed


@pytest.mark.parametrize("version", ["1.35.0", "1.97.1"])
def test_an_sdk_without_the_responses_api_is_refused_before_a_client_is_built(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    module = _install(monkeypatch, version)

    with pytest.raises(AgentConfigError, match=r"openai>=1\.97\.2"):
        OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key="sk")).get_client()

    assert module.constructed == []


def test_a_client_without_a_responses_resource_is_refused() -> None:
    class Old:
        pass

    with pytest.raises(AgentConfigError, match="'responses' resource"):
        OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key="sk"), client=Old()).get_client()


def test_a_factory_client_is_used_and_checked() -> None:
    client = FakeClient()
    transport = OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key="sk"), client_factory=lambda: client)
    assert transport.get_client() is client


# ---------------------------------------------------------------------------
# The per-request key: the same provider, the same floor, two requests two tokens
# ---------------------------------------------------------------------------


async def test_the_client_gets_a_per_request_key_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _install(monkeypatch, "3.60.0")
    issued: list[str] = []

    async def provider() -> str:
        issued.append(f"tok-{len(issued) + 1}")
        return issued[-1]

    OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key=provider)).get_client()

    (kwargs,) = module.constructed
    assert issued == []  # building the client asks for no key
    assert [await kwargs["api_key"](), await kwargs["api_key"]()] == ["tok-1", "tok-2"]


async def test_a_sync_provider_is_adapted_and_a_bad_return_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _install(monkeypatch, "1.106.0")

    OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key=lambda: "tok")).get_client()
    OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key=lambda: "")).get_client()

    good, bad = module.constructed
    assert await good["api_key"]() == "tok"
    with pytest.raises(TypeError, match="non-empty str"):
        await bad["api_key"]()


async def test_a_key_provider_needs_the_sdk_floor_that_openai_chat_already_enforces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _install(monkeypatch, "1.105.0")  # has the Responses API, but sends a callable's repr as the token

    async def provider() -> str:
        return "tok"

    with pytest.raises(AgentConfigError, match=r"openai>=1\.106\.0"):
        OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key=provider)).get_client()

    assert module.constructed == []
    # ...while a string key is fine on that same release.
    OpenAIResponsesTransport(LLMConfig.for_openai_responses(api_key="sk-static")).get_client()
    assert module.constructed == [{"max_retries": 0, "timeout": 60.0, "api_key": "sk-static"}]


async def test_repr_of_a_config_with_a_provider_never_calls_it() -> None:
    calls: list[int] = []

    def provider() -> str:
        calls.append(1)
        return "tok-1"

    config = LLMConfig.for_openai_responses(api_key=provider)

    assert "tok-1" not in repr(config)
    assert calls == []


def test_the_transport_is_built_lazily_and_asks_for_no_key() -> None:
    called: list[int] = []

    def provider() -> str:
        called.append(1)
        return "tok"

    module = LLMModule.for_root(LLMConfig.for_openai_responses(api_key=provider))

    assert called == []
    assert isinstance(module.transport_instance, OpenAIResponsesTransport)


# ---------------------------------------------------------------------------
# The agent loop over this transport (the runtime's own message shapes)
# ---------------------------------------------------------------------------


def _weather_agent() -> Any:
    from lauren_ai._agents import agent, use_tools
    from lauren_ai._tools import TOOL_META, tool

    @tool()
    async def get_weather(city: str) -> str:
        """Get the weather.

        Args:
            city: The city.
        """
        return f"sunny in {city}"

    @agent(model="gpt-x", system="You report weather.")
    @use_tools(get_weather)
    class WeatherAgent:
        pass

    meta = getattr(get_weather, TOOL_META)
    WeatherAgent.__lauren_ai_agent__.tools = {meta.name: (get_weather, meta)}
    return WeatherAgent()


def _round_trip_input(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in call["input"] if item.get("type") in ("function_call", "function_call_output")]


async def test_an_agent_runs_a_tool_loop_over_the_responses_transport() -> None:
    from lauren_ai._agents._runner import AgentRunnerBase

    transport, responses = make_transport(
        response([call_item("call_1", "get_weather", '{"city": "Paris"}')]),
        response([message_item("It is sunny in Paris.")]),
    )

    result = await AgentRunnerBase(transport=transport).run(_weather_agent(), "Weather in Paris?")

    assert result.content == "It is sunny in Paris."
    first, second = responses.calls
    assert first["instructions"] == "You report weather." and first["tools"][0]["name"] == "get_weather"
    assert _round_trip_input(second) == [
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny in Paris"},
    ]


async def test_an_agent_streams_a_tool_loop_over_the_responses_transport() -> None:
    from lauren_ai._agents._runner import AgentRunnerBase

    transport, responses = make_transport(
        [*call_events("call_1", "get_weather", ['{"city":', ' "Paris"}']), completed([])],
        [text_delta("It is sunny."), completed([message_item("It is sunny.")])],
    )

    chunks = [c async for c in await AgentRunnerBase(transport=transport).run_stream(_weather_agent(), "Weather?")]

    assert "".join(c.delta for c in chunks if getattr(c, "delta", "")) == "It is sunny."
    assert [call["stream"] for call in responses.calls] == [True, True]
    assert _round_trip_input(responses.calls[1]) == [
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny in Paris"},
    ]
