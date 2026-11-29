"""``LLMConfig.api_key`` as a provider that is asked for a key before every request.

These tests need no provider SDK: the ``openai`` module is replaced by a small
stand-in, so they run in the default CI environment.  What the *real* SDK puts
on the wire, on each release line, is covered by ``test_openai_sdk_contract.py``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest

from lauren_ai import ApiKeyProvider, LLMConfig
from lauren_ai._exceptions import AgentConfigError
from lauren_ai._providers import OpenAIClient
from lauren_ai._transport import _openai as openai_transport
from lauren_ai._transport._openai import OpenAITransport, _api_key_argument, _openai_version


class FakeOpenAIModule:
    """Stands in for the ``openai`` module: a version and a recording client class."""

    def __init__(self, version: str | None) -> None:
        if version is not None:
            self.__version__ = version
        self.constructed: list[dict[str, Any]] = []
        module = self

        class AsyncOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                module.constructed.append(kwargs)

        self.AsyncOpenAI = AsyncOpenAI


class Counter:
    """A key source that hands out ``tok-1``, ``tok-2``, ... and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def next(self) -> str:
        self.calls += 1
        return f"tok-{self.calls}"

    def sync(self) -> str:
        return self.next()

    async def asynchronous(self) -> str:
        return self.next()


async def _static_key() -> str:
    return "sk-from-provider"


# ---------------------------------------------------------------------------
# LLMConfig
# ---------------------------------------------------------------------------


def test_api_key_provider_is_exported() -> None:
    import lauren_ai

    assert "ApiKeyProvider" in lauren_ai.__all__
    assert ApiKeyProvider is lauren_ai.ApiKeyProvider


def test_openai_config_accepts_a_provider() -> None:
    assert LLMConfig(provider="openai", model="m", api_key=_static_key).api_key is _static_key
    assert LLMConfig(provider="openai", model="m", api_key=Counter().sync).api_key is not None


def test_for_openai_keeps_a_provider_instead_of_reading_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert LLMConfig.for_openai(api_key=_static_key).api_key is _static_key
    # The existing fallback is unchanged when no key is given.
    assert LLMConfig.for_openai().api_key == "sk-from-env"


@pytest.mark.parametrize("provider", ["anthropic", "ollama", "litellm"])
def test_other_providers_reject_a_callable(provider: str) -> None:
    with pytest.raises(ValueError, match="only for provider='openai'") as caught:
        LLMConfig(provider=provider, model="m", api_key=_static_key)  # type: ignore[arg-type]
    assert provider in str(caught.value)


def test_for_anthropic_rejects_a_callable() -> None:
    with pytest.raises(ValueError, match="only for provider='openai'"):
        LLMConfig.for_anthropic(api_key=_static_key)  # type: ignore[arg-type]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "ollama", "litellm"])
def test_string_keys_are_unchanged_for_every_provider(provider: str) -> None:
    assert LLMConfig(provider=provider, model="m", api_key="sk-static").api_key == "sk-static"  # type: ignore[arg-type]
    assert LLMConfig(provider=provider, model="m").api_key is None  # type: ignore[arg-type]


def test_repr_and_replace_never_call_the_provider() -> None:
    import dataclasses

    counter = Counter()
    config = LLMConfig.for_openai(api_key=counter.asynchronous)

    text = repr(config)
    copy = dataclasses.replace(config, model="other")

    assert counter.calls == 0
    assert "tok-" not in text
    assert copy.api_key == config.api_key


def test_client_options_still_cannot_smuggle_an_api_key() -> None:
    with pytest.raises(ValueError, match="cannot override managed LLMConfig fields: api_key"):
        LLMConfig(provider="openai", model="m", client_options={"api_key": _static_key})


# ---------------------------------------------------------------------------
# _openai_version and the SDK floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.35.0", (1, 35, 0)),
        ("1.106.0", (1, 106, 0)),
        ("3.60.0", (3, 60, 0)),
        ("3.61.0.dev0", (3, 61, 0)),
        ("2.0.0rc1", (2, 0, 0)),
        ("", None),
        ("unknown", None),
        ("1.106", None),
    ],
)
def test_openai_version_parsing(text: str, expected: tuple[int, int, int] | None) -> None:
    assert _openai_version(SimpleNamespace(__version__=text)) == expected


def test_openai_version_of_a_module_without_one_is_unknown() -> None:
    assert _openai_version(SimpleNamespace()) is None


def test_a_string_key_is_passed_through_on_any_sdk_version() -> None:
    for version in ("1.35.0", "garbage", None):
        assert _api_key_argument(FakeOpenAIModule(version), "sk-static") == "sk-static"


@pytest.mark.parametrize("version", ["1.106.0", "1.106.1", "1.107.0", "2.0.0", "3.60.0", "3.61.0.dev0"])
def test_a_provider_is_accepted_from_the_first_supporting_release(version: str) -> None:
    assert callable(_api_key_argument(FakeOpenAIModule(version), _static_key))


@pytest.mark.parametrize("version", ["1.35.0", "1.99.9", "1.105.0", "0.28.1"])
def test_a_provider_is_refused_on_an_sdk_that_would_send_its_repr(version: str) -> None:
    with pytest.raises(AgentConfigError) as caught:
        _api_key_argument(FakeOpenAIModule(version), _static_key)
    assert "openai>=1.106.0" in caught.value.message
    assert f"installed: {version}" in caught.value.message


@pytest.mark.parametrize("version", ["", "garbage", None])
def test_an_unknown_sdk_version_is_refused_not_assumed_new(version: str | None) -> None:
    with pytest.raises(AgentConfigError, match=r"openai>=1\.106\.0"):
        _api_key_argument(FakeOpenAIModule(version), _static_key)


# ---------------------------------------------------------------------------
# The wrapper handed to the SDK
# ---------------------------------------------------------------------------


def _wrap(provider: ApiKeyProvider) -> Callable[[], Awaitable[str]]:
    wrapped = _api_key_argument(FakeOpenAIModule("3.60.0"), provider)
    assert not isinstance(wrapped, str)
    return wrapped


async def test_an_async_provider_is_asked_every_time() -> None:
    counter = Counter()
    wrapped = _wrap(counter.asynchronous)

    assert counter.calls == 0  # wrapping must not call it
    assert [await wrapped(), await wrapped(), await wrapped()] == ["tok-1", "tok-2", "tok-3"]


async def test_a_plain_function_provider_works_too() -> None:
    """The SDK's async client awaits its provider; a sync one is adapted for it."""
    counter = Counter()
    wrapped = _wrap(counter.sync)

    assert [await wrapped(), await wrapped()] == ["tok-1", "tok-2"]


@pytest.mark.parametrize("bad", [None, 42, b"sk-bytes", "", ["sk-list"]])
async def test_a_provider_must_return_a_non_empty_str(bad: object) -> None:
    async def provider() -> Any:
        return bad

    with pytest.raises(TypeError, match="must return a non-empty str") as caught:
        await _wrap(provider)()
    # The value is never echoed: it could be most of a secret.
    assert "sk-" not in str(caught.value)


async def test_a_provider_error_propagates_unchanged() -> None:
    class SignInAgain(Exception):
        pass

    async def provider() -> str:
        raise SignInAgain("the session expired")

    with pytest.raises(SignInAgain, match="the session expired"):
        await _wrap(provider)()


# ---------------------------------------------------------------------------
# Both client builders use it
# ---------------------------------------------------------------------------


def _install(monkeypatch: pytest.MonkeyPatch, version: str | None) -> FakeOpenAIModule:
    module = FakeOpenAIModule(version)
    monkeypatch.setattr(openai_transport, "_require_openai", lambda: module)
    return module


def _builders() -> list[Callable[[LLMConfig], Any]]:
    return [
        lambda config: OpenAITransport(config).get_client(),
        lambda config: OpenAIClient(config).raw,
    ]


@pytest.mark.parametrize("build", _builders(), ids=["OpenAITransport", "OpenAIClient"])
async def test_the_client_is_built_with_a_per_request_provider(
    monkeypatch: pytest.MonkeyPatch, build: Callable[[LLMConfig], Any]
) -> None:
    module = _install(monkeypatch, "3.60.0")
    counter = Counter()

    build(LLMConfig.for_openai(api_key=counter.sync))

    (kwargs,) = module.constructed
    assert counter.calls == 0  # building the client asks for no key
    assert [await kwargs["api_key"](), await kwargs["api_key"]()] == ["tok-1", "tok-2"]


@pytest.mark.parametrize("build", _builders(), ids=["OpenAITransport", "OpenAIClient"])
def test_a_string_key_reaches_the_client_as_a_string(
    monkeypatch: pytest.MonkeyPatch, build: Callable[[LLMConfig], Any]
) -> None:
    module = _install(monkeypatch, "1.35.0")  # the declared floor: strings work everywhere

    build(LLMConfig.for_openai(api_key="sk-static"))

    (kwargs,) = module.constructed
    assert kwargs["api_key"] == "sk-static"


@pytest.mark.parametrize("build", _builders(), ids=["OpenAITransport", "OpenAIClient"])
def test_no_client_is_built_for_a_provider_on_an_old_sdk(
    monkeypatch: pytest.MonkeyPatch, build: Callable[[LLMConfig], Any]
) -> None:
    module = _install(monkeypatch, "1.105.0")

    with pytest.raises(AgentConfigError, match=r"openai>=1\.106\.0"):
        build(LLMConfig.for_openai(api_key=_static_key))

    assert module.constructed == []


@pytest.mark.parametrize("build", _builders(), ids=["OpenAITransport", "OpenAIClient"])
def test_no_key_at_all_still_lets_the_sdk_read_its_environment(
    monkeypatch: pytest.MonkeyPatch, build: Callable[[LLMConfig], Any]
) -> None:
    module = _install(monkeypatch, "3.60.0")

    build(LLMConfig(provider="openai", model="m"))

    (kwargs,) = module.constructed
    assert "api_key" not in kwargs
