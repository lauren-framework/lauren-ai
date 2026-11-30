"""Wire-shaped Responses API fixtures shared by the Responses transport tests.

Field names and event types are the ones in the OpenAI SDK's own
``openai.types.responses`` models (``ResponseTextDeltaEvent``,
``ResponseFunctionToolCall``, ``ResponseUsage`` ...).  Nothing here was recorded
from the live service: no OpenAI credentials were available when the transport
was written, so these are hand-built to the documented shapes, and the real SDK
parses them in ``test_openai_responses_sdk_contract.py``.
"""

from __future__ import annotations

from typing import Any

USAGE = {
    "input_tokens": 11,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 3},
    "total_tokens": 18,
}


def response(output: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "resp_1",
        "object": "response",
        "model": "gpt-x",
        "status": "completed",
        "output": output,
        "usage": USAGE,
    }
    base.update(extra)
    return base


def message_item(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def call_item(call_id: str, name: str, arguments: str, item_id: str | None = None) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": item_id or f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def completed(output: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    return {"type": "response.completed", "response": response(output or [], **extra)}


def text_delta(text: str) -> dict[str, Any]:
    return {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "delta": text}


def item_added(item: dict[str, Any], index: int = 0) -> dict[str, Any]:
    started = dict(item, arguments="", status="in_progress")
    return {"type": "response.output_item.added", "output_index": index, "item": started}


def args_delta(item_id: str, delta: str, index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "item_id": item_id,
        "output_index": index,
        "delta": delta,
    }


def call_events(call_id: str, name: str, parts: list[str], index: int = 0) -> list[dict[str, Any]]:
    item = call_item(call_id, name, "".join(parts))
    item_id = item["id"]
    return [
        item_added(item, index),
        *[args_delta(item_id, part, index) for part in parts],
        {
            "type": "response.function_call_arguments.done",
            "item_id": item_id,
            "output_index": index,
            "arguments": "".join(parts),
        },
        {"type": "response.output_item.done", "output_index": index, "item": item},
    ]
