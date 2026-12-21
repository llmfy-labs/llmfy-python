from collections.abc import AsyncGenerator, Generator
from copy import deepcopy
from typing import Any

from llmfy.flow_engine.stream.tool_node_stream_response import (
    ToolNodeStreamResponse,
    ToolNodeStreamType,
)
from llmfy.llmfy_core.messages.message import Message
from llmfy.llmfy_core.messages.role import Role
from llmfy.llmfy_core.messages.tool_call import ToolCall
from llmfy.llmfy_core.tools.tool_registry import ToolRegistry


def _pending_tool_calls(messages: list[Message]) -> list[ToolCall]:
    """The last message's tool calls, copied so a tool that mutates its
    arguments can't alter the caller's history."""
    return deepcopy(messages[-1].tool_calls) or []


def _tool_message(tool_call: ToolCall, result: Any) -> Message:
    return Message(
        role=Role.TOOL,
        request_call_id=tool_call.request_call_id,
        tool_call_id=tool_call.tool_call_id,
        tool_results=[str(result)],
        name=tool_call.name,
    )


# A fresh response object per event, since a consumer that collects yielded
# events (e.g. into a list) would otherwise see every prior event mutated to
# the last yielded state if a single object were reused.
def _executing_event(tool_call: ToolCall) -> ToolNodeStreamResponse:
    return ToolNodeStreamResponse(
        type=ToolNodeStreamType.EXECUTING,
        name=tool_call.name,
        arguments=tool_call.arguments,
        result=None,
    )


def _result_event(tool_call: ToolCall, result: Any) -> ToolNodeStreamResponse:
    return ToolNodeStreamResponse(
        type=ToolNodeStreamType.RESULT,
        name=tool_call.name,
        arguments=tool_call.arguments,
        result=_tool_message(tool_call, result),
    )


def tools_node(messages: list[Message], registry: ToolRegistry) -> list[Message]:
    """Tools Node

    For sync tools only — use `atools_node` if any tool is `async def`.

    Args:
        messages (List[Message]): List message
        registry (ToolRegistry): Tool registry

    Returns:
        Tool results message
    """
    return [
        _tool_message(
            tool_call, registry.execute_tool(tool_call.name, tool_call.arguments)
        )
        for tool_call in _pending_tool_calls(messages)
    ]


async def atools_node(messages: list[Message], registry: ToolRegistry) -> list[Message]:
    """Async version of `tools_node`. Awaits `async def` tools and runs sync
    tools in a worker thread. Tool calls still run one after another.

    Args:
        messages (List[Message]): List message
        registry (ToolRegistry): Tool registry

    Returns:
        Tool results message
    """
    return [
        _tool_message(
            tool_call,
            await registry.aexecute_tool(tool_call.name, tool_call.arguments),
        )
        for tool_call in _pending_tool_calls(messages)
    ]


def tools_stream_node(
    messages: list[Message], registry: ToolRegistry
) -> Generator[ToolNodeStreamResponse, Any, None]:
    """Tools Stream Node

    For sync tools only — use `atools_stream_node` if any tool is `async def`.

    Args:
        messages (List[Message]): List message
        registry (ToolRegistry): Tool registry

    Yields:
        Tool results message
    """
    for tool_call in _pending_tool_calls(messages):
        yield _executing_event(tool_call)
        result = registry.execute_tool(tool_call.name, tool_call.arguments)
        yield _result_event(tool_call, result)


async def atools_stream_node(
    messages: list[Message], registry: ToolRegistry
) -> AsyncGenerator[ToolNodeStreamResponse, None]:
    """Async version of `tools_stream_node`. Awaits `async def` tools and runs
    sync tools in a worker thread. Tool calls still run one after another.

    Args:
        messages (List[Message]): List message
        registry (ToolRegistry): Tool registry

    Yields:
        Tool results message
    """
    for tool_call in _pending_tool_calls(messages):
        yield _executing_event(tool_call)
        result = await registry.aexecute_tool(tool_call.name, tool_call.arguments)
        yield _result_event(tool_call, result)
