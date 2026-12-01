import asyncio
from queue import SimpleQueue
from threading import Event
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import HumanMessage
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import SteeringMiddleware
from tests.unit_tests.agents.model import FakeToolCallingModel

if TYPE_CHECKING:
    from langchain.agents.middleware import InputAgentState


class RunContext(TypedDict):
    run_id: str


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_steer_while_tool_is_running(*, asynchronous: bool) -> None:
    started, release = Event(), Event()
    queues: dict[str, SimpleQueue[str]] = {"first": SimpleQueue(), "second": SimpleQueue()}
    queues["second"].put("another run")

    def get_queue(context: RunContext) -> SimpleQueue[str]:
        return queues[context["run_id"]]

    def lookup() -> str:
        """Look up a record."""
        started.set()
        assert release.wait(timeout=10)
        return "record"

    model = FakeToolCallingModel(tool_calls=[[{"name": "lookup", "args": {}, "id": "1"}], []])
    agent = create_agent(
        model,
        tools=[lookup],
        middleware=[SteeringMiddleware(get_queue=get_queue)],
        context_schema=RunContext,
    )
    inputs: InputAgentState = {"messages": [HumanMessage("look it up")]}
    context: RunContext = {"run_id": "first"}
    run = asyncio.create_task(
        agent.ainvoke(inputs, context=context)
        if asynchronous
        else asyncio.to_thread(agent.invoke, inputs, context=context)
    )
    try:
        assert await asyncio.to_thread(started.wait, 10)
        queues["first"].put("use the new address")
        queues["first"].put("answer briefly")
    finally:
        release.set()
        result = await run

    messages = result["messages"]
    assert [message.type for message in messages] == ["human", "ai", "tool", "human", "human", "ai"]
    assert messages[-1].text == "look it up-look it up-record-use the new address-answer briefly"
    assert queues["first"].empty()
    other_context: RunContext = {"run_id": "second"}
    other = (
        await agent.ainvoke(inputs, context=other_context)
        if asynchronous
        else await asyncio.to_thread(agent.invoke, inputs, context=other_context)
    )
    assert [m.text for m in other["messages"] if isinstance(m, HumanMessage)] == [
        "look it up",
        "another run",
    ]
