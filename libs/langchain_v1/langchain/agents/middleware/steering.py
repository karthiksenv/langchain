"""Deliver user instructions between agent turns."""

from __future__ import annotations

from queue import Empty
from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage
from typing_extensions import override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ResponseT,
    TracePolicy,
    omit_payload,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from queue import SimpleQueue

    from langgraph.runtime import Runtime


class SteeringMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Append queued user instructions before each model call.

    Supply a separate `SimpleQueue` for each active run. A UI or another thread
    can put text on the queue while the agent runs. The next model call sees
    the instructions in FIFO order, after any tool results. Instructions that
    arrive after the last poll stay on the caller's queue.

    The queue lives in the caller's process. Pending instructions are outside
    graph checkpoints. If the process exits before the hook's update is saved,
    the caller must resubmit those instructions.

    Example:
        ```python
        from queue import SimpleQueue
        from typing_extensions import TypedDict

        from langchain.agents import create_agent
        from langchain.agents.middleware import SteeringMiddleware


        class Context(TypedDict):
            run_id: str


        queues: dict[str, SimpleQueue[str]] = {"search": SimpleQueue()}


        def get_queue(context: Context) -> SimpleQueue[str]:
            return queues[context["run_id"]]


        agent = create_agent(
            model,
            tools,
            context_schema=Context,
            middleware=[SteeringMiddleware(get_queue=get_queue)],
        )
        # In a UI callback while this invocation is running:
        # queues["search"].put("Only include results from this year.")
        result = agent.invoke({"messages": ["Find recent papers"]}, context={"run_id": "search"})
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(self, *, get_queue: Callable[[ContextT], SimpleQueue[str]]) -> None:
        """Initialize with a function that returns the queue for the invocation context."""
        self._get_queue = get_queue

    @override
    def before_model(
        self, state: AgentState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, list[HumanMessage]] | None:
        """Consume pending instructions without waiting for user input."""
        queue = self._get_queue(runtime.context)
        messages = []
        # Bound this turn's work even if the producer keeps adding instructions.
        for _ in range(queue.qsize()):
            try:
                instruction = queue.get_nowait()
            except Empty:
                break
            messages.append(HumanMessage(instruction))
        return {"messages": messages} if messages else None
