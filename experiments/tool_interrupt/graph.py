"""Experiment: issue_refund / open_incident_or_page_oncall as REAL bound
LangChain tools, with interrupt() called from inside the tool itself --
instead of this project's production pattern (agents/orchestrator.py), where
action_decider only ever writes a tool_name *string* into structured output,
and a separate await_tool_approval node is the one and only place that can
reach dispatch_tool_call().

Question this answers: if the model has actual tool-calling access to
issue_refund, does interrupt() placed inside the tool's own body still hold
the same safety guarantee? See NOTES.md for the comparison and findings --
short answer: mechanically yes, but the guarantee now depends on every
side-effecting tool remembering to call interrupt() first, instead of the
production design where the model has no way to even represent "call
issue_refund" in its own output in the first place.

v2: idempotency added, reusing storage.db's real tool_calls table (the same
schema agents/tools.py's dispatch_tool_call() uses) instead of a toy
in-memory dict -- so this is a fair, apples-to-apples comparison, not a
strawman missing a feature production has for free. Mirrors
agents.runner.Runner._resolve()'s own pattern: check persisted status
*before* ever touching the graph's resume, so a duplicate "approve" never
even reaches the interrupt a second time, exactly like production's duplicate
POST /approve never reaches dispatch_tool_call() a second time.

Reuses agents.tools' actual mock business logic (issue_refund/
open_incident_or_page_oncall's real bodies) so "what happens once approved"
is identical to production -- only the approval mechanism differs.
"""
import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from agents.llm import make_llm_client
from agents.tools import ToolExecutionError
from agents.tools import issue_refund as _issue_refund_impl
from agents.tools import open_incident_or_page_oncall as _open_incident_impl
from config import settings
from storage import db


class ApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]
    reason: Optional[str] = None


def _tool_call_id(thread_id: str, tool_name: str, args: dict) -> str:
    # Same derivation as agents/orchestrator.py's await_tool_approval -- sha256,
    # not Python's hash(), so it survives a process restart unchanged.
    digest = hashlib.sha256(f"{thread_id}:{tool_name}:{json.dumps(args, sort_keys=True)}".encode()).hexdigest()[:10]
    return f"tc_{digest}"


class DeciderState(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(conn, checkpointer: BaseCheckpointSaver, llm=None):
    """Injectable llm, same pattern as agents/orchestrator.py's build_graph() --
    tests pass a fake so nothing here needs a real OpenAI key to exercise the
    interrupt/resume mechanics themselves. conn is a storage.db connection, same
    role it plays in agents/orchestrator.py's build_graph(conn, ...)."""

    def _idempotent_side_effect(tool_name: str, impl, thread_id: str, args: dict) -> dict:
        """Everything issue_refund/open_incident_or_page_oncall share: derive the
        stable id, persist a pending_approval row the first time this exact call
        is seen, interrupt for a human decision, then run (or skip, if somehow
        already resolved) exactly once. The one place both tools' idempotency
        goes through -- this project's experiment-scale equivalent of
        agents/tools.py's dispatch_tool_call(), just reached from inside a bound
        tool instead of a dedicated graph node."""
        tool_call_id = _tool_call_id(thread_id, tool_name, args)
        existing = db.get_tool_call(conn, tool_call_id)
        if existing is None:
            db.insert_tool_call(conn, tool_call_id, thread_id, tool_name, args, "pending_approval")
        elif existing["status"] in ("executed", "rejected"):
            return {**existing["result"], "tool_call_id": tool_call_id, "replayed": True}

        human = interrupt({"tool_call_id": tool_call_id, "tool_name": tool_name, "args": args})
        decision = human if isinstance(human, ApprovalDecision) else ApprovalDecision.model_validate(human)

        # Re-check after resume -- closes the window a concurrent resolve could
        # otherwise land in between this interrupt() firing and it returning.
        existing = db.get_tool_call(conn, tool_call_id)
        if existing["status"] in ("executed", "rejected"):
            return {**existing["result"], "tool_call_id": tool_call_id, "replayed": True}

        if decision.decision != "approve":
            result = {"status": "rejected", "reason": decision.reason}
            db.update_tool_call(conn, tool_call_id, "rejected", reason=decision.reason, result=result)
            return {**result, "tool_call_id": tool_call_id, "replayed": False}
        try:
            result = impl(**args)
        except ToolExecutionError as exc:
            result = {"status": "rejected", "reason": f"tool_execution_error: {exc}"}
            db.update_tool_call(conn, tool_call_id, "rejected", reason=str(exc), result=result)
            return {**result, "tool_call_id": tool_call_id, "replayed": False}
        db.update_tool_call(conn, tool_call_id, "executed", reason=decision.reason, result=result)
        return {**result, "tool_call_id": tool_call_id, "replayed": False}

    @tool
    def issue_refund(charge_ids: list[str], amount_usd: float, config: RunnableConfig) -> dict:
        """Refund the customer for the given charges. Calling this tool does not
        refund anything by itself -- it pauses for a human approval decision
        first, and resolving the same call twice replays the stored result
        instead of refunding twice."""
        thread_id = config["configurable"]["thread_id"]
        return _idempotent_side_effect("issue_refund", _issue_refund_impl, thread_id,
                                        {"charge_ids": charge_ids, "amount_usd": amount_usd})

    @tool
    def open_incident_or_page_oncall(summary: str, severity: str, config: RunnableConfig) -> dict:
        """Page on-call / open an incident. Calling this tool does not page
        anyone by itself -- it pauses for a human approval decision first."""
        thread_id = config["configurable"]["thread_id"]
        return _idempotent_side_effect("open_incident_or_page_oncall", _open_incident_impl, thread_id,
                                        {"summary": summary, "severity": severity})

    tools = [issue_refund, open_incident_or_page_oncall]
    tools_by_name = {t.name: t for t in tools}
    bound_llm = (llm or make_llm_client(settings.OPENAI_MODEL)).bind_tools(tools)

    decider_prompt = (
        "You triage support tickets. If the ticket describes charges that should be "
        "refunded, call issue_refund. If it describes a live incident/outage needing "
        "on-call attention, call open_incident_or_page_oncall. If neither applies, "
        "respond in plain text instead -- do not call a tool."
    )

    def decider(state: DeciderState) -> dict:
        history = state["messages"]
        if not history or not isinstance(history[0], SystemMessage):
            history = [SystemMessage(content=decider_prompt)] + list(history)
        response = bound_llm.invoke(history)
        return {"messages": [response]}

    def route(state: DeciderState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    def tool_node(state: DeciderState, config: RunnableConfig) -> dict:
        # Hand-rolled instead of langgraph.prebuilt.ToolNode, same reasoning as
        # before: keeps the interrupt()-propagation mechanism transparent.
        last = state["messages"][-1]
        outputs = []
        for tc in last.tool_calls:
            tool_fn = tools_by_name[tc["name"]]
            result = tool_fn.invoke(tc["args"], config=config)
            outputs.append(ToolMessage(content=str(result), tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": outputs}

    graph = StateGraph(DeciderState)
    graph.add_node("decider", decider)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("decider")
    graph.add_conditional_edges("decider", route, {"tools": "tools", END: END})
    graph.add_edge("tools", END)  # single-shot for this experiment -- no loop back to decider

    return graph.compile(checkpointer=checkpointer)


def resolve(graph, conn, config: dict, tool_call_id: str, decision: ApprovalDecision):
    """The experiment's equivalent of agents.runner.Runner._resolve(): check
    persisted status BEFORE touching the graph at all. A tool_call already
    executed/rejected is replayed straight from storage -- the graph's resume
    is never invoked a second time, the same way a duplicate POST /approve
    never reaches dispatch_tool_call() in production."""
    existing = db.get_tool_call(conn, tool_call_id)
    if existing and existing["status"] in ("executed", "rejected"):
        return {"replayed": True, "result": existing["result"]}
    state = graph.invoke(Command(resume=decision), config)
    return {"replayed": False, "state": state}
