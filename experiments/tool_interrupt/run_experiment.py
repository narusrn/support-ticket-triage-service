"""Runs graph.py against the REAL model to verify the interrupt-inside-a-tool
pattern actually works end to end, not just that it's written correctly --
including the idempotency fix (v2), proven with a real duplicate-approve case.

Deliberately NOT named test_*.py -- pytest's default discovery would otherwise
pick this up and make a real OpenAI call on every plain `pytest` run, breaking
this whole project's "pytest never touches the network" invariant.

Run: python experiments/tool_interrupt/run_experiment.py
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from langgraph.checkpoint.memory import InMemorySaver

from experiments.tool_interrupt.graph import ApprovalDecision, build_graph, resolve
from storage import db

DB_PATH = f"experiment_tool_interrupt_{uuid.uuid4().hex[:8]}.db"


def run_case(conn, name: str, ticket_text: str, approve: bool | None) -> str | None:
    """approve=True/False resolves a pending interrupt; approve=None expects
    the graph to finish with no interrupt at all. Returns the resolved
    tool_call_id (or None) so a later case can replay the same approval."""
    print(f"\n=== {name} ===")
    thread_id = f"exp_{name}"
    db.insert_conversation(conn, thread_id, "pending", {})
    graph = build_graph(conn, InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"messages": [{"role": "user", "content": ticket_text}]}, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        tool_call_id = payload["tool_call_id"]
        print("interrupted on:", payload["tool_name"], payload["args"], "| tool_call_id:", tool_call_id)
        assert approve is not None, f"{name}: expected no interrupt, but one happened"
        decision = ApprovalDecision(decision="approve" if approve else "reject", reason="experiment run")
        outcome = resolve(graph, conn, config, tool_call_id, decision)
        assert not outcome["replayed"], f"{name}: should not have been a replay on first resolve"
        tool_msg = outcome["state"]["messages"][-1]
        print("after resume:", tool_msg.content)
        if approve:
            assert "'status': 'succeeded'" in tool_msg.content or "'status': 'paged'" in tool_msg.content, \
                f"{name}: approved but no success result -- {tool_msg.content}"
        else:
            assert "'status': 'rejected'" in tool_msg.content, \
                f"{name}: rejected but tool result doesn't say so -- {tool_msg.content}"
        print(f"=== {name}: PASS ===")
        return tool_call_id

    assert approve is None, f"{name}: expected an interrupt (tool call), got none -- {result['messages'][-1].content!r}"
    print("no tool call, direct reply:", result["messages"][-1].content[:200])
    print(f"=== {name}: PASS ===")
    return None


def run_duplicate_approve_case(conn, tool_call_id: str) -> None:
    """The case the v1 experiment couldn't demonstrate: resolve() called a
    SECOND time for an already-executed tool_call_id must replay the stored
    refund_id, not run issue_refund() again -- same guarantee
    agents.runner.Runner._resolve()/dispatch_tool_call() give production,
    now proven here too, not just asserted in NOTES.md."""
    print("\n=== duplicate_approve (idempotency) ===")
    before = db.get_tool_call(conn, tool_call_id)
    decision = ApprovalDecision(decision="approve", reason="duplicate request -- should be a no-op")
    # graph/config don't matter here -- resolve() must short-circuit on the
    # persisted status before ever touching them.
    outcome = resolve(None, conn, None, tool_call_id, decision)
    after = db.get_tool_call(conn, tool_call_id)
    assert outcome["replayed"] is True, "duplicate approve should have been replayed, not re-executed"
    assert outcome["result"] == before["result"], "replayed result must match the original, byte for byte"
    assert after["result"] == before["result"], "a second resolve must not have mutated the stored result"
    print("second resolve() replayed:", outcome["result"])
    print("=== duplicate_approve: PASS (no second refund issued) ===")


if __name__ == "__main__":
    db.init_db(DB_PATH)
    conn = db.get_connection(DB_PATH)
    try:
        run_case(
            conn, "refund_approved",
            "I was charged $29.99 twice for the same upgrade, charge ids ch_1 and ch_2. Please refund the duplicate.",
            approve=True,
        )
        rejected_id = run_case(
            conn, "refund_rejected",
            "I was charged $29.99 twice for the same upgrade, charge ids ch_3 and ch_4. Please refund the duplicate.",
            approve=False,
        )
        run_case(
            conn, "non_actionable",
            "Hi, just wondering what features are included in the Pro plan?",
            approve=None,
        )
        approved_id = run_case(
            conn, "for_duplicate_test",
            "I was charged $29.99 twice for the same upgrade, charge ids ch_5 and ch_6. Please refund the duplicate.",
            approve=True,
        )
        run_duplicate_approve_case(conn, approved_id)

        print("\nAll cases passed, including idempotent duplicate-approve.")
    finally:
        conn.close()
        for suffix in ("", "-shm", "-wal"):
            Path(DB_PATH + suffix).unlink(missing_ok=True)
