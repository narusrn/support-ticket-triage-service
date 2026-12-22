# Experiment: interrupt() inside a real bound tool

**Question**: `agents/tools.py`'s `issue_refund`/`open_incident_or_page_oncall`
are plain functions — never `@tool`-decorated, never bound to an LLM. Could they
be real tools instead, with `interrupt()` called from inside the tool body, same
as LangGraph's standard human-in-the-loop pattern?

**Answer**: yes, mechanically — verified against the real model in
`run_experiment.py`, now 5/5 cases including idempotency (v2):
approve → real mock refund result, reject → rejected status with no mock
execution, non-actionable ticket → no tool call/no interrupt at all, and a
**duplicate approve on an already-resolved tool_call_id → replays the stored
result, does not refund a second time**. `graph.py` reuses `agents.tools`'
actual mock business logic and `storage.db`'s real `tool_calls` table (the
same schema `dispatch_tool_call()` uses), so this is a fair, apples-to-apples
comparison — not a strawman missing a feature production gets for free.

**v1 → v2**: the first pass of this experiment had no idempotency at all —
asked "but couldn't that just be added?" and yes, it could, and now is. The
fix (`_idempotent_side_effect()` in `graph.py`, `resolve()` as the
`Runner._resolve()`-equivalent caller) isn't large. The interesting finding
survives the fix anyway — see "Verdict" below: it's not about whether
idempotency *can* be added, it's about where the responsibility for adding it
correctly, every time, for every future tool, ends up living.

## What's different from `agents/orchestrator.py`'s design

| | Production (`await_tool_approval`) | This experiment |
|---|---|---|
| Can the model's own output represent "call issue_refund"? | **No** — `action_decider` only ever writes a `tool_name` *string* into a structured-output field. There is no `.bind_tools()` anywhere near a side-effecting tool. | **Yes** — `issue_refund` is bound via `.bind_tools()`; the model's `tool_calls` can name it directly. |
| What enforces the approval gate? | A structural gap: no code path anywhere maps "model output" → "function execution" in one hop. `dispatch_tool_call()` is the *only* place that can invoke the mock function, and it's only ever reached after `interrupt()` resolves to `approve`. | `interrupt()` being the first line of the tool's own body. Safety holds *as long as that line is never removed or skipped* — a property of each tool's implementation, not of the graph's structure. |
| Where does idempotency live? | `dispatch_tool_call()` — one centralized check (`status in ("executed", "rejected") → return the stored result`) shared by every side-effecting tool, reached via exactly one call path. | (v2) `_idempotent_side_effect()` — functionally the same check, same `tool_calls` table. But each `@tool` function has to *choose* to route through it; nothing in the graph's shape forces that the way `dispatch_tool_call()` being the sole path to execution does in production. |
| Extra side-effecting tool added later | Add a `.md` prompt describing it + a dict entry in `SIDE_EFFECTING_TOOL_IMPLS` — the approval gate *and* idempotency apply automatically, nothing new to remember. | Must remember to: (1) call `_idempotent_side_effect()` instead of the mock function directly, (2) accept `config: RunnableConfig` to get `thread_id`. Skip either and the new tool silently loses the safety net — nothing fails loudly, it just isn't protected. |

## Verdict

Both are real, working designs — this isn't "the experiment was wrong," and v2
proves idempotency isn't some exotic requirement unique to the production
shape; it's a normal feature that can be, and was, added here too in about 30
lines. The gap that survives adding it is narrower than it first looked, but
real: production's safety properties (no model-representable tool call at all,
*and* idempotency) are both reached by *removing a choice* — there is exactly
one path to execution, full stop, so there is nothing for a future contributor
to forget. This experiment's safety properties are both reached by *adding
discipline* — call `interrupt()` first, route through
`_idempotent_side_effect()`, remember both, every time, for every tool anyone
adds from here on. The bound-tool design isn't unsafe; it just keeps the safety
contingent on everyone who touches it later doing the same two things right,
rather than making doing them wrong structurally unreachable.

**Not promoted to production** — this stays here as a documented alternative,
consistent with `WRITEUP.md` §2's "enforced in code, not prompted" reasoning:
the current design is the stronger one for exactly the reason that made it
worth a side-by-side comparison.

Run it yourself: `python experiments/tool_interrupt/run_experiment.py` (makes
real OpenAI calls — not part of `pytest`, deliberately not named `test_*.py`
so the main suite never picks it up or spends a request on it).
