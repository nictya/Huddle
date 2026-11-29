"""The planning agent.

Flow for one request:
1. Build context (memories, hard limits, retrieved venues) within a token budget.
2. Let Claude call tools (search venues, read a member's memory) for a few steps.
3. Claude must finish by calling `submit_plan`, whose input schema is the Plan model.
4. The plan is checked in code. If it breaks a rule the errors go back to the model once.
5. If the model still fails, or the API keeps erroring, a plan is built from search alone.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from .context import GroupLimits, build_context
from .llm import LLMClient
from .memory import MemoryStore
from .models import Plan, PlanOption, PlanRequest
from .retrieval import VenueIndex

SYSTEM = """You plan real-life meetups for groups of friends.
Pick places that fit everyone. Respect the hard limits exactly.
Only suggest venues by the ids you were given or found with search_venues. Never make up a place.
If something important is unclear, still give your best plan and put the question in open_questions.
Finish by calling submit_plan."""

def _inline_refs(schema: dict) -> dict:
    """Replace $ref pointers with the actual definitions so the tool schema is flat."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


TOOLS = [
    {
        "name": "search_venues",
        "description": "Search the venue list. Group budget and food limits are applied automatically.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "area": {"type": "string", "description": "Optional area like 'Cyber City'"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_member_memory",
        "description": "Everything saved about one group member.",
        "input_schema": {
            "type": "object",
            "properties": {"user_id": {"type": "string"}},
            "required": ["user_id"],
        },
    },
    {
        "name": "submit_plan",
        "description": "Submit the final plan. Call this exactly once at the end.",
        "input_schema": _inline_refs(Plan.model_json_schema()),
    },
]


@dataclass
class Trace:
    steps: list[str] = field(default_factory=list)
    tool_calls: int = 0
    repairs: int = 0
    api_errors: int = 0
    fallback_reason: str | None = None
    context_tokens: int = 0
    dropped_context: list[str] = field(default_factory=list)


def check_plan(plan: Plan, limits: GroupLimits, index: VenueIndex, day: str | None) -> list[str]:
    errors = []
    for opt in plan.options:
        v = index.by_id.get(opt.venue_id)
        if v is None:
            errors.append(f"{opt.venue_id} is not a real venue id")
            continue
        if limits.max_budget and v.price_per_person > limits.max_budget:
            errors.append(f"{v.name} costs {v.price_per_person} which is over the limit of {limits.max_budget}")
        if limits.veg_only and not v.veg_friendly:
            errors.append(f"{v.name} is not veg friendly")
        if day and v.open_days and day.lower()[:3] not in [d.lower()[:3] for d in v.open_days]:
            errors.append(f"{v.name} is closed on {day}")
    if len({o.venue_id for o in plan.options}) < len(plan.options):
        errors.append("the same venue is listed twice")
    return errors


class Planner:
    def __init__(
        self,
        llm: LLMClient,
        store: MemoryStore,
        index: VenueIndex,
        max_steps: int = 5,
        max_repairs: int = 1,
        api_retries: int = 2,
        backoff: float = 1.0,
    ):
        self.llm, self.store, self.index = llm, store, index
        self.max_steps, self.max_repairs = max_steps, max_repairs
        self.api_retries, self.backoff = api_retries, backoff

    def _call(self, trace: Trace, **kwargs):
        for attempt in range(self.api_retries + 1):
            try:
                return self.llm.create(**kwargs)
            except Exception as exc:  # network, rate limit, overload
                trace.api_errors += 1
                trace.steps.append(f"api error: {exc}")
                if attempt == self.api_retries:
                    raise
                time.sleep(self.backoff * (2**attempt))

    def _run_tool(self, name: str, args: dict, limits: GroupLimits, day: str | None) -> str:
        if name == "search_venues":
            hits = self.index.search(
                args.get("query", ""),
                k=5,
                max_price=limits.max_budget,
                veg_only=limits.veg_only,
                day=day,
                area=args.get("area"),
            )
            if not hits:
                return "No venues match. Try a broader query or no area."
            return "\n".join(f"[{v.id}] {v.name} ({v.kind}, {v.area}) ~{v.price_per_person}/person" for v, _ in hits)
        if name == "get_member_memory":
            items = self.store.all(args.get("user_id", ""))
            return "\n".join(f"- {m.text}" for m in items) or "Nothing saved for this user."
        return f"Unknown tool {name}"

    def fallback(self, req: PlanRequest, limits: GroupLimits, reason: str) -> Plan:
        hits = self.index.search(req.ask, k=3, max_price=limits.max_budget, veg_only=limits.veg_only, day=req.day)
        if not hits:
            hits = [(v, 0.0) for v in self.index.venues if (not limits.veg_only or v.veg_friendly)][:1]
        return Plan(
            summary="Here are a few places that match your group's limits.",
            options=[
                PlanOption(venue_id=v.id, venue_name=v.name, why_it_fits="Matches the search and your limits",
                           est_cost_per_person=v.price_per_person)
                for v, _ in hits
            ],
            open_questions=[f"(auto plan: {reason})"],
            used_fallback=True,
        )

    def plan(self, req: PlanRequest) -> tuple[Plan, Trace]:
        trace = Trace()
        ctx = build_context(req, self.store, self.index)
        trace.context_tokens, trace.dropped_context = ctx.tokens, ctx.dropped
        messages: list[dict] = [{"role": "user", "content": ctx.text}]
        repairs = 0

        for step in range(self.max_steps):
            last = step == self.max_steps - 1
            choice = {"type": "tool", "name": "submit_plan"} if last else {"type": "any"}
            try:
                reply = self._call(trace, system=SYSTEM, messages=messages, tools=TOOLS, tool_choice=choice)
            except Exception as exc:
                trace.fallback_reason = f"model unavailable ({type(exc).__name__})"
                return self.fallback(req, ctx.limits, trace.fallback_reason), trace

            messages.append({"role": "assistant", "content": [_to_api(b) for b in reply.blocks]})
            results = []
            for b in reply.blocks:
                if b.type == "text" and b.text.strip():
                    trace.steps.append(f"model: {b.text.strip()[:160]}")
                if b.type != "tool_use":
                    continue
                trace.tool_calls += 1
                if b.name == "submit_plan":
                    picks = [o.get("venue_id", "?") for o in b.input.get("options", []) if isinstance(o, dict)]
                    trace.steps.append(f"tool submit_plan -> {', '.join(picks) or 'no options'}")
                else:
                    trace.steps.append(f"tool {b.name} {json.dumps(b.input)[:120]}")
                if b.name != "submit_plan":
                    results.append(_result(b.id, self._run_tool(b.name, b.input, ctx.limits, req.day)))
                    continue
                try:
                    plan = Plan.model_validate(b.input)
                    errors = check_plan(plan, ctx.limits, self.index, req.day)
                    for opt in plan.options:
                        if opt.venue_id in self.index.by_id:
                            v = self.index.by_id[opt.venue_id]
                            opt.venue_name, opt.est_cost_per_person = v.name, v.price_per_person
                except ValidationError as exc:
                    errors = [f"schema error: {e['loc']} {e['msg']}" for e in exc.errors()]
                if not errors:
                    return plan, trace
                trace.steps.append(f"plan rejected: {errors}")
                if repairs >= self.max_repairs:
                    trace.fallback_reason = "plan broke the rules after a repair attempt"
                    return self.fallback(req, ctx.limits, trace.fallback_reason), trace
                repairs += 1
                trace.repairs += 1
                results.append(_result(b.id, "Fix these and submit again:\n- " + "\n- ".join(errors), is_error=True))

            if not results:
                messages.append({"role": "user", "content": "Use a tool or call submit_plan."})
            else:
                messages.append({"role": "user", "content": results})

        trace.fallback_reason = "ran out of steps"
        return self.fallback(req, ctx.limits, trace.fallback_reason), trace


def _to_api(b) -> dict:
    if b.type == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    return {"type": "text", "text": b.text}


def _result(tool_id: str, content: str, is_error: bool = False) -> dict:
    out = {"type": "tool_result", "tool_use_id": tool_id, "content": content}
    if is_error:
        out["is_error"] = True
    return out
