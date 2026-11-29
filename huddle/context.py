"""Builds what the model sees for one planning request.

Hard limits that come from memory (budget, food) are worked out in code, not left
for the model to infer. Then sections are added in priority order and the lowest
priority ones are cut first when the token budget runs out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .memory import MemoryStore
from .models import MemoryItem, PlanRequest
from .retrieval import VenueIndex


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class GroupLimits:
    max_budget: int | None = None
    veg_only: bool = False
    notes: list[str] = field(default_factory=list)


def group_limits(memories: dict[str, list[MemoryItem]]) -> GroupLimits:
    limits = GroupLimits()
    for user, items in memories.items():
        for m in items:
            if m.key == "max_budget":
                found = re.search(r"\d+", m.text.replace(",", ""))
                if found:
                    amount = int(found.group())
                    if limits.max_budget is None or amount < limits.max_budget:
                        limits.max_budget = amount
                        limits.notes.append(f"budget capped at {amount} by {user}")
            if m.key == "diet" and re.search(r"\bveg(etarian|an)?\b", m.text.lower()) and "non" not in m.text.lower():
                limits.veg_only = True
                limits.notes.append(f"veg only because of {user}")
    return limits


@dataclass
class BuiltContext:
    text: str
    limits: GroupLimits
    venue_ids: list[str]
    dropped: list[str]
    tokens: int


def build_context(
    req: PlanRequest,
    store: MemoryStore,
    index: VenueIndex,
    token_budget: int = 1200,
    venues_k: int = 6,
) -> BuiltContext:
    memories = {u: store.relevant(u, req.ask) for u in req.group}
    limits = group_limits({u: store.all(u) for u in req.group})

    hard = ["Hard limits (must be respected):"]
    hard.append(f"- max spend per person: {limits.max_budget}" if limits.max_budget else "- no budget limit on file")
    hard.append("- every option must be veg friendly" if limits.veg_only else "- no food restriction on file")
    if req.day:
        hard.append(f"- must be open on {req.day}")

    sections: list[tuple[str, str]] = [
        ("ask", f"Group: {', '.join(req.group)}\nWhat they want: {req.ask}"),
        ("limits", "\n".join(hard)),
    ]
    for user, items in memories.items():
        if items:
            lines = "\n".join(f"- {m.text}" for m in items)
            sections.append((f"memory:{user}", f"What we know about {user}:\n{lines}"))

    hits = index.search(req.ask, k=venues_k, max_price=limits.max_budget, veg_only=limits.veg_only, day=req.day)
    venue_ids = []
    for v, _ in hits:
        venue_ids.append(v.id)
        sections.append(
            (f"venue:{v.id}", f"[{v.id}] {v.name} ({v.kind}, {v.area}) ~{v.price_per_person}/person. {v.description}")
        )

    def assemble() -> str:
        text = "\n\n".join(s for _, s in sections)
        if venue_ids:
            text += "\n\nThese venues came from search. Use search_venues if none fit."
        return text

    # Cut from the end (lowest ranked venues, then memories) until it fits. Ask and limits always stay.
    dropped = []
    while est_tokens(assemble()) > token_budget and len(sections) > 2:
        name, _ = sections.pop()
        dropped.append(name)
        if name.startswith("venue:"):
            venue_ids.remove(name.split(":", 1)[1])

    text = assemble()
    return BuiltContext(text=text, limits=limits, venue_ids=venue_ids, dropped=dropped, tokens=est_tokens(text))
