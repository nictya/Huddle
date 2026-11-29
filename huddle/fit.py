"""Explains how well each option fits each person in the group.

This is done in code from saved memories, not by the model, so the numbers on
screen are always traceable to something a user actually told us.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from .context import group_limits
from .memory import MemoryStore
from .models import Plan, Venue
from .retrieval import VenueIndex

WORD = re.compile(r"[a-z]+")
STOP = {"the", "and", "a", "an", "to", "of", "in", "at", "with", "for", "on", "likes", "loves", "into", "is", "be",
        "her", "his", "their", "things", "places", "can", "per", "person", "up", "this", "month", "now", "not", "being"}


class MemberFit(BaseModel):
    user: str
    score: int
    reasons: list[str]
    concerns: list[str]


class OptionFit(BaseModel):
    venue_id: str
    group_score: int
    members: list[MemberFit]


def _words(text: str) -> set[str]:
    words = {w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 2}
    # crude stemming so "games" matches "game" and "puzzles" matches "puzzle"
    return words | {w[:-1] for w in words if w.endswith("s")}


def _member_fit(user: str, venue: Venue, store: MemoryStore) -> MemberFit:
    items = store.all(user)
    limits = group_limits({user: items})
    score, reasons, concerns = 60, [], []

    if limits.max_budget is not None:
        if venue.price_per_person <= limits.max_budget:
            score += 10
            reasons.append(f"within their {limits.max_budget} budget")
        else:
            score -= 40
            concerns.append(f"over their {limits.max_budget} budget")
    if limits.veg_only:
        if venue.veg_friendly:
            score += 10
            reasons.append("veg friendly")
        else:
            score -= 40
            concerns.append("not veg friendly")

    venue_words = _words(" ".join(venue.tags) + " " + venue.kind + " " + venue.description)
    for m in items:
        if m.key in ("diet", "max_budget"):
            continue
        overlap = _words(m.text) & venue_words
        negative = re.search(r"\b(bored|hates?|dislikes?|avoids?|not into|no )\b", m.text.lower())
        if overlap and negative:
            score -= 20
            concerns.append(f"clashes with \"{m.text}\"")
        elif overlap:
            score += 15
            reasons.append(f"matches \"{m.text}\"")
        elif "quiet" in m.text.lower() and "loud" in venue.tags:
            score -= 20
            concerns.append("can get loud")

    if not items:
        concerns.append("nothing saved about them yet")
    return MemberFit(user=user, score=max(0, min(100, score)), reasons=reasons[:3], concerns=concerns)


def explain(plan: Plan, group: list[str], store: MemoryStore, index: VenueIndex) -> list[OptionFit]:
    out = []
    for opt in plan.options:
        venue = index.by_id.get(opt.venue_id)
        if venue is None:
            continue
        members = [_member_fit(u, venue, store) for u in group]
        # The group is only as happy as its least happy member.
        out.append(OptionFit(venue_id=venue.id, group_score=min(m.score for m in members), members=members))
    return out
