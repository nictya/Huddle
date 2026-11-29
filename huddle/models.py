from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["food", "budget", "activity", "time", "location", "other"]


class MemoryItem(BaseModel):
    user_id: str
    text: str
    category: Category = "other"
    key: str | None = Field(
        default=None,
        description="Stable slot like 'diet' or 'max_budget'. A new item with the same key replaces the old one.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Venue(BaseModel):
    id: str
    name: str
    area: str
    kind: str
    price_per_person: int
    veg_friendly: bool
    tags: list[str] = []
    open_days: list[str] = []
    description: str


class PlanRequest(BaseModel):
    group: list[str] = Field(min_length=1, description="User ids of everyone in the group")
    ask: str = Field(description="What the group wants, in their own words")
    day: str | None = None


class PlanOption(BaseModel):
    venue_id: str
    venue_name: str
    why_it_fits: str
    est_cost_per_person: int


class Plan(BaseModel):
    summary: str
    options: list[PlanOption] = Field(min_length=1, max_length=3)
    open_questions: list[str] = []
    used_fallback: bool = False
