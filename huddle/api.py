from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import Planner
from .fit import OptionFit, explain
from .memory import MemoryStore
from .models import Category, MemoryItem, Plan, PlanRequest, Venue
from .retrieval import VenueIndex

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "venues.json"
STATIC = HERE / "static"


class NewMemory(BaseModel):
    text: str
    category: Category = "other"
    key: str | None = None


class PlanResponse(BaseModel):
    plan: Plan
    fit: list[OptionFit]
    steps: list[str]
    tool_calls: int
    repairs: int
    fallback_reason: str | None
    context_tokens: int
    dropped_context: list[str]


def default_planner() -> tuple[Planner, str]:
    store = MemoryStore(os.getenv("HUDDLE_DB", "huddle.db"))
    index = VenueIndex.from_file(DATA)
    if os.getenv("ANTHROPIC_API_KEY"):
        from .llm import ClaudeClient

        client = ClaudeClient()
        return Planner(client, store, index), client.model
    from .llm import DemoClient

    return Planner(DemoClient(), store, index, backoff=0), "demo"


def create_app(planner: Planner | None = None, mode: str = "test") -> FastAPI:
    if planner is None:
        planner, mode = default_planner()
    app = FastAPI(title="Huddle")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "mode": mode}

    @app.get("/venues")
    def venues() -> list[Venue]:
        return planner.index.venues

    @app.post("/users/{user_id}/memories", status_code=201)
    def add_memory(user_id: str, body: NewMemory) -> dict:
        planner.store.add(MemoryItem(user_id=user_id, **body.model_dump()))
        return {"ok": True}

    @app.get("/users/{user_id}/memories")
    def list_memories(user_id: str) -> list[MemoryItem]:
        return planner.store.all(user_id)

    @app.delete("/users/{user_id}/memories", status_code=204)
    def clear_memories(user_id: str) -> None:
        planner.store.clear(user_id)

    @app.post("/plan", response_model=PlanResponse)
    def make_plan(req: PlanRequest) -> PlanResponse:
        plan, trace = planner.plan(req)
        return PlanResponse(
            plan=plan,
            fit=explain(plan, req.group, planner.store, planner.index),
            steps=trace.steps,
            tool_calls=trace.tool_calls,
            repairs=trace.repairs,
            fallback_reason=trace.fallback_reason,
            context_tokens=trace.context_tokens,
            dropped_context=trace.dropped_context,
        )

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/", include_in_schema=False)
        def home() -> FileResponse:
            return FileResponse(STATIC / "index.html")

    return app
