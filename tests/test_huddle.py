from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from huddle.agent import Planner, check_plan
from huddle.api import create_app
from huddle.context import build_context, group_limits
from huddle.llm import Block, Reply, ScriptedClient
from huddle.memory import MemoryStore
from huddle.models import MemoryItem, Plan, PlanOption, PlanRequest
from huddle.retrieval import VenueIndex

DATA = Path(__file__).resolve().parent.parent / "data" / "venues.json"


@pytest.fixture
def index():
    return VenueIndex.from_file(DATA)


@pytest.fixture
def store():
    s = MemoryStore()
    s.add(MemoryItem(user_id="aman", text="Vegetarian", category="food", key="diet"))
    s.add(MemoryItem(user_id="aman", text="Can spend up to 800 per person", category="budget", key="max_budget"))
    s.add(MemoryItem(user_id="riya", text="Loves board games and puzzles", category="activity"))
    return s


def submit(options, call_id="t1"):
    return Reply(
        blocks=[Block(type="tool_use", id=call_id, name="submit_plan", input={
            "summary": "Plan",
            "options": [
                {"venue_id": vid, "venue_name": "x", "why_it_fits": "fits", "est_cost_per_person": 100}
                for vid in options
            ],
        })],
        stop_reason="tool_use",
    )


# memory

def test_keyed_memory_replaces_old_value(store):
    store.add(MemoryItem(user_id="aman", text="Eats everything now", category="food", key="diet"))
    texts = [m.text for m in store.all("aman")]
    assert "Vegetarian" not in texts and "Eats everything now" in texts


def test_memory_is_trimmed_oldest_unkeyed_first():
    s = MemoryStore(max_items=3)
    s.add(MemoryItem(user_id="u", text="budget 500", category="budget", key="max_budget"))
    for i in range(4):
        s.add(MemoryItem(user_id="u", text=f"note {i}"))
    texts = [m.text for m in s.all("u")]
    assert len(texts) == 3
    assert "budget 500" in texts and "note 0" not in texts


def test_relevant_memories_rank_by_ask():
    s = MemoryStore()
    for t in ["likes jazz", "hates crowds", "plays chess", "into pottery and clay", "reads sci fi", "morning person"]:
        s.add(MemoryItem(user_id="u", text=t))
    top = [m.text for m in s.relevant("u", "pottery workshop with clay", limit=2)]
    assert "into pottery and clay" in top


# context

def test_group_limits_use_strictest_member(store):
    store.add(MemoryItem(user_id="riya", text="max 1,500", category="budget", key="max_budget"))
    limits = group_limits({u: store.all(u) for u in ["aman", "riya"]})
    assert limits.max_budget == 800 and limits.veg_only


def test_non_veg_is_not_read_as_veg():
    limits = group_limits({"u": [MemoryItem(user_id="u", text="non veg lover", key="diet")]})
    assert not limits.veg_only


def test_context_respects_token_budget(store, index):
    req = PlanRequest(group=["aman", "riya"], ask="something fun with games")
    small = build_context(req, store, index, token_budget=150)
    assert small.tokens <= 150 or not small.venue_ids
    assert "Hard limits" in small.text and "something fun" in small.text
    assert any(d.startswith("venue:") for d in small.dropped)


def test_context_only_retrieves_allowed_venues(store, index):
    ctx = build_context(PlanRequest(group=["aman"], ask="dinner"), store, index)
    for vid in ctx.venue_ids:
        v = index.by_id[vid]
        assert v.veg_friendly and v.price_per_person <= 800


# plan checks

def test_check_plan_catches_made_up_and_over_budget(store, index):
    limits = group_limits({"aman": store.all("aman")})
    plan = Plan(summary="s", options=[
        PlanOption(venue_id="v99", venue_name="Fake", why_it_fits="", est_cost_per_person=1),
        PlanOption(venue_id="v02", venue_name="Ember", why_it_fits="", est_cost_per_person=1),
    ])
    errors = check_plan(plan, limits, index, None)
    assert any("not a real venue" in e for e in errors)
    assert any("over the limit" in e for e in errors)
    assert any("not veg friendly" in e for e in errors)


def test_check_plan_catches_closed_day(index):
    plan = Plan(summary="s", options=[PlanOption(venue_id="v09", venue_name="Quiz", why_it_fits="", est_cost_per_person=1)])
    assert any("closed" in e for e in check_plan(plan, group_limits({}), index, "Saturday"))


# agent

def test_agent_uses_tool_then_submits(store, index):
    llm = ScriptedClient([
        Reply(blocks=[Block(type="tool_use", id="s1", name="search_venues", input={"query": "board games"})]),
        submit(["v01", "v12"]),
    ])
    plan, trace = Planner(llm, store, index).plan(PlanRequest(group=["aman", "riya"], ask="games night"))
    assert [o.venue_id for o in plan.options] == ["v01", "v12"]
    assert not plan.used_fallback and trace.tool_calls == 2
    tool_result = llm.calls[1]["messages"][-1]["content"][0]
    assert "Second Shelf" in tool_result["content"]


def test_agent_repairs_bad_plan(store, index):
    llm = ScriptedClient([submit(["v02"]), submit(["v04"], call_id="t2")])
    plan, trace = Planner(llm, store, index).plan(PlanRequest(group=["aman"], ask="dinner"))
    assert plan.options[0].venue_id == "v04"
    assert trace.repairs == 1
    feedback = llm.calls[1]["messages"][-1]["content"][0]
    assert feedback["is_error"] and "not veg friendly" in feedback["content"]


def test_agent_falls_back_after_failed_repair(store, index):
    llm = ScriptedClient([submit(["v02"]), submit(["v08"], call_id="t2")])
    plan, trace = Planner(llm, store, index).plan(PlanRequest(group=["aman"], ask="dinner"))
    assert plan.used_fallback and "repair" in trace.fallback_reason
    assert all(index.by_id[o.venue_id].veg_friendly for o in plan.options)


def test_agent_retries_api_errors_then_succeeds(store, index):
    llm = ScriptedClient([RuntimeError("overloaded"), submit(["v04"])])
    plan, trace = Planner(llm, store, index, backoff=0).plan(PlanRequest(group=["aman"], ask="dinner"))
    assert not plan.used_fallback and trace.api_errors == 1


def test_agent_falls_back_when_api_is_down(store, index):
    llm = ScriptedClient([RuntimeError("down")] * 3)
    plan, trace = Planner(llm, store, index, backoff=0).plan(PlanRequest(group=["aman"], ask="dinner"))
    assert plan.used_fallback and "unavailable" in trace.fallback_reason


def test_last_step_forces_submit(store, index):
    search = Reply(blocks=[Block(type="tool_use", id="s", name="search_venues", input={"query": "x"})])
    llm = ScriptedClient([search, search, submit(["v04"])])
    Planner(llm, store, index, max_steps=3).plan(PlanRequest(group=["aman"], ask="dinner"))
    assert llm.calls[-1]["tool_choice"] == {"type": "tool", "name": "submit_plan"}


# api

def test_api_flow(store, index):
    llm = ScriptedClient(lambda messages: submit(["v12"]))
    client = TestClient(create_app(Planner(llm, MemoryStore(), index)))
    assert client.post("/users/neha/memories", json={"text": "Vegan", "category": "food", "key": "diet"}).status_code == 201
    assert client.get("/users/neha/memories").json()[0]["text"] == "Vegan"
    body = client.post("/plan", json={"group": ["neha"], "ask": "cheap chai"}).json()
    assert body["plan"]["options"][0]["venue_id"] == "v12"
    assert body["fallback_reason"] is None


# fit and demo mode

def test_fit_scores_follow_memories(store, index):
    from huddle.fit import explain

    plan = Plan(summary="s", options=[
        PlanOption(venue_id="v01", venue_name="", why_it_fits="", est_cost_per_person=0),
        PlanOption(venue_id="v02", venue_name="", why_it_fits="", est_cost_per_person=0),
    ])
    fits = {f.venue_id: f for f in explain(plan, ["aman", "riya"], store, index)}
    riya_board = next(m for m in fits["v01"].members if m.user == "riya")
    assert any("board games" in r for r in riya_board.reasons)
    aman_grill = next(m for m in fits["v02"].members if m.user == "aman")
    assert "not veg friendly" in aman_grill.concerns
    assert fits["v01"].group_score > fits["v02"].group_score


def test_demo_client_walks_tool_loop(store, index):
    from huddle.llm import DemoClient

    plan, trace = Planner(DemoClient(), store, index).plan(PlanRequest(group=["aman", "riya"], ask="board games night"))
    assert not plan.used_fallback and trace.tool_calls == 2
    assert all(index.by_id[o.venue_id].veg_friendly for o in plan.options)
    assert plan.options[0].est_cost_per_person == index.by_id[plan.options[0].venue_id].price_per_person


def test_api_plan_includes_fit_and_clear(index):
    from huddle.llm import DemoClient

    client = TestClient(create_app(Planner(DemoClient(), MemoryStore(), index), mode="demo"))
    assert client.get("/health").json()["mode"] == "demo"
    client.post("/users/zoya/memories", json={"text": "Loves karaoke", "category": "activity"})
    body = client.post("/plan", json={"group": ["zoya"], "ask": "karaoke night"}).json()
    assert body["fit"] and body["steps"]
    assert client.delete("/users/zoya/memories").status_code == 204
    assert client.get("/users/zoya/memories").json() == []
