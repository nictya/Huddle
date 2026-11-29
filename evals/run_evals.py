"""Runs the planner on fixed scenarios and scores the results.

    python -m evals.run_evals            # uses Claude (needs ANTHROPIC_API_KEY)
    python -m evals.run_evals --offline  # naive baseline, no API key, checks the harness

Each case is scored on:
- rules_ok: every option is a real venue, in budget, veg if needed, open that day
- on_topic: at least one option has a tag the case expects
- no_fallback: the model produced the plan itself
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from huddle.agent import Planner, check_plan
from huddle.context import group_limits
from huddle.llm import Block, Reply, ScriptedClient
from huddle.memory import MemoryStore
from huddle.models import MemoryItem, PlanRequest
from huddle.retrieval import VenueIndex

ROOT = Path(__file__).resolve().parent.parent


def naive_model(messages):
    """Baseline: submit the first two venue ids that appear in the context."""
    ids = re.findall(r"\[(v\d+)\]", messages[0]["content"])[:2] or ["v12"]
    return Reply(blocks=[Block(type="tool_use", id="naive", name="submit_plan", input={
        "summary": "Baseline pick",
        "options": [{"venue_id": i, "venue_name": i, "why_it_fits": "top search hit", "est_cost_per_person": 0} for i in ids],
    })])


def run(offline: bool) -> dict:
    index = VenueIndex.from_file(ROOT / "data" / "venues.json")
    cases = json.loads((ROOT / "evals" / "cases.json").read_text())
    rows = []
    for case in cases:
        store = MemoryStore()
        for user, items in case["memories"].items():
            for m in items:
                store.add(MemoryItem(user_id=user, **m))
        req = PlanRequest(**case["request"])
        if offline:
            llm = ScriptedClient(naive_model)
        else:
            from huddle.llm import ClaudeClient

            llm = ClaudeClient()
        start = time.time()
        plan, trace = Planner(llm, store, index).plan(req)
        limits = group_limits({u: store.all(u) for u in req.group})
        tags = {t for o in plan.options if o.venue_id in index.by_id for t in index.by_id[o.venue_id].tags}
        rows.append({
            "case": case["name"],
            "rules_ok": not check_plan(plan, limits, index, req.day),
            "on_topic": bool(tags & set(case["expect_tags"])),
            "no_fallback": not plan.used_fallback,
            "tool_calls": trace.tool_calls,
            "repairs": trace.repairs,
            "seconds": round(time.time() - start, 2),
            "picked": [o.venue_id for o in plan.options],
        })

    def rate(key):
        return round(sum(r[key] for r in rows) / len(rows), 2)

    summary = {"mode": "offline baseline" if offline else os.getenv("HUDDLE_MODEL", "claude-sonnet-5-5"),
               "cases": len(rows), "rules_ok": rate("rules_ok"), "on_topic": rate("on_topic"),
               "no_fallback": rate("no_fallback")}
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = run(args.offline or not os.getenv("ANTHROPIC_API_KEY"))
    for r in result["rows"]:
        marks = " ".join(k for k in ("rules_ok", "on_topic", "no_fallback") if not r[k])
        print(f"{'PASS' if not marks else 'FAIL'}  {r['case']:<36} picked={r['picked']} {('missed: ' + marks) if marks else ''}")
    print(json.dumps(result["summary"], indent=2))
    (ROOT / "evals" / "last_run.json").write_text(json.dumps(result, indent=2))
