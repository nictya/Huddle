<p align="center">
  <img src="assets/hero.gif" alt="Huddle: friends orbiting a meetup pin and coming together" width="100%">
</p>

# Huddle

An AI agent that plans real-life meetups for a group of friends. It remembers what each person likes, what they can spend and what they eat, then finds places that work for everyone instead of just the loudest person in the group chat.

Built with Claude tool use, FastAPI and SQLite. Runs in a demo mode with no API key, so anyone can try it.

<p align="center">
  <img src="assets/demo.gif" alt="Huddle demo: loading a group, asking for a plan and getting ranked options" width="100%">
</p>

## What it does

- **Remembers people.** Each friend has their own memory. A new diet or budget replaces the old one, so someone who stopped being vegetarian doesn't keep getting veg-only plans.
- **Plans for the whole group.** The lowest budget and any food limit apply to everyone. Venues closed on the chosen day are filtered out.
- **Shows why.** Every option gets a score per person with the reasons and concerns behind it. The group score is the score of the least happy member, so one person isn't quietly left out.
- **Shows its work.** The trace panel shows the context size, every tool call and any plan that was rejected and fixed.

![Huddle screenshot](assets/screenshot.png)

## How it works

![Architecture](assets/architecture.svg)

1. **Context builder.** Hard limits are worked out in code, not left for the model to guess. The most relevant memories for this ask and the best matching venues are added, and the whole thing is fitted into a token budget by dropping the least useful parts first.
2. **Agent loop.** Claude can call `search_venues` and `get_member_memory` for up to 5 steps. It must finish with `submit_plan`, whose input schema is the `Plan` model, so the answer is always structured JSON. The last step forces that call.
3. **Plan checks.** Every option is checked in code: is it a real venue, in budget, veg if needed, open that day and not listed twice. Prices are always taken from the venue data, never from the model.
4. **Repair and fallback.** A plan that breaks a rule goes back to Claude once with the exact errors. If it still fails, or the API is down after retries with backoff, Huddle builds a safe plan from search alone and says so.
5. **Fit scores.** Per-person scores are computed from saved memories, so every number on screen can be traced to something a friend actually said.

## Run it

```bash
pip install -r requirements.txt
uvicorn main:app --reload
# open http://localhost:8000 and click "Load sample friends"
```

Without a key it runs in demo mode. The same tool loop runs with a simple stand-in instead of Claude. To use Claude:

```bash
export ANTHROPIC_API_KEY=...
export HUDDLE_MODEL=claude-sonnet-5-5   # optional
uvicorn main:app --reload
```

### API

```bash
curl -X POST localhost:8000/users/aman/memories -H 'content-type: application/json' \
  -d '{"text": "Vegetarian", "category": "food", "key": "diet"}'

curl -X POST localhost:8000/plan -H 'content-type: application/json' \
  -d '{"group": ["aman", "riya"], "ask": "dinner after work", "day": "Friday"}'
```

`/plan` returns the plan, per-person fit, the agent's steps, tool call count, repairs, context size and any fallback reason. Full docs are at `/docs`.

## Tests and evals

```bash
pytest -q                              # 19 tests, no API key needed
python -m evals.run_evals              # scores Claude on 7 scenarios
python -m evals.run_evals --offline    # naive baseline that picks the top search hits
```

Each eval case checks three things: whether the plan follows every rule, whether it fits what was asked and whether the model produced it without falling back. The cases include traps like a friend whose diet changed and a quiz night that is closed on the day asked.

| Mode | Rules followed | On topic | No fallback |
|---|---|---|---|
| Offline baseline | 100% | 86% | 100% |

## Project layout

```
huddle/models.py     Pydantic models for memory, venues and plans
huddle/memory.py     SQLite memory with replace-by-key and trimming
huddle/retrieval.py  venue search with a pluggable embedder
huddle/context.py    hard limits and token-budgeted context
huddle/agent.py      tool loop, plan checks, repair and fallback
huddle/fit.py        per-person fit scores and reasons
huddle/llm.py        Claude client, demo client and a scripted client for tests
huddle/api.py        FastAPI routes and the web UI
huddle/static/       the web UI (plain HTML, CSS and JS)
evals/               scenarios and scoring
```

The venues in `data/venues.json` are made-up sample data for Gurgaon and Delhi.

## What's next

- Real embeddings (for example Voyage) in place of the local hashing embedder
- Learn memories from chat automatically instead of only through the API
- Let the group vote on the options and feed the result back into memory
