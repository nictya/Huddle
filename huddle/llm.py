"""Thin wrapper so the agent does not depend on the Anthropic SDK directly.

The agent only needs a `create()` that returns text and tool_use blocks. That makes
it easy to run tests and evals with a scripted client and no API key.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class Block:
    type: str  # "text" or "tool_use"
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class Reply:
    blocks: list[Block]
    stop_reason: str = "end_turn"


class LLMClient(Protocol):
    def create(self, system: str, messages: list[dict], tools: list[dict], tool_choice: dict) -> Reply: ...


class ClaudeClient:
    def __init__(self, model: str | None = None, max_tokens: int = 1500):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("HUDDLE_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def create(self, system, messages, tools, tool_choice) -> Reply:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
        )
        blocks = []
        for b in resp.content:
            if b.type == "text":
                blocks.append(Block(type="text", text=b.text))
            elif b.type == "tool_use":
                blocks.append(Block(type="tool_use", id=b.id, name=b.name, input=dict(b.input)))
        return Reply(blocks=blocks, stop_reason=resp.stop_reason)


class ScriptedClient:
    """Plays back a fixed list of replies, or calls a function per turn. Used in tests and evals."""

    def __init__(self, script: list[Reply | Exception] | Callable[[list[dict]], Reply]):
        self.script = script
        self.calls: list[dict] = []

    def create(self, system, messages, tools, tool_choice) -> Reply:
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "tool_choice": tool_choice})
        if callable(self.script):
            return self.script(messages)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class DemoClient:
    """Offline stand-in that walks the same tool loop as Claude: search, then submit.

    Used when no ANTHROPIC_API_KEY is set so anyone can try the app. The UI shows
    that it is running in demo mode.
    """

    def create(self, system, messages, tools, tool_choice) -> Reply:
        import re

        last = messages[-1]["content"]
        if isinstance(last, str):
            ask = re.search(r"What they want: (.*)", last)
            query = ask.group(1) if ask else last[:80]
            return Reply(blocks=[
                Block(type="text", text="Let me look for places that fit everyone."),
                Block(type="tool_use", id="demo_search", name="search_venues", input={"query": query}),
            ], stop_reason="tool_use")

        found = []
        for part in last:
            if part.get("type") == "tool_result":
                found += re.findall(r"\[(v\d+)\] ([^(]+) \(([^,]+),", part["content"])
        if not found:
            first = messages[0]["content"]
            found = re.findall(r"\[(v\d+)\] ([^(]+) \(([^,]+),", first)
        options = [
            {"venue_id": vid, "venue_name": name.strip(), "why_it_fits": f"Top search match for this ask ({kind.strip()})",
             "est_cost_per_person": 0}
            for vid, name, kind in found[:3]
        ] or [{"venue_id": "v12", "venue_name": "Chai Point Courtyard", "why_it_fits": "Safe default",
               "est_cost_per_person": 250}]
        return Reply(blocks=[Block(type="tool_use", id="demo_submit", name="submit_plan", input={
            "summary": "Here is a plan built from your group's saved preferences (demo mode, no LLM).",
            "options": options,
        })], stop_reason="tool_use")
