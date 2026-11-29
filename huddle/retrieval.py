"""Small retrieval layer over the venue list.

The default embedder is a local hashing embedder so the project runs offline and
in tests. Anything with an `embed(texts) -> np.ndarray` method can be swapped in.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from .models import Venue

TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Words and word pairs hashed into a fixed size vector, then L2 normalised."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = TOKEN.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def venue_text(v: Venue) -> str:
    return f"{v.name} {v.kind} {v.area} {' '.join(v.tags)} {v.description}"


class VenueIndex:
    def __init__(self, venues: list[Venue], embedder: Embedder | None = None):
        self.venues = venues
        self.by_id = {v.id: v for v in venues}
        self.embedder = embedder or HashingEmbedder()
        self.matrix = self.embedder.embed([venue_text(v) for v in venues])

    @classmethod
    def from_file(cls, path: str | Path, embedder: Embedder | None = None) -> "VenueIndex":
        data = json.loads(Path(path).read_text())
        return cls([Venue(**v) for v in data], embedder)

    def search(
        self,
        query: str,
        k: int = 5,
        max_price: int | None = None,
        veg_only: bool = False,
        day: str | None = None,
        area: str | None = None,
    ) -> list[tuple[Venue, float]]:
        scores = self.matrix @ self.embedder.embed([query])[0]
        results = []
        for idx in np.argsort(-scores):
            v = self.venues[idx]
            if max_price is not None and v.price_per_person > max_price:
                continue
            if veg_only and not v.veg_friendly:
                continue
            if day and v.open_days and day.lower()[:3] not in [d.lower()[:3] for d in v.open_days]:
                continue
            if area and area.lower() not in v.area.lower():
                continue
            results.append((v, float(scores[idx])))
            if len(results) == k:
                break
        return results
