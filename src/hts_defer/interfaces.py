"""Protocols that let lanes be built and tested independently. Fakes in tests implement these."""
from __future__ import annotations

from typing import Protocol

from hts_defer.schema import Hit, Prediction


class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[Hit]: ...


class Classifier(Protocol):
    """Turns a product description (+ retrieved evidence) into ranked HTS candidates."""

    def predict(self, description: str, hits: list[Hit]) -> Prediction: ...
