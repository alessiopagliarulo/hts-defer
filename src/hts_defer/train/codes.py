"""Trie of valid 10-digit HTS codes, used to keep candidates to codes that exist."""
from __future__ import annotations

from collections.abc import Iterable


class CodeTrie:
    def __init__(self, codes: Iterable[str]):
        self._root: dict = {}
        for c in codes:
            node = self._root
            for d in c:
                node = node.setdefault(d, {})

    def _node(self, prefix: str) -> dict | None:
        node = self._root
        for d in prefix:
            node = node.get(d)
            if node is None:
                return None
        return node

    def __contains__(self, code: str) -> bool:
        return len(code) == 10 and self._node(code) is not None

    def valid_next_digits(self, prefix: str) -> list[str]:
        node = self._node(prefix)
        return sorted(node) if node else []

    def codes_with_prefix(self, prefix: str) -> list[str]:
        node = self._node(prefix)
        if node is None:
            return []
        out: list[str] = []
        stack = [(prefix, node)]
        while stack:
            p, n = stack.pop()
            if len(p) == 10:
                out.append(p)
            stack.extend((p + d, n[d]) for d in n)
        return sorted(out)

    def candidate_codes(self, hit_codes: list[str], k: int) -> list[str]:
        """Up to k valid codes: the retrieved hits' own codes first (rank order, deduped), then
        siblings sharing a hit's 6-digit prefix (sorted, in hit order). Unknown codes are dropped."""
        out: list[str] = []
        seen: set[str] = set()

        def add(c: str) -> None:
            if c not in seen and len(out) < k:
                seen.add(c)
                out.append(c)

        valid = [c for c in hit_codes if c in self]
        for c in valid:
            add(c)
        for c in valid:
            for s in self.codes_with_prefix(c[:6]):
                add(s)
        return out
