"""The current USITC HTS schedule as a lookup (valid codes, descriptions, hierarchy)."""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from hts_defer.schema import Ruling


def _digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


class Schedule:
    def __init__(self, rows: list[dict]):
        self._desc: dict[str, str] = {}  # coded line digits -> own description
        self._parent: dict[str, str | None] = {}  # coded line -> nearest coded ancestor
        self._children: dict[str, list[str]] = {}
        self._path: dict[str, str] = {}  # coded line -> "ancestor > ... > own" description
        stack: list[tuple[int, str | None, str]] = []  # (indent, code or None, description)
        for row in rows:
            indent, desc, code = int(row["indent"]), row["description"].strip(), _digits(row["htsno"])
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if code:
                parent = next((c for _, c, _ in reversed(stack) if c), None)
                self._desc.setdefault(code, desc)
                self._parent.setdefault(code, parent)
                self._children.setdefault(parent or "", []).append(code)
                self._path.setdefault(code, " > ".join([d for _, _, d in stack] + [desc]))
            stack.append((indent, code or None, desc))
        self.codes10 = frozenset(c for c in self._desc if len(c) == 10)

    @classmethod
    def load(cls, path: Path) -> Schedule:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def is_valid_code(self, hts10: str) -> bool:
        return hts10 in self.codes10

    def description(self, code: str, full: bool = False) -> str | None:
        """Own description of a schedule line, or the whole path from the heading if full=True."""
        code = _digits(code)
        return (self._path if full else self._desc).get(code)

    def children(self, prefix: str) -> list[str]:
        """Direct children (digit strings) of a schedule line. For a prefix that is not itself a line
        (e.g. a 2-digit chapter), the shallowest lines that start with it."""
        prefix = _digits(prefix)
        if prefix in self._desc:
            return list(self._children.get(prefix, []))
        return [c for c in self._desc if c.startswith(prefix) and not (self._parent[c] or "").startswith(prefix)]


def fraction_in_schedule(rulings: Iterable[Ruling], schedule: Schedule) -> float:
    """Share of rulings whose hts10 exists in the CURRENT schedule (the rest use retired/changed codes)."""
    rulings = list(rulings)
    return sum(schedule.is_valid_code(r.hts10) for r in rulings) / len(rulings) if rulings else 0.0
