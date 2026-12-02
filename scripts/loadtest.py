"""Async load tester for POST /classify. Prints (and optionally writes) JSON latency stats."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time

import httpx

DESCRIPTIONS = [
    "wireless bluetooth earbuds with charging case",
    "mens cotton knit t-shirt short sleeve",
    "stainless steel insulated water bottle 32 oz",
    "lithium ion power bank 20000mah",
    "ceramic coffee mug",
    "plastic toy dinosaur for children",
    "leather wallet with card slots",
    "led desk lamp with usb port",
]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0-100). Returns 0.0 for an empty list."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def add_cost(result: dict, usd_per_hour: float) -> dict:
    """Serving cost per 1k items at the measured throughput, for a machine billed per hour."""
    rps = result["rps"] * (1 - result["errors"] / result["requests"]) if result["requests"] else 0.0
    return {**result, "usd_per_hour": usd_per_hour,
            "usd_per_1k_items": usd_per_hour / (rps * 3600) * 1000 if rps else None}


async def run(url: str, concurrency: int, requests: int, warmup: int,
              descriptions: list[str] = DESCRIPTIONS) -> dict:
    endpoint = url.rstrip("/") + "/classify"
    lat: list[float] = []
    errors = 0

    async def phase(client: httpx.AsyncClient, n: int, record: bool) -> None:
        ids = iter(range(n))  # shared by the workers, so each request is sent once

        async def worker() -> None:
            nonlocal errors
            for i in ids:
                body = {"description": descriptions[i % len(descriptions)] + f" model {i}"}
                t0 = time.perf_counter()
                try:
                    ok = (await client.post(endpoint, json=body)).status_code == 200
                except httpx.HTTPError:
                    ok = False
                if record:
                    lat.append((time.perf_counter() - t0) * 1000)
                    errors += not ok

        await asyncio.gather(*(worker() for _ in range(concurrency)))

    async with httpx.AsyncClient(timeout=30) as client:
        await phase(client, warmup, record=False)
        t0 = time.perf_counter()
        await phase(client, requests, record=True)
        elapsed = time.perf_counter() - t0
    return {
        "requests": len(lat), "errors": errors, "concurrency": concurrency,
        "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
        "p99_ms": percentile(lat, 99), "rps": len(lat) / elapsed if elapsed else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", help="also write the JSON here")
    ap.add_argument("--usd-per-hour", type=float, help="machine price; adds usd_per_1k_items")
    ap.add_argument("--descriptions-file", help="one product description per line")
    a = ap.parse_args()
    descs = DESCRIPTIONS
    if a.descriptions_file:
        with open(a.descriptions_file, encoding="utf-8") as f:
            descs = [x.strip()[:1900] for x in f if x.strip()]  # room for the " model i" suffix
        if not descs:
            raise SystemExit(f"{a.descriptions_file}: no descriptions")
    result = asyncio.run(run(a.url, a.concurrency, a.requests, a.warmup, descs))
    if a.usd_per_hour is not None:
        result = add_cost(result, a.usd_per_hour)
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
