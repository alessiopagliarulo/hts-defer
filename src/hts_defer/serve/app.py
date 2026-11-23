"""FastAPI app. Retriever, classifier and decision rule are injected, so any lane's real parts plug in."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from hts_defer.interfaces import Classifier, Retriever
from hts_defer.schema import Candidate, Prediction
from hts_defer.serve.page import PAGE

log = logging.getLogger("hts_defer.serve")


class ClassifyRequest(BaseModel):
    description: str = Field(min_length=1, max_length=2000)


class CitedRuling(BaseModel):
    id: str
    description: str


class ClassifyResponse(BaseModel):
    code: str
    decision: str
    candidates: list[Candidate]
    cited_rulings: list[CitedRuling]
    latency_ms: float


def _short(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


def create_app(
    retriever: Retriever,
    classifier: Classifier,
    decide_fn: Callable[[Prediction], str],
    top_k: int = 5,
) -> FastAPI:
    app = FastAPI(title="hts-defer")

    @app.exception_handler(Exception)
    async def _unhandled(request, exc):  # never leak a stack trace to the client
        log.exception("unhandled error")
        return JSONResponse({"detail": "internal error"}, status_code=500)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    # Plain def: FastAPI runs it in a threadpool, so a slow classifier does not block the loop.
    @app.post("/classify", response_model=ClassifyResponse)
    def classify(req: ClassifyRequest) -> ClassifyResponse:
        t0 = time.perf_counter()
        description = req.description.strip()
        if not description:
            return JSONResponse({"detail": "description is blank"}, status_code=400)
        hits = retriever.search(description, k=top_k)
        pred = classifier.predict(description, hits)
        if not pred.candidates:  # nothing to file: hand off to a human instead of failing
            return ClassifyResponse(
                code="", decision="defer", candidates=[], cited_rulings=[],
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        by_id = {h.ruling.ruling_id: h.ruling for h in hits}
        cited = [
            CitedRuling(id=i, description=_short(by_id[i].description))
            for i in pred.cited_ruling_ids
            if i in by_id
        ]
        return ClassifyResponse(
            code=pred.candidates[0].hts10,
            decision=decide_fn(pred),
            candidates=pred.candidates[:5],
            cited_rulings=cited,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    return app
