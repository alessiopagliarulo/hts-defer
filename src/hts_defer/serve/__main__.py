"""`python -m hts_defer.serve` runs the demo with stubs, or the real model when MODEL_DIR is set.

Real mode env: MODEL_DIR, TAU and TEMPERATURE (required, from the report), EXP_DIR (data/exp),
LEVEL (10), BEAM_WIDTH (10).
"""
import os

import uvicorn

from hts_defer.serve.app import create_app
from hts_defer.serve.stubs import StubClassifier, StubRetriever, threshold_decide


def make_app():
    env = os.environ
    if not env.get("MODEL_DIR"):
        return create_app(StubRetriever(), StubClassifier(), threshold_decide)
    missing = [k for k in ("TAU", "TEMPERATURE") if not env.get(k)]
    if missing:
        raise SystemExit(f"MODEL_DIR is set, so {', '.join(missing)} must be set too")
    from hts_defer.serve.real import build_real_app

    return build_real_app(env.get("EXP_DIR", "data/exp"), env["MODEL_DIR"], float(env["TAU"]),
                          int(env.get("LEVEL", "10")), int(env.get("BEAM_WIDTH", "10")),
                          float(env["TEMPERATURE"]))


app = make_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=int(os.environ.get("PORT", "8000")))
