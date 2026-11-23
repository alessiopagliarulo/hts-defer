"""`python -m hts_defer.serve` runs the demo with stubs. Swap in real parts via create_app."""
import os

import uvicorn

from hts_defer.serve.app import create_app
from hts_defer.serve.stubs import StubClassifier, StubRetriever, threshold_decide

app = create_app(StubRetriever(), StubClassifier(), threshold_decide)

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=int(os.environ.get("PORT", "8000")))
