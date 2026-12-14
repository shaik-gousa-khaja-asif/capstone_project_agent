"""HTTP API for the Natural Language Calculator Agent.

POST /tools/evaluate_math  {"expression": str} -> 200 {"result": number}
POST /query                {"query": str}      -> 200 {"route": str, "answer": str}
Anything else -> JSON error (404 for unknown paths).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import math_tool
from .agent import AgentUnavailable, CalculatorAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _use_os_trust_store() -> None:
    # Corporate networks often intercept TLS; trust the Windows cert store.
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:  # pragma: no cover - optional
        pass


_load_dotenv()
_use_os_trust_store()

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
agent = CalculatorAgent()


def _error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


async def _json_body(request: Request) -> object:
    raw = await request.body()
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None


@app.post("/tools/evaluate_math")
async def evaluate_math(request: Request) -> JSONResponse:
    body = await _json_body(request)
    expression = body.get("expression") if isinstance(body, dict) else None
    try:
        result = math_tool.evaluate(expression)
    except math_tool.InvalidExpression:
        return _error(400, "INVALID_EXPRESSION")
    except math_tool.MathError:
        return _error(400, "MATH_ERROR")
    return JSONResponse({"result": result})


@app.post("/query")
async def query(request: Request) -> JSONResponse:
    body = await _json_body(request)
    q = body.get("query") if isinstance(body, dict) else None
    if not isinstance(q, str) or not q.strip():
        return _error(400, "INVALID_REQUEST")
    try:
        result = await agent.answer(q)
    except AgentUnavailable:
        return _error(503, "MODEL_UNAVAILABLE")
    log.info("query=%r -> %s", q, result.to_dict())
    return JSONResponse(result.to_dict())


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    codes = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
    return _error(exc.status_code, codes.get(exc.status_code, "HTTP_ERROR"))


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error", exc_info=exc)
    return _error(500, "INTERNAL_ERROR")


# --------------------------------------------------------------------------- #
# Entry point: python -m app.main [--port 8080]
# Serves on both 127.0.0.1 and ::1 so "localhost" works whichever it resolves to.
# --------------------------------------------------------------------------- #


async def _serve(port: int) -> None:
    import uvicorn

    servers = []
    for host in ("127.0.0.1", "::1"):
        config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
        servers.append(uvicorn.Server(config))
    # Only the first server handles Ctrl-C; the second follows it.
    servers[1].install_signal_handlers = lambda: None  # type: ignore[method-assign]

    async def _second() -> None:
        try:
            await servers[1].serve()
        except (OSError, SystemExit):
            log.warning("IPv6 loopback ::1 unavailable; serving on 127.0.0.1 only")

    task = asyncio.create_task(_second())
    log.info("Listening on http://localhost:%d (model=%s)", port, agent.model)
    await servers[0].serve()
    servers[1].should_exit = True
    await task


def main() -> None:
    port = int(os.getenv("PORT", "8080"))
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    if not os.getenv("OPENAI_API_KEY"):
        log.warning("OPENAI_API_KEY is not set; /query will return 503")
    asyncio.run(_serve(port))


if __name__ == "__main__":
    main()
