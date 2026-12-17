"""FastAPI app: ask, streaming ask, approval resume, health, cache stats."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import AgentService

app = FastAPI(title="Production Agent Platform")
_service: AgentService | None = None


def service() -> AgentService:
    global _service
    if _service is None:
        _service = AgentService()
    return _service


class AskRequest(BaseModel):
    question: str
    thread_id: str = "default"


class ResumeRequest(BaseModel):
    approved: bool
    thread_id: str = "default"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return service().ask(request.question, thread_id=request.thread_id)


@app.post("/resume")
def resume(request: ResumeRequest) -> dict:
    return service().resume(request.approved, thread_id=request.thread_id)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    result = service().ask(request.question, thread_id=request.thread_id)

    def events():
        yield f"event: plan\ndata: {json.dumps(result.get('plan', []))}\n\n"
        for word in result.get("answer", "").split(" "):
            yield f"event: token\ndata: {json.dumps(word + ' ')}\n\n"
        yield f"event: done\ndata: {json.dumps({'citations': result.get('citations', []), 'status': result.get('status')})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/cache/stats")
def cache_stats() -> dict:
    return service().cache.stats()
