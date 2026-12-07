"""
FedRare app server.

    python server/generate_keys.py        # once
    uvicorn app.server:app --port 8000    # then open http://localhost:8000

Endpoints
  GET  /api/bundle                    model, scaling stats, hospitals, evidence (UI data)
  GET  /api/hospitals                 per-hospital aggregate summaries (no patient rows)
  GET  /api/status                    is a run in progress, which model is live
  POST /api/federation/run            {rounds, local_epochs, encrypted} -> job
  GET  /api/federation/{id}?since=N   round-by-round log of a job (rounds N.. only)
  GET  /api/federation/{id}/events    the same, streamed (Server-Sent Events): one
                                      event per finished round, then a final one
  POST /api/federation/{id}/cancel    stop a run after the current round
  POST /api/predict                   {feature: value, ... Age in years} -> risk + reasons

Research prototype: not a medical device, not for clinical decisions.
"""

import asyncio
import json
import math
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.engine import FederationEngine

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
app = FastAPI(title="FedRare", version="1.1")
app.add_middleware(GZipMiddleware, minimum_size=1024)
engine = FederationEngine()


class RunRequest(BaseModel):
    rounds: int = Field(12, ge=1, le=40)
    local_epochs: int = Field(3, ge=1, le=10)
    encrypted: bool = True


def _job(job_id: str) -> dict:
    j = engine.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "No federation run with that id.")
    return j


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    return FileResponse(STATIC, headers={"Cache-Control": "no-cache"})


@app.get("/api/bundle")
def bundle():
    return engine.bundle()


@app.get("/api/hospitals")
def hospitals():
    return engine.hospital_summaries()


@app.get("/api/status")
def status():
    running = [j["id"] for j in engine.jobs.values() if j["status"] == "running"]
    return {"running": running[0] if running else None, "model": engine.model_info,
            "startup_seconds": engine.startup_seconds}


@app.post("/api/federation/run")
def run(req: RunRequest):
    try:
        job = engine.start_job(req.rounds, req.local_epochs, req.encrypted)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return {"id": job["id"]}


@app.get("/api/federation/{job_id}")
def job(job_id: str, since: int = 0):
    return engine.job_view(_job(job_id), max(0, since))


@app.post("/api/federation/{job_id}/cancel")
def cancel(job_id: str):
    _job(job_id)
    return {"cancelled": engine.cancel_job(job_id)}


@app.get("/api/federation/{job_id}/events")
async def events(job_id: str, since: int = 0):
    j = _job(job_id)

    async def stream():
        sent = max(0, since)
        yield "retry: 1500\n\n"
        while True:
            view = engine.job_view(j, sent)
            for entry in view["log"]:
                sent += 1
                yield f"event: round\ndata: {json.dumps(entry, allow_nan=False)}\n\n"
            if view["status"] != "running":
                view.pop("log", None)
                yield f"event: end\ndata: {json.dumps(view, allow_nan=False)}\n\n"
                return
            # Wait (in a worker thread) until the engine publishes a new round.
            await asyncio.to_thread(engine.wait_for, j, sent, 15.0)
            if len(j["log"]) == sent and j["status"] == "running":
                yield ": keep-alive\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/predict")
def predict(patient: dict):
    p = {}
    for k, v in patient.items():
        try:
            p[k] = float(v)
        except (TypeError, ValueError):
            raise HTTPException(422, f"{k} must be a number.")
        if not math.isfinite(p[k]):
            raise HTTPException(422, f"{k} must be a finite number.")
    if "Age" in p:
        p["Age"] = p["Age"] * 365.25
    for k in ("Bilirubin", "Albumin", "Prothrombin"):
        if k in p and p[k] <= 0:
            raise HTTPException(422, f"{k} must be greater than 0.")
    return engine.predict(p)
