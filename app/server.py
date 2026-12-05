"""
FedRare app server.

    python server/generate_keys.py        # once
    uvicorn app.server:app --port 8000    # then open http://localhost:8000

Endpoints
  GET  /api/bundle          model, scaling stats, hospitals, evidence (UI data)
  GET  /api/hospitals       per-hospital aggregate summaries (no patient rows)
  POST /api/federation/run  {rounds, local_epochs, encrypted} -> job
  GET  /api/federation/{id} round-by-round log of a job
  POST /api/predict         {feature: value, ... Age in years} -> risk + reasons

Research prototype: not a medical device, not for clinical decisions.
"""

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.engine import FederationEngine

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
app = FastAPI(title="FedRare", version="1.0")
engine = FederationEngine()


class RunRequest(BaseModel):
    rounds: int = Field(12, ge=1, le=40)
    local_epochs: int = Field(3, ge=1, le=10)
    encrypted: bool = True


@app.get("/")
def index():
    return FileResponse(STATIC)


@app.get("/api/bundle")
def bundle():
    return engine.bundle()


@app.get("/api/hospitals")
def hospitals():
    return engine.hospital_summaries()


@app.post("/api/federation/run")
def run(req: RunRequest):
    running = [j for j in engine.jobs.values() if j["status"] == "running"]
    if running:
        raise HTTPException(409, "A federation run is already in progress.")
    job = engine.start_job(req.rounds, req.local_epochs, req.encrypted)
    return {"id": job["id"]}


@app.get("/api/federation/{job_id}")
def job(job_id: str):
    j = engine.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "No federation run with that id.")
    with engine.lock:
        return {k: v for k, v in j.items() if k != "started"}


@app.post("/api/predict")
def predict(patient: dict):
    p = dict(patient)
    if "Age" in p:
        p["Age"] = float(p["Age"]) * 365.25
    for k in ("Bilirubin", "Albumin", "Prothrombin"):
        if k in p and float(p[k]) <= 0:
            raise HTTPException(422, f"{k} must be greater than 0.")
    return engine.predict(p)
