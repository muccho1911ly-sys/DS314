"""Castle5000 catalog and DRES v2 contest submission."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Literal
from uuid import UUID

import requests
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, SecretStr

router = APIRouter(prefix="/api/castle5000", tags=["castle5000"])
DATA = Path(__file__).resolve().parents[4] / "data" / "Castle5000"
DRES_API = "https://dres.2hbread.com/api/v2"
IMAGE_ID = re.compile(r"day1_Kitchen_(?:[01][0-9]|2[0-3])_[0-9]+")


class Login(BaseModel):
    username: str = Field(min_length=1)
    password: SecretStr


class Submission(BaseModel):
    session_id: SecretStr
    evaluation_id: UUID
    task: Literal["kis", "qa"]
    task_name: str | None = None
    image_id: str | None = None
    text: str | None = None


def image_path(image_id: str) -> Path:
    if not IMAGE_ID.fullmatch(image_id):
        raise HTTPException(404, "Unknown Castle5000 image")
    path = DATA / "images" / f"{image_id}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Unknown Castle5000 image")
    return path


def dres_request(method: str, path: str, session_id: str | None = None, **kwargs):
    try:
        response = requests.request(
            method, f"{DRES_API}/{path}",
            params={"session": session_id} if session_id else None,
            timeout=(5, 10), allow_redirects=False, **kwargs,
        )
    except requests.RequestException:
        detail = (
            "DRES did not confirm receipt. Check the Viewer before sending again."
            if path.startswith("submit/") else "Could not reach DRES."
        )
        raise HTTPException(502, detail)

    try:
        data = response.json()
    except ValueError:
        data = {}
    if not 200 <= response.status_code < 300:
        if response.status_code == 401:
            raise HTTPException(401, "DRES session expired or credentials are invalid. Sign in again.")
        detail = data.get("description") if isinstance(data, dict) else None
        detail = detail or f"DRES returned HTTP {response.status_code}"
        raise HTTPException(response.status_code if response.status_code >= 400 else 502, detail)
    return data


@router.get("/images")
def images():
    metadata = DATA / "metadata.csv"
    if not metadata.is_file():
        raise HTTPException(503, "Castle5000 metadata is unavailable.")
    with metadata.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@router.get("/images/{image_id}.jpg")
def image(image_id: str):
    return FileResponse(image_path(image_id), media_type="image/jpeg")


@router.post("/login")
def login(payload: Login):
    result = dres_request("POST", "login", json={
        "username": payload.username.strip(), "password": payload.password.get_secret_value(),
    })
    session_id = result.get("sessionId") if isinstance(result, dict) else None
    if not session_id:
        raise HTTPException(502, "DRES did not return a session ID.")
    evaluations = dres_request("GET", "client/evaluation/list", session_id)
    if not isinstance(evaluations, list):
        raise HTTPException(502, "DRES returned an invalid evaluation list.")
    return {
        "session_id": session_id,
        "evaluations": [
            {"id": ev["id"], "name": ev.get("name") or ev["id"]}
            for ev in evaluations if isinstance(ev, dict) and ev.get("status") == "ACTIVE" and ev.get("id")
        ],
    }


def get_task(evaluation_id: UUID, session_id: str):
    if not session_id.strip():
        raise HTTPException(401, "Sign in to DRES first.")
    try:
        task = dres_request("GET", f"client/evaluation/currentTask/{evaluation_id}", session_id)
    except HTTPException as exc:
        if exc.status_code == 404:
            return {"kind": None, "name": None}
        raise
    if not isinstance(task, dict):
        raise HTTPException(502, "DRES returned an invalid current task.")
    kind = {
        "LSC Known-Item Search": "kis",
        "LSC Question & Answer Text": "qa",
    }.get(task.get("taskType"))
    return {"kind": kind, "name": task.get("name") or task.get("taskName")}


class TaskLookup(BaseModel):
    session_id: SecretStr
    evaluation_id: UUID


@router.post("/task")
def lookup_task(payload: TaskLookup):
    return get_task(payload.evaluation_id, payload.session_id.get_secret_value())


@router.post("/submit")
def submit(payload: Submission):
    if payload.task == "kis":
        image_id = payload.image_id or ""
        image_path(image_id)
        answer = {"mediaItemName": image_id, "mediaItemCollectionName": "castle5000"}
    else:
        text = (payload.text or "").strip()
        if not text:
            raise HTTPException(400, "Enter a QA answer.")
        answer = {"text": text}

    session_id = payload.session_id.get_secret_value()
    active = get_task(payload.evaluation_id, session_id)
    if active["kind"] != payload.task or active["name"] != payload.task_name:
        raise HTTPException(409, "The current DRES task changed. Refresh it before submitting.")

    result = dres_request("POST", f"submit/{payload.evaluation_id}", session_id, json={
        "answerSets": [{"answers": [answer]}],
    })
    verdict = result.get("submission") if isinstance(result, dict) else None
    return {"verdict": verdict or "UNKNOWN"}
