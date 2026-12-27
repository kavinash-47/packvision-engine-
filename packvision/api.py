"""PackVision AI web API (FastAPI).

Start it with:

    PACKVISION_ADMIN_PASSWORD=<choose one> PACKVISION_SECRET=<long random text> \\
        uvicorn packvision.api:app_factory --factory

Everything except /api/health and /api/auth/login needs a login token.

Roles
    operator    inspect, view history and the review queue, resolve REVIEW items, add feedback
    supervisor  everything an operator can do, plus edit products, create users, override decisions

Every human action is stored in the feedback table with the user and the time (never edited).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import secrets
import shutil
import sys
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable, Literal, Optional

import traceback

if __package__ in (None, ""):
    _pkg_parent = str(Path(__file__).resolve().parent.parent)
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)
    __package__ = "packvision"

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import inventory
from .adapters import barcode_from_image
from .auth import hash_password, make_token, read_token, verify_password
from .batch import (
    MAX_BATCH_FILES,
    MAX_VIDEO_BYTES,
    VIDEO_EXTS,
    extract_video_frames,
    inspect_batch_items,
    resolve_spec,
)
from .checks import gtin_is_valid
from .db import Feedback, Inspection, Product, StockItem, User, make_session_factory, save_inspection_record, utcnow
from .engine import decide
from .models import CheckStatus, Evidence, Outcome
from .reports import batch_pdf, batch_summary_csv, inspection_pdf, inspections_csv, summary_pdf
from .scan_stock import (
    analyze_scan_to_stock_photo,
    apply_box_read_to_combined,
    combine_pack_analyses,
    default_new_product_spec,
    evaluate_pack_decision,
    read_pack_box,
    resolve_stock_state,
    save_draft_crops,
    suggest_sku,
)
from .vision import analyzer_from_env
from .service import MAX_IMAGE_BYTES, Analyzer, DefaultAnalyzer, ImageError, decode_image, image_extension
from .spec import SkuSpec
from .thresholds import Thresholds

log = logging.getLogger("packvision.api")

OutcomeName = Literal["PASS", "FAIL", "REVIEW", "RECAPTURE"]
# Computed once so a wrong username takes as long to reject as a wrong password.
_DUMMY_HASH = hash_password("not-a-real-password")


class UserIn(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)
    role: Literal["operator", "supervisor"]


class EvidenceInspectionIn(BaseModel):
    sku: str
    evidence: Evidence


class FeedbackIn(BaseModel):
    kind: Literal["confirm", "override", "false_positive", "false_negative", "ocr_correction"]
    new_outcome: Optional[Literal["PASS", "FAIL"]] = None
    note: str = Field(default="", max_length=2000)


class SellIn(BaseModel):
    sku: str
    quantity: int = Field(ge=1, le=10_000)


class StockFixIn(BaseModel):
    """Corrections a person makes to the details read from a pack. Only the fields sent are changed."""

    batch: Optional[str] = Field(default=None, max_length=64)
    expiry_date: Optional[date] = None
    mfg_date: Optional[date] = None
    mrp: Optional[str] = Field(default=None, max_length=16, pattern=r"^\d{1,9}(\.\d{1,2})?$")


class SnoozeIn(BaseModel):
    days: int = Field(default=1, ge=1, le=30)
    note: str = Field(default="", max_length=500)


class ReminderDoneIn(BaseModel):
    action: Literal["removed_from_shelf", "sold_at_discount", "returned_to_supplier", "other"]
    note: str = Field(default="", max_length=1000)


class ReminderDaysIn(BaseModel):
    reminder_days: int = Field(ge=1, le=365)


class ScanNewProductIn(BaseModel):
    sku: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=200)
    gtin: Optional[str] = Field(default=None, max_length=14)
    pack_type: Optional[Literal["blister_strip", "carton", "bottle"]] = None
    brand: Optional[str] = Field(default=None, max_length=120)
    category: Optional[str] = Field(default=None, max_length=120)
    net_quantity: Optional[str] = Field(default=None, max_length=64)
    low_stock_level: int = Field(default=5, ge=0, le=1_000_000)
    reminder_days: int = Field(default=7, ge=1, le=365)


class ScanStockConfirmIn(BaseModel):
    draft_id: str = Field(min_length=4, max_length=64)
    sku: Optional[str] = Field(default=None, max_length=64)
    create_product: Optional[ScanNewProductIn] = None
    barcode: Optional[str] = Field(default=None, max_length=32)
    batch: Optional[str] = Field(default=None, max_length=64)
    expiry_date: Optional[date] = None
    mfg_date: Optional[date] = None
    mrp: Optional[str] = Field(default=None, max_length=16, pattern=r"^\d{1,9}(\.\d{1,2})?$")
    confirm_duplicate: bool = False


class StockApproveIn(BaseModel):
    note: str = Field(default="", max_length=1000)
    expected_mrp: Optional[str] = Field(default=None, max_length=16, pattern=r"^\d{1,9}(\.\d{1,2})?$")


class ReadBoxIn(BaseModel):
    draft_id: str = Field(min_length=4, max_length=64)
    photo_index: int = Field(default=0, ge=0, le=20)
    field: Literal["barcode", "batch", "mfg_date", "expiry_date", "mrp", "product_name"]
    box: list[float] = Field(min_length=4, max_length=4)
    rotation_deg: Literal[0, 90, 180, 270] = 0
    normalized: bool = False
    sku: Optional[str] = Field(default=None, max_length=64)


MAX_CSV_ROWS = 50_000


def _history_conditions(
    sku: Optional[str],
    outcome: Optional[str],
    review_status: Optional[str],
    date_from: Optional[date],
    date_to: Optional[date],
) -> list:
    """The filters shared by the history list and the CSV export."""
    conditions = []
    if sku:
        conditions.append(Inspection.sku == sku)
    if outcome:
        conditions.append(Inspection.outcome == outcome)
    if review_status:
        conditions.append(Inspection.review_status == review_status)
    if date_from:
        conditions.append(Inspection.created_at >= datetime.combine(date_from, datetime.min.time()))
    if date_to:
        conditions.append(Inspection.created_at < datetime.combine(date_to + timedelta(days=1), datetime.min.time()))
    return conditions


def _iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat()


def create_app(
    database_url: str = "sqlite:///packvision.db",
    data_dir: str | Path = "data",
    analyzer: Optional[Analyzer] = None,
    secret: Optional[str] = None,
    admin_password: Optional[str] = None,
    thresholds: Optional[Thresholds] = None,
    cors_origins: Optional[list[str]] = None,
    today: Optional[Callable[[], date]] = None,
    now: Optional[Callable[[], datetime]] = None,
    duplicate_window_seconds: int = 300,
    reminder_sync_interval_seconds: Optional[float] = None,
) -> FastAPI:
    interval = (
        (0.0 if os.environ.get("PYTEST_CURRENT_TEST") else 86400.0)
        if reminder_sync_interval_seconds is None
        else float(reminder_sync_interval_seconds)
    )
    stop_ev = threading.Event()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            stop_ev.set()

    app = FastAPI(title="PackVision AI", version="0.1.0", lifespan=_lifespan)
    today = today or date.today  # stock rules (expired, near expiry) use this clock
    now = now or utcnow
    data = Path(data_dir)
    (data / "evidence").mkdir(parents=True, exist_ok=True)
    error_log = data / "logs" / "errors.log"
    error_log_lock = threading.Lock()

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """Last safety net: the user gets a short message and an id; the full trace goes to data/logs/errors.log."""
        error_id = secrets.token_hex(4)
        log.error("Unexpected error %s on %s %s: %r", error_id, request.method, request.url.path, exc)
        try:
            with error_log_lock:
                error_log.parent.mkdir(parents=True, exist_ok=True)
                with open(error_log, "a", encoding="utf-8") as fh:
                    fh.write(f"=== {datetime.now(timezone.utc).isoformat()} id={error_id} {request.method} {request.url.path}\n")
                    fh.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
                    fh.write("\n")
        except OSError:
            pass  # never let logging turn one error into two
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"Something went wrong on the server (error id {error_id}). "
                "Nothing was changed by this request. Please try again; if it repeats, tell the supervisor this id.",
                "error_id": error_id,
            },
        )

    sessions = make_session_factory(database_url)
    th = thresholds or Thresholds()
    analyzer = analyzer or DefaultAnalyzer()

    if secret is None:
        secret = os.environ.get("PACKVISION_SECRET")
    if not secret:
        secret = secrets.token_urlsafe(32)
        log.warning("PACKVISION_SECRET is not set: logins will stop working whenever the server restarts")

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    with sessions() as s:
        if admin_password and s.scalar(select(func.count(User.id))) == 0:
            s.add(User(username="admin", password_hash=hash_password(admin_password), role="supervisor"))
            s.commit()
            log.info("Created the first supervisor account 'admin'")
        elif s.scalar(select(func.count(User.id))) == 0:
            log.warning("No users exist and PACKVISION_ADMIN_PASSWORD is not set: nobody can log in")
        inventory.sync_reminders(s, today(), now(), user="system")
        s.commit()

    app.state.reminder_timer_enabled = interval > 0

    if interval > 0:

        def _daily_reminder_loop() -> None:
            while not stop_ev.wait(interval):
                try:
                    with sessions() as s:
                        inventory.sync_reminders(s, today(), now(), user="system")
                        s.commit()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Daily reminder check failed: %s", exc)

        threading.Thread(target=_daily_reminder_loop, name="packvision-reminders", daemon=True).start()

    # ------------------------------------------------------------------ helpers

    oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

    def db():
        with sessions() as session:
            yield session

    def current_user(token: str = Depends(oauth2)) -> dict:
        payload = read_token(secret, token)
        if payload is None:
            raise HTTPException(401, "Invalid or expired login.", headers={"WWW-Authenticate": "Bearer"})
        return {"username": payload["sub"], "role": payload["role"]}

    def supervisor(user: dict = Depends(current_user)) -> dict:
        if user["role"] != "supervisor":
            raise HTTPException(403, "Supervisor access required.")
        return user

    def spec_of(product: Product) -> SkuSpec:
        spec = SkuSpec.model_validate_json(product.spec_json)
        if getattr(product, "reminder_days", None) is not None:
            spec.reminder_days = product.reminder_days
        return spec

    def resolve_evidence_file(rel_path: Optional[str]) -> Optional[Path]:
        if not rel_path:
            return None
        path = (data / rel_path).resolve()
        if data.resolve() not in path.parents or not path.is_file():
            return None
        return path

    def safe_evidence_file(rel_path: Optional[str], not_found_msg: str) -> Path:
        path = resolve_evidence_file(rel_path)
        if path is None:
            raise HTTPException(404, not_found_msg)
        return path

    def inspection_out(i: Inspection, detail: bool = False) -> dict:
        out = {
            "id": i.id,
            "sku": i.sku,
            "outcome": i.outcome,
            "summary": i.summary,
            "thresholds_version": i.thresholds_version,
            "created_by": i.created_by,
            "created_at": _iso(i.created_at),
            "review_status": i.review_status,
            "final_outcome": i.final_outcome,
            "image_url": f"/api/inspections/{i.id}/image" if i.image_path else None,
        }
        if detail:
            ev = json.loads(i.evidence_json)
            out["decision"] = json.loads(i.decision_json)
            out["evidence"] = ev
            out["model_versions"] = ev.get("model_versions") or {}
            out["annotated_image_url"] = (
                f"/api/inspections/{i.id}/annotated" if ev.get("annotated_image_path") else None
            )
            out["crops"] = [
                {
                    "index": c["index"],
                    "kind": c["kind"],
                    "label": c["label"],
                    "field": c.get("field"),
                    "engine": c.get("engine"),
                    "box": c["box"],
                    "url": f"/api/inspections/{i.id}/crops/{c['index']}",
                }
                for c in (ev.get("crops") or [])
            ]
            out["feedback"] = [
                {
                    "id": f.id,
                    "kind": f.kind,
                    "new_outcome": f.new_outcome,
                    "note": f.note,
                    "user": f.user,
                    "created_at": _iso(f.created_at),
                }
                for f in i.feedback
            ]
        return out

    def record(
        s: Session, product: Product, evidence: Evidence, user: dict, image: Optional[bytes], bgr: Optional[object] = None
    ) -> Inspection:
        decision = decide(spec_of(product), evidence, th, today())
        return save_inspection_record(
            s,
            data,
            product.sku,
            decision,
            evidence,
            user["username"],
            image=image,
            bgr=bgr,
        )

    def get_product(s: Session, sku: str) -> Product:
        product = s.get(Product, sku)
        if product is None:
            raise HTTPException(404, f"Unknown product '{sku}'. Create it first under /api/products.")
        return product

    def get_inspection(s: Session, inspection_id: int) -> Inspection:
        insp = s.get(Inspection, inspection_id)
        if insp is None:
            raise HTTPException(404, "Inspection not found.")
        return insp

    # --------------------------------------------------------------------- auth

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/api/auth/login")
    def login(form: OAuth2PasswordRequestForm = Depends(), s: Session = Depends(db)) -> dict:
        user = s.scalar(select(User).where(User.username == form.username))
        ok = verify_password(form.password, user.password_hash if user else _DUMMY_HASH)
        if user is None or not ok:
            raise HTTPException(401, "Wrong username or password.")
        return {"access_token": make_token(secret, user.username, user.role), "token_type": "bearer", "role": user.role}

    @app.get("/api/me")
    def me(user: dict = Depends(current_user)) -> dict:
        return user

    @app.post("/api/users", status_code=201)
    def create_user(body: UserIn, _: dict = Depends(supervisor), s: Session = Depends(db)) -> dict:
        if s.scalar(select(User).where(User.username == body.username)):
            raise HTTPException(409, "That username is already taken.")
        s.add(User(username=body.username, password_hash=hash_password(body.password), role=body.role))
        s.commit()
        return {"username": body.username, "role": body.role}

    @app.get("/api/users")
    def list_users(_: dict = Depends(supervisor), s: Session = Depends(db)) -> list[dict]:
        return [{"username": u.username, "role": u.role} for u in s.scalars(select(User).order_by(User.username))]

    # ----------------------------------------------------------------- products

    @app.get("/api/products")
    def list_products(_: dict = Depends(current_user), s: Session = Depends(db)) -> list[dict]:
        rows = s.scalars(select(Product).order_by(Product.sku))
        return [
            {
                "sku": p.sku,
                "name": p.name,
                "gtin": p.gtin,
                "reminder_days": p.reminder_days,
                "approved": bool(getattr(p, "approved", True)),
                "updated_at": _iso(p.updated_at),
            }
            for p in rows
        ]

    @app.get("/api/products/{sku}")
    def read_product(sku: str, _: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        return spec_of(get_product(s, sku)).model_dump()

    @app.put("/api/products/{sku}")
    def save_product(sku: str, spec: SkuSpec, user: dict = Depends(supervisor), s: Session = Depends(db)) -> dict:
        if spec.sku != sku:
            raise HTTPException(422, "The sku in the body must match the sku in the URL.")
        if spec.gtin and not gtin_is_valid(spec.gtin):
            raise HTTPException(422, f"'{spec.gtin}' is not a valid GTIN (wrong length or check digit).")
        if spec.thresholds_override:
            # A bad override would make every later inspection of this product fail, so check it now.
            known = set(Thresholds.model_fields) - {"version"}
            unknown = sorted(set(spec.thresholds_override) - known)
            if unknown:
                raise HTTPException(422, f"Unknown threshold name(s): {', '.join(unknown)}.")
            try:
                Thresholds.model_validate({**th.model_dump(), **spec.thresholds_override})
            except ValueError as exc:
                errs = getattr(exc, "errors", lambda: [])()
                parts = [f"{e['loc'][0]}: {e['msg'].lower()}" for e in errs if e.get("loc")] or [str(exc)]
                raise HTTPException(422, "Threshold out of range - " + "; ".join(parts) + ".") from exc
        product = s.get(Product, sku)
        if product is None:
            product = Product(
                sku=sku,
                name=spec.name,
                gtin=spec.gtin,
                reminder_days=spec.reminder_days,
                approved=True,
                spec_json=spec.model_dump_json(),
            )
            s.add(product)
        else:
            product.name = spec.name
            product.gtin = spec.gtin
            product.reminder_days = spec.reminder_days
            product.approved = True
            product.spec_json = spec.model_dump_json()
        s.flush()
        inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return spec.model_dump()

    @app.patch("/api/products/{sku}/reminder-days")
    def set_product_reminder_days(
        sku: str, body: ReminderDaysIn, user: dict = Depends(supervisor), s: Session = Depends(db)
    ) -> dict:
        product = get_product(s, sku)
        spec = spec_of(product)
        spec.reminder_days = body.reminder_days
        product.reminder_days = body.reminder_days
        product.spec_json = spec.model_dump_json()
        s.flush()
        inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return {"sku": product.sku, "reminder_days": product.reminder_days}

    # -------------------------------------------------------------- inspections

    @app.post("/api/inspections", status_code=201)
    def inspect_image(
        sku: str = Form(...),
        file: UploadFile = File(...),
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        product = get_product(s, sku)
        data_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
        try:
            bgr = decode_image(data_bytes)
        except ImageError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        evidence = analyzer.analyze(secrets.token_hex(8), bgr)
        return inspection_out(record(s, product, evidence, user, data_bytes, bgr=bgr), detail=True)

    @app.post("/api/inspections/evidence", status_code=201)
    def inspect_evidence(
        body: EvidenceInspectionIn, user: dict = Depends(current_user), s: Session = Depends(db)
    ) -> dict:
        """For vision parts that run elsewhere: send their readings, get the engine's decision."""
        product = get_product(s, body.sku)
        return inspection_out(record(s, product, body.evidence, user, None), detail=True)

    @app.get("/api/inspections")
    def history(
        sku: Optional[str] = None,
        outcome: Optional[OutcomeName] = None,
        review_status: Optional[Literal["open", "resolved", "not_needed"]] = None,
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        _: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        conditions = _history_conditions(sku, outcome, review_status, date_from, date_to)
        total =s.scalar(select(func.count(Inspection.id)).where(*conditions))
        rows = s.scalars(
            select(Inspection).where(*conditions).order_by(Inspection.created_at.desc(), Inspection.id.desc()).limit(limit).offset(offset)
        )
        return {"total": total, "items": [inspection_out(i) for i in rows]}

    @app.get("/api/review-queue")
    def review_queue(
        limit: int = Query(100, ge=1, le=500), _: dict = Depends(current_user), s: Session = Depends(db)
    ) -> list[dict]:
        """Open items, most doubtful first (most reasons, then oldest)."""
        rows = s.scalars(select(Inspection).where(Inspection.review_status == "open")).all()
        ranked = []
        for i in rows:
            reasons = json.loads(i.decision_json)["reasons"]
            ranked.append((-len(reasons), i.created_at, i, [r["message"] for r in reasons[:3]]))
        ranked.sort(key=lambda t: (t[0], t[1], t[2].id))
        return [{**inspection_out(i), "reasons": top} for _, _, i, top in ranked[:limit]]

    @app.get("/api/inspections/{inspection_id}")
    def read_inspection(inspection_id: int, _: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        return inspection_out(get_inspection(s, inspection_id), detail=True)

    @app.get("/api/inspections/{inspection_id}/image")
    def read_image(inspection_id: int, _: dict = Depends(current_user), s: Session = Depends(db)):
        insp = get_inspection(s, inspection_id)
        if not insp.image_path:
            raise HTTPException(404, "This inspection has no stored image.")
        return FileResponse(safe_evidence_file(insp.image_path, "Image file not found."))

    @app.get("/api/inspections/{inspection_id}/annotated")
    def read_annotated_image(inspection_id: int, _: dict = Depends(current_user), s: Session = Depends(db)):
        insp = get_inspection(s, inspection_id)
        ev = json.loads(insp.evidence_json)
        return FileResponse(safe_evidence_file(ev.get("annotated_image_path"), "This inspection has no annotated image."))

    @app.get("/api/inspections/{inspection_id}/crops/{crop_index}")
    def read_crop_image(
        inspection_id: int, crop_index: int, _: dict = Depends(current_user), s: Session = Depends(db)
    ):
        insp = get_inspection(s, inspection_id)
        ev = json.loads(insp.evidence_json)
        crop = next((c for c in (ev.get("crops") or []) if c.get("index") == crop_index), None)
        return FileResponse(safe_evidence_file(crop.get("path") if crop else None, "Evidence crop not found."))

    @app.post("/api/inspections/{inspection_id}/feedback", status_code=201)
    def add_feedback(
        inspection_id: int, body: FeedbackIn, user: dict = Depends(current_user), s: Session = Depends(db)
    ) -> dict:
        insp = get_inspection(s, inspection_id)
        engine_outcome = insp.outcome

        def bad(message: str):
            raise HTTPException(422, message)

        if body.kind == "override":
            if user["role"] != "supervisor":
                raise HTTPException(403, "Only a supervisor can override a decision.")
            if body.new_outcome is None or body.new_outcome == engine_outcome:
                bad("An override needs a new outcome (PASS or FAIL) that differs from the engine's.")
            if not body.note.strip():
                bad("An override needs a written reason.")
            insp.final_outcome, insp.review_status = body.new_outcome, "resolved"
        elif body.kind == "confirm":
            if engine_outcome in ("PASS", "FAIL"):
                if body.new_outcome not in (None, engine_outcome):
                    bad("To change a PASS or FAIL, a supervisor must use an override.")
                insp.final_outcome = engine_outcome
            elif engine_outcome == "REVIEW":
                if body.new_outcome is None:
                    bad("A REVIEW item needs a decision: send new_outcome PASS or FAIL.")
                insp.final_outcome = body.new_outcome
                insp.review_status = "resolved"
            else:  # RECAPTURE: the photo cannot be judged, so closing it only records that it was handled
                if body.new_outcome is not None:
                    bad("A RECAPTURE photo cannot be judged. Confirm without an outcome, then retake it.")
                insp.review_status = "resolved"
        elif body.kind == "false_positive":
            if engine_outcome not in ("FAIL", "REVIEW"):
                bad("A false positive can only be marked on a FAIL or REVIEW result.")
        elif body.kind == "false_negative":
            if engine_outcome != "PASS":
                bad("A false negative can only be marked on a PASS result.")
        elif body.kind == "ocr_correction" and not body.note.strip():
            bad("An OCR correction needs the corrected text in the note.")

        fb = Feedback(inspection_id=insp.id, kind=body.kind, new_outcome=body.new_outcome, note=body.note.strip(), user=user["username"])
        s.add(fb)
        inventory.settle_for_inspection(s, insp.id)  # a person's decision moves the pack in or out of stock
        inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return inspection_out(get_inspection(s, inspection_id), detail=True)

    # ---------------------------------------------------------------- analytics

    @app.get("/api/analytics")
    def analytics(
        days: int = Query(30, ge=1, le=3650),
        sku: Optional[str] = None,
        _: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        since = utcnow().replace(tzinfo=None) - timedelta(days=days)
        conditions = [Inspection.created_at >= since]
        if sku:
            conditions.append(Inspection.sku == sku)
        rows = s.scalars(select(Inspection).where(*conditions)).all()
        total = len(rows)
        outcomes = Counter(r.outcome for r in rows)
        reason_codes: Counter = Counter()
        evaluated: Counter = Counter()
        flagged: Counter = Counter()
        failed: Counter = Counter()
        for r in rows:
            decision = json.loads(r.decision_json)
            for c in decision["checks"]:
                if c["status"] != CheckStatus.SKIPPED.value:
                    evaluated[c["check"]] += 1
                if c["status"] in ("FAIL", "REVIEW", "RECAPTURE"):
                    flagged[c["check"]] += 1
                if c["status"] == "FAIL":
                    failed[c["check"]] += 1
            for reason in decision["reasons"]:
                reason_codes[reason["code"]] += 1
        feedback_counts = dict(
            s.execute(
                select(Feedback.kind, func.count(Feedback.id))
                .join(Inspection, Inspection.id == Feedback.inspection_id)
                .where(*conditions)
                .group_by(Feedback.kind)
            ).all()
        )
        return {
            "days": days,
            "total": total,
            "outcomes": {k: outcomes.get(k, 0) for k in ("PASS", "FAIL", "REVIEW", "RECAPTURE")},
            "rates": {k: (outcomes.get(k, 0) / total if total else 0.0) for k in ("PASS", "FAIL", "REVIEW", "RECAPTURE")},
            "open_reviews": sum(1 for r in rows if r.review_status == "open"),
            "defect_distribution": dict(reason_codes.most_common()),
            "per_check": {
                name: {
                    "evaluated": evaluated[name],
                    "flagged": flagged[name],
                    "failed": failed[name],
                    "flag_rate": (flagged[name] / evaluated[name] if evaluated[name] else 0.0),
                }
                for name in sorted(evaluated)
            },
            "feedback": feedback_counts,
        }

    # ------------------------------------------------------------------ reports

    @app.get("/api/reports/inspections.csv")
    def report_csv(
        sku: Optional[str] = None,
        outcome: Optional[OutcomeName] = None,
        review_status: Optional[Literal["open", "resolved", "not_needed"]] = None,
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
        _: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> Response:
        """The history as a spreadsheet file. Takes the same filters as /api/inspections."""
        conditions = _history_conditions(sku, outcome, review_status, date_from, date_to)
        rows = s.scalars(
            select(Inspection)
            .where(*conditions)
            .order_by(Inspection.created_at.desc(), Inspection.id.desc())
            .limit(MAX_CSV_ROWS)
        )
        records = [
            {
                "id": i.id,
                "created_at": _iso(i.created_at),
                "sku": i.sku,
                "outcome": i.outcome,
                "final_outcome": i.final_outcome,
                "review_status": i.review_status,
                "summary": i.summary,
                "reasons": [r["message"] for r in json.loads(i.decision_json)["reasons"]],
                "thresholds_version": i.thresholds_version,
                "created_by": i.created_by,
            }
            for i in rows
        ]
        return Response(
            inspections_csv(records),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="packvision_inspections.csv"'},
        )

    @app.get("/api/inspections/{inspection_id}/report.pdf")
    def report_inspection_pdf(
        inspection_id: int, _: dict = Depends(current_user), s: Session = Depends(db)
    ) -> Response:
        """One-page evidence report for a single inspection."""
        insp = get_inspection(s, inspection_id)
        product = s.get(Product, insp.sku)
        detail = inspection_out(insp, detail=True)
        photo = resolve_evidence_file(insp.image_path)
        annotated = resolve_evidence_file(detail["evidence"].get("annotated_image_path"))
        pdf = inspection_pdf(
            detail, product.name if product else insp.sku, photo, annotated_path=annotated, data_dir=data
        )
        return Response(
            pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="inspection_{insp.id}.pdf"'},
        )

    @app.get("/api/reports/summary.pdf")
    def report_summary_pdf(
        days: int = Query(30, ge=1, le=3650),
        sku: Optional[str] = None,
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> Response:
        """Counts, rates and reasons for a period, as a PDF."""
        stats = analytics(days=days, sku=sku, _=user, s=s)
        reminders_data = inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        scope = f"Last {days} days, " + (f"product {sku}" if sku else "all products")
        return Response(
            summary_pdf(stats, scope, reminders=reminders_data),
            media_type="application/pdf",
            headers={"Content-Disposition": 'inline; filename="packvision_summary.pdf"'},
        )

    # -------------------------------------------------------------------- stock

    def product_by_gtin(s: Session, value: str) -> Optional[Product]:
        for p in s.scalars(select(Product).where(Product.gtin.is_not(None))):
            if p.gtin and p.gtin.zfill(14) == value.zfill(14):
                return p
        return None

    def stock_out(item: StockItem) -> dict:
        return {
            "id": item.id,
            "sku": item.sku,
            "inspection_id": item.inspection_id,
            "barcode": item.barcode,
            "batch": item.batch,
            "mfg_date": item.mfg_date.isoformat() if item.mfg_date else None,
            "expiry_date": item.expiry_date.isoformat() if item.expiry_date else None,
            "mrp": item.mrp,
            "status": item.status,
            "expired": bool(item.status in ("sellable", "held") and item.expiry_date and item.expiry_date < today()),
            "note": item.note,
            "needs_approval": bool(getattr(item, "needs_approval", False)),
            "approval_reason": getattr(item, "approval_reason", "") or "",
            "approved_by": getattr(item, "approved_by", None),
            "approved_at": _iso(getattr(item, "approved_at", None)),
            "created_by": item.created_by,
            "created_at": _iso(item.created_at),
            "sold_by": item.sold_by,
            "sold_at": _iso(item.sold_at),
        }

    def read_upload(file: UploadFile):
        data_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
        try:
            return data_bytes, decode_image(data_bytes)
        except ImageError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @app.post("/api/stock/scan", status_code=201)
    def stock_scan(
        sku: Optional[str] = Form(None),
        confirm_duplicate: bool = Form(False),
        file: UploadFile = File(...),
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ):
        """Inspect one pack and put it into stock. Without `sku`, the product is found from the barcode."""
        data_bytes, bgr = read_upload(file)
        evidence = analyzer.analyze(secrets.token_hex(8), bgr)
        if sku:
            product = get_product(s, sku)
        else:
            bc = evidence.barcode
            value = (bc.value or "").replace(" ", "") if bc and bc.decoded else ""
            if not value or not gtin_is_valid(value):
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "The barcode could not be read, so the product is not known. Move the barcode into view, or choose the product by hand.",
                        "code": "no_barcode",
                    },
                )
            product = product_by_gtin(s, value)
            if product is None:
                return JSONResponse(
                    status_code=404,
                    content={
                        "detail": f"Barcode {value} is not registered. A supervisor can add the product under Products with this barcode number.",
                        "code": "unknown_barcode",
                        "barcode": value,
                    },
                )
        details = inventory.read_details(evidence, th.min_ocr_confidence, today=today())
        current_time = now()
        if not confirm_duplicate:
            dup = inventory.find_recent_duplicate(
                s, details.barcode, details.batch, current_time, duplicate_window_seconds
            )
            if dup is not None:
                seconds_ago = max(0, int((inventory.as_utc(current_time) - inventory.as_utc(dup.created_at)).total_seconds()))
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": (
                            f"Possible duplicate scan: barcode {details.barcode} with batch {details.batch} "
                            f"was already scanned {seconds_ago}s ago (stock #{dup.id}). Confirm to add another pack, or cancel."
                        ),
                        "code": "duplicate_scan",
                        "seconds_ago": seconds_ago,
                        "previous": stock_out(dup),
                    },
                )
        insp = record(s, product, evidence, user, data_bytes, bgr=bgr)
        item = inventory.add_item(s, product, insp, details, user["username"], created_at=current_time)
        inventory.sync_reminders(s, today(), current_time, user=user["username"])
        s.commit()
        spec = spec_of(product)
        if item is None:
            message = "Not added to stock: the photo could not be judged. Retake it."
        elif item.status == "sellable":
            message = "Added to sellable stock."
        elif item.status == "damaged":
            message = "Marked as damaged stock."
        else:
            message = "Held: " + (item.note or "waiting for a person.")
        return {
            "inspection": inspection_out(insp, detail=True),
            "stock_item": stock_out(item) if item else None,
            "stock_message": message,
            "product": {"sku": product.sku, "name": product.name, "brand": spec.brand, "net_quantity": spec.net_quantity},
            "not_confirmed": details.unsure,  # fields that were seen but the two readers did not confirm
        }

    @app.post("/api/stock/identify")
    def stock_identify(file: UploadFile = File(...), _: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        """Read only the barcode of a photo and say which product it is (used by the stock check)."""
        _, bgr = read_upload(file)
        try:
            bc = barcode_from_image(bgr)
        except ImportError as exc:
            raise HTTPException(503, "Barcode reading is not installed on this server (zxing-cpp).") from exc
        if not bc.decoded or not bc.value:
            return {"decoded": False}
        value = bc.value.replace(" ", "")
        product = product_by_gtin(s, value) if gtin_is_valid(value) else None
        return {
            "decoded": True,
            "barcode": value,
            "valid_gtin": gtin_is_valid(value),
            "product": {"sku": product.sku, "name": product.name} if product else None,
        }

    @app.get("/api/stock")
    def stock_list(
        sku: Optional[str] = None,
        status: Optional[Literal["sellable", "held", "damaged", "sold"]] = None,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        _: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        conditions = []
        if sku:
            conditions.append(StockItem.sku == sku)
        if status:
            conditions.append(StockItem.status == status)
        total = s.scalar(select(func.count(StockItem.id)).where(*conditions))
        rows = s.scalars(
            select(StockItem).where(*conditions).order_by(StockItem.created_at.desc(), StockItem.id.desc()).limit(limit).offset(offset)
        )
        return {"total": total, "items": [stock_out(i) for i in rows]}

    @app.get("/api/stock/summary")
    def stock_summary(_: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        products = list(s.scalars(select(Product).order_by(Product.sku)))
        rows = inventory.summary(s, today(), products)
        for r in rows:
            r["nearest_expiry"] = r["nearest_expiry"].isoformat() if r["nearest_expiry"] else None
        return {"as_of": today().isoformat(), "products": rows}

    @app.get("/api/stock/alerts")
    def stock_alerts(
        near_days: int = Query(30, ge=1, le=365), _: dict = Depends(current_user), s: Session = Depends(db)
    ) -> dict:
        products = list(s.scalars(select(Product)))
        levels = {p.sku: spec_of(p).low_stock_level for p in products}
        out = inventory.alerts(s, today(), near_days, products, levels)
        for row in out["near_expiry"] + out["expired"]:
            row["expiry_date"] = row["expiry_date"].isoformat()
        return {**out, "as_of": today().isoformat()}

    @app.post("/api/stock/sell")
    def stock_sell(body: SellIn, user: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        """Sell packs, earliest expiry first. Expired, held, damaged and expiry-unknown packs are never sold."""
        get_product(s, body.sku)
        try:
            items = inventory.sell(s, body.sku, body.quantity, user["username"], today(), now())
        except inventory.NotEnoughStock as exc:
            s.rollback()
            raise HTTPException(
                409,
                f"Cannot sell {body.quantity}: only {exc.available} sellable pack(s) are available "
                "(expired, held, damaged and expiry-unknown packs are never sold).",
            ) from exc
        inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return {"sold": [stock_out(i) for i in items]}

    @app.get("/api/reminders")
    def get_reminders(user: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        out = inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return out

    @app.post("/api/reminders/{reminder_id}/snooze")
    def snooze_reminder_route(
        reminder_id: int, body: SnoozeIn, user: dict = Depends(current_user), s: Session = Depends(db)
    ) -> dict:
        until_date = today() + timedelta(days=body.days)
        try:
            inventory.snooze_reminder(s, reminder_id, until_date, user["username"], now(), note=body.note)
        except KeyError as exc:
            raise HTTPException(404, "Reminder not found.") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        out = inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return out

    @app.post("/api/reminders/{reminder_id}/done")
    def done_reminder_route(
        reminder_id: int, body: ReminderDoneIn, user: dict = Depends(current_user), s: Session = Depends(db)
    ) -> dict:
        try:
            inventory.complete_reminder(s, reminder_id, body.action, body.note, user["username"], now())
        except KeyError as exc:
            raise HTTPException(404, "Reminder not found.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        out = inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return out

    @app.patch("/api/stock/{item_id}")
    def stock_fix(item_id: int, body: StockFixIn, user: dict = Depends(current_user), s: Session = Depends(db)) -> dict:
        """A person corrects what was read from the pack. Saved in the audit trail as an OCR correction."""
        item = s.get(StockItem, item_id)
        if item is None:
            raise HTTPException(404, "Stock item not found.")
        if item.status == "sold":
            raise HTTPException(409, "This pack has already been sold.")
        sent = body.model_fields_set & {"batch", "expiry_date", "mfg_date", "mrp"}
        if not sent:
            raise HTTPException(422, "Send at least one of batch, expiry_date, mfg_date, mrp.")
        new = {
            "batch": (body.batch or "").strip().upper().replace(" ", "") or None,
            "expiry_date": body.expiry_date,
            "mfg_date": body.mfg_date,
            "mrp": body.mrp,
        }
        expiry = new["expiry_date"] if "expiry_date" in sent else item.expiry_date
        mfg = new["mfg_date"] if "mfg_date" in sent else item.mfg_date
        if expiry and mfg and expiry <= mfg:
            raise HTTPException(422, "The expiry date must be after the manufacture date.")
        changes = []
        for name in sorted(sent):
            if getattr(item, name) == new[name]:
                continue  # unchanged: nothing to save or to put in the audit trail
            changes.append(f"{name}: {getattr(item, name) or 'empty'} -> {new[name] or 'empty'}")
            setattr(item, name, new[name])
        if not changes:
            raise HTTPException(422, "Nothing was changed. Edit at least one detail before saving.")
        s.add(Feedback(
            inspection_id=item.inspection_id,
            kind="ocr_correction",
            note=f"Stock pack #{item.id} corrected by hand ({'; '.join(changes)})",
            user=user["username"],
        ))
        inventory.settle(item)  # e.g. a held pack with a PASS and a newly entered expiry date becomes sellable
        inventory.sync_reminders(s, today(), now(), user=user["username"])
        s.commit()
        return stock_out(item)

    @app.post("/api/stock/{item_id}/approve")
    def stock_approve(
        item_id: int,
        body: Optional[StockApproveIn] = None,
        user: dict = Depends(supervisor),
        s: Session = Depends(db),
    ) -> dict:
        """Supervisor approval for a PASS pack held due to typed edits or a new product."""
        body = body or StockApproveIn()
        item = s.get(StockItem, item_id)
        if item is None:
            raise HTTPException(404, "Stock item not found.")
        product = get_product(s, item.sku)
        expected_mrp = (
            str(Decimal(body.expected_mrp).quantize(Decimal("0.01")))
            if body.expected_mrp is not None
            else None
        )
        current_time = now()
        try:
            inventory.approve_stock_item(
                s,
                item,
                product,
                user["username"],
                today(),
                current_time,
                note=body.note,
                expected_mrp=expected_mrp,
            )
        except ValueError as exc:
            msg = str(exc)
            if msg.startswith("unprocessable:"):
                raise HTTPException(422, msg.split(":", 1)[1]) from exc
            raise HTTPException(409, msg.split(":", 1)[1] if ":" in msg else msg) from exc
        inventory.sync_reminders(s, today(), current_time, user=user["username"])
        s.commit()
        return stock_out(item)

    # ------------------------------------------------------------ scan to stock

    MAX_SCAN_DRAFT_PHOTOS = 8
    MAX_SCAN_DRAFTS = 50
    scan_draft_lock = threading.Lock()
    scan_drafts: dict[str, dict] = {}
    preview_seq_lock = threading.Lock()
    preview_scan_seq = 0

    def _delete_draft_dir(draft_id: str) -> None:
        shutil.rmtree(data / "scan_drafts" / draft_id, ignore_errors=True)

    def _get_draft(draft_id: str, user: dict, *, allow_supervisor: bool = False) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", draft_id):
            raise HTTPException(404, "Scan draft not found.")
        draft = scan_drafts.get(draft_id)
        if draft is None:
            raise HTTPException(404, "Scan draft not found or already closed.")
        is_owner = draft["created_by"] == user["username"]
        is_sup = allow_supervisor and user.get("role") == "supervisor"
        if not is_owner and not is_sup:
            raise HTTPException(403, "Only the draft owner or a supervisor can access this scan draft.")
        return draft

    def _preview_log(msg: str) -> None:
        log.info("[scan-to-stock] %s", msg)
        uv = logging.getLogger("uvicorn.error")
        if uv.handlers:
            uv.info("[scan-to-stock] %s", msg)
        elif not os.environ.get("PYTEST_CURRENT_TEST"):
            print(f"[scan-to-stock] {msg}", flush=True)

    load_timings = getattr(analyzer, "load_timings", None) or {}
    load_summary = " ".join(f"{k}={v:.2f}s" for k, v in load_timings.items()) if load_timings else "none"
    if load_timings:
        _preview_log(f"startup model_load: {load_summary}")

    @app.post("/api/scan-to-stock/preview")
    def scan_to_stock_preview(
        draft_id: Optional[str] = Form(None),
        sku: Optional[str] = Form(None),
        files: list[UploadFile] = File(default=[]),
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        """Analyze 1..N photos of one pack without saving any product, inspection, or stock."""
        nonlocal preview_scan_seq
        t_req = time.perf_counter()
        if not draft_id and not files:
            raise HTTPException(422, "Upload at least one photo.")
        if len(files) > MAX_SCAN_DRAFT_PHOTOS:
            raise HTTPException(413, f"At most {MAX_SCAN_DRAFT_PHOTOS} photos per pack are allowed.")

        with preview_seq_lock:
            preview_scan_seq += 1
            scan_seq = preview_scan_seq
        scan_state = "cold" if scan_seq == 1 else "warm"

        _preview_log(
            f"preview upload received: scan_seq={scan_seq} state={scan_state} model_load=[{load_summary}] "
            f"user={user['username']} draft_id={draft_id or 'new'} sku={sku or '-'} files={len(files)}"
        )

        decoded_new: list[tuple[bytes, object, str]] = []
        for f_idx, uf in enumerate(files):
            t_dec = time.perf_counter()
            raw = uf.file.read(MAX_IMAGE_BYTES + 1)
            try:
                bgr = decode_image(raw)
            except ImageError as exc:
                _preview_log(f"preview file[{f_idx}] decode failed ({exc})")
                raise HTTPException(exc.status_code, str(exc)) from exc
            _preview_log(
                f"preview file[{f_idx}] decoded: name={uf.filename or '-'} bytes={len(raw)} "
                f"shape={bgr.shape[1]}x{bgr.shape[0]} time={time.perf_counter() - t_dec:.2f}s"
            )
            decoded_new.append((raw, bgr, image_extension(raw)))

        if sku:
            selected_product = get_product(s, sku)
        else:
            selected_product = None

        t_lock = time.perf_counter()
        with scan_draft_lock:
            lock_wait = time.perf_counter() - t_lock
            _preview_log(f"preview draft_lock_wait={lock_wait:.3f}s scan_seq={scan_seq}")
            if draft_id is not None:
                draft = _get_draft(draft_id, user)
                if draft["committed"]:
                    raise HTTPException(409, "This scan draft has already been saved.")
                if len(draft["photos"]) + len(decoded_new) > MAX_SCAN_DRAFT_PHOTOS:
                    raise HTTPException(413, f"At most {MAX_SCAN_DRAFT_PHOTOS} photos per pack are allowed.")
                cur_draft_id = draft_id
                existing_count = len(draft["photos"])
            else:
                if len(scan_drafts) >= MAX_SCAN_DRAFTS:
                    evict = next((k for k, v in scan_drafts.items() if v["committed"]), next(iter(scan_drafts), None))
                    if evict:
                        scan_drafts.pop(evict, None)
                        _delete_draft_dir(evict)
                cur_draft_id = secrets.token_hex(8)
                draft = {
                    "id": cur_draft_id,
                    "created_by": user["username"],
                    "photos": [],
                    "combined": None,
                    "committed": False,
                    "confirming": False,
                    "box_events": [],
                    "crop_seq": 0,
                }
                scan_drafts[cur_draft_id] = draft
                existing_count = 0

        new_entries = []
        draft_dir = data / "scan_drafts" / cur_draft_id
        draft_dir.mkdir(parents=True, exist_ok=True)
        for offset, (raw, bgr, ext) in enumerate(decoded_new):
            idx = existing_count + offset
            t_ph = time.perf_counter()
            _preview_log(f"preview draft={cur_draft_id} photo[{idx}] start")
            pa = analyze_scan_to_stock_photo(analyzer, f"{cur_draft_id}_{idx}", bgr, log_fn=_preview_log)
            _preview_log(
                f"preview draft={cur_draft_id} photo[{idx}] done in {time.perf_counter() - t_ph:.2f}s"
            )
            photo_rel = f"photo_{idx}{ext}"
            (draft_dir / photo_rel).write_bytes(raw)
            new_entries.append({"bytes": raw, "bgr": bgr, "ext": ext, "file": photo_rel, "analysis": pa})

        with scan_draft_lock:
            draft = _get_draft(cur_draft_id, user)
            if draft["committed"]:
                raise HTTPException(409, "This scan draft has already been saved.")
            draft["photos"].extend(new_entries)
            photos_snapshot = list(draft["photos"])

        t_comb = time.perf_counter()
        combined = combine_pack_analyses([p["analysis"] for p in photos_snapshot], th, today())
        crop_files = save_draft_crops([p["bgr"] for p in photos_snapshot], combined.field_states, draft_dir / "crops")
        t_comb_dt = time.perf_counter() - t_comb

        with scan_draft_lock:
            if cur_draft_id in scan_drafts:
                scan_drafts[cur_draft_id]["combined"] = combined

        matched_product = selected_product
        if matched_product is None:
            bc_state = combined.field_states["barcode"]
            if bc_state.status == "confirmed" and bc_state.value:
                matched_product = product_by_gtin(s, bc_state.value)

        preview_spec = (
            spec_of(matched_product)
            if matched_product is not None
            else default_new_product_spec(
                sku="PREVIEW",
                name=combined.suggested_name or "New product",
                gtin=None,
            )
        )
        t_dec_d = time.perf_counter()
        decision = evaluate_pack_decision(preview_spec, combined, th, today())
        t_dec_dt = time.perf_counter() - t_dec_d

        fields_out = {}
        for fname in ("barcode", "batch", "mfg_date", "expiry_date", "mrp"):
            fs = combined.field_states[fname]
            cname = crop_files.get(fname)
            fields_out[fname] = {
                "value": fs.value,
                "status": fs.status,
                "reason": fs.reason,
                "crop_url": f"/api/scan-to-stock/draft/{cur_draft_id}/crops/{cname}" if cname else None,
            }

        bc_val = combined.field_states["barcode"].value
        valid_bc = bc_val if (bc_val and gtin_is_valid(bc_val)) else None
        _preview_log(
            f"preview response sent: draft={cur_draft_id} scan_seq={scan_seq} state={scan_state} "
            f"photos={len(photos_snapshot)} combine+crops={t_comb_dt:.2f}s decide={t_dec_dt:.2f}s "
            f"total={time.perf_counter() - t_req:.2f}s outcome={decision.outcome.value}"
        )
        return {
            "draft_id": cur_draft_id,
            "photo_count": len(photos_snapshot),
            "photos": [
                {
                    "index": idx,
                    "url": f"/api/scan-to-stock/draft/{cur_draft_id}/photos/{idx}",
                    "width": int(p["bgr"].shape[1]),
                    "height": int(p["bgr"].shape[0]),
                }
                for idx, p in enumerate(photos_snapshot)
            ],
            "suggested_name": combined.suggested_name,
            "matched_product": (
                {
                    "sku": matched_product.sku,
                    "name": matched_product.name,
                    "gtin": matched_product.gtin,
                    "approved": bool(getattr(matched_product, "approved", True)),
                }
                if matched_product is not None
                else None
            ),
            "fields": fields_out,
            "decision": decision.model_dump(mode="json"),
            "new_product_prefill": {
                "name": combined.suggested_name or "",
                "sku": suggest_sku(combined.suggested_name, valid_bc),
                "gtin": valid_bc,
                "mrp_suggestion": combined.field_states["mrp"].value,
            },
        }

    @app.get("/api/scan-to-stock/draft/{draft_id}/photos/{photo_index}")
    def read_scan_draft_photo(
        draft_id: str, photo_index: int, user: dict = Depends(current_user)
    ):
        with scan_draft_lock:
            draft = _get_draft(draft_id, user, allow_supervisor=True)
            if photo_index < 0 or photo_index >= len(draft["photos"]):
                raise HTTPException(404, "Draft photo not found.")
            rel = f"scan_drafts/{draft_id}/{draft['photos'][photo_index]['file']}"
        return FileResponse(safe_evidence_file(rel, "Draft photo not found."))

    @app.get("/api/scan-to-stock/draft/{draft_id}/crops/{crop_name}")
    def read_scan_draft_crop(
        draft_id: str, crop_name: str, user: dict = Depends(current_user)
    ):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", crop_name):
            raise HTTPException(404, "Draft crop not found.")
        with scan_draft_lock:
            _get_draft(draft_id, user, allow_supervisor=True)
        return FileResponse(safe_evidence_file(f"scan_drafts/{draft_id}/crops/{crop_name}", "Draft crop not found."))

    @app.delete("/api/scan-to-stock/draft/{draft_id}")
    def cancel_scan_draft(draft_id: str, user: dict = Depends(current_user)) -> dict:
        with scan_draft_lock:
            _get_draft(draft_id, user)
            scan_drafts.pop(draft_id, None)
        _delete_draft_dir(draft_id)
        return {"cancelled": True}

    @app.post("/api/scan-to-stock/read-box")
    def scan_to_stock_read_box(
        body: ReadBoxIn,
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        """Cut a user-drawn box from the saved full-size photo and read ONLY that crop."""
        import cv2

        with scan_draft_lock:
            draft = _get_draft(body.draft_id, user, allow_supervisor=True)
            if draft["committed"]:
                raise HTTPException(409, "This scan draft has already been saved.")
            if body.photo_index < 0 or body.photo_index >= len(draft["photos"]):
                raise HTTPException(404, "Draft photo not found.")
            combined = draft.get("combined")
            if combined is None:
                raise HTTPException(422, "This scan draft has no analyzed photos.")
            full_bgr = draft["photos"][body.photo_index]["bgr"]

        selected_product = get_product(s, body.sku) if body.sku else None

        _preview_log(
            f"read-box start: user={user['username']} draft={body.draft_id} photo={body.photo_index} "
            f"field={body.field} rot={body.rotation_deg} box={body.box}"
        )
        try:
            box_res = read_pack_box(
                analyzer,
                full_bgr,
                body.field,
                body.box,
                rotation_deg=body.rotation_deg,
                normalized=body.normalized,
                th=th,
                log_fn=_preview_log,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        updated_combined, merge_meta = apply_box_read_to_combined(
            combined, box_res, body.photo_index, th, today()
        )
        event_time = now()
        crop_rel_name = None
        crops_dir = data / "scan_drafts" / body.draft_id / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        with scan_draft_lock:
            draft = _get_draft(body.draft_id, user, allow_supervisor=True)
            if draft["committed"]:
                raise HTTPException(409, "This scan draft has already been saved.")
            draft["crop_seq"] = int(draft.get("crop_seq", 0)) + 1
            seq = draft["crop_seq"]
            crop_file = f"{body.field}_box_{seq}.jpg"
            if box_res.crop_bgr is not None and cv2.imwrite(
                str(crops_dir / crop_file), box_res.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]
            ):
                crop_rel_name = crop_file
            draft["combined"] = updated_combined
            box_ev = {
                "user": user["username"],
                "at": event_time,
                "field": body.field,
                "photo_index": body.photo_index,
                "box": list(box_res.pixel_box),
                "rotation_deg": body.rotation_deg,
                "elapsed_seconds": round(box_res.elapsed_seconds, 3),
                "status": box_res.status,
                "value": box_res.value,
                "conflict": bool(merge_meta["conflict"]),
            }
            draft.setdefault("box_events", []).append(box_ev)

        matched_product = selected_product
        if matched_product is None:
            bc_state = updated_combined.field_states["barcode"]
            if bc_state.status == "confirmed" and bc_state.value:
                matched_product = product_by_gtin(s, bc_state.value)

        preview_spec = (
            spec_of(matched_product)
            if matched_product is not None
            else default_new_product_spec(
                sku="PREVIEW",
                name=updated_combined.suggested_name or "New product",
                gtin=None,
            )
        )
        decision = evaluate_pack_decision(preview_spec, updated_combined, th, today())

        if body.field == "product_name":
            fs_out = {
                "value": updated_combined.suggested_name,
                "status": "please_check" if (box_res.value or updated_combined.suggested_name) else "not_found",
                "reason": "Product name is a suggestion only." if (box_res.value or updated_combined.suggested_name) else None,
                "crop_url": f"/api/scan-to-stock/draft/{body.draft_id}/crops/{crop_rel_name}" if crop_rel_name else None,
            }
        else:
            fs = updated_combined.field_states[body.field]
            fs_out = {
                "value": fs.value,
                "status": fs.status,
                "reason": fs.reason,
                "crop_url": f"/api/scan-to-stock/draft/{body.draft_id}/crops/{crop_rel_name}" if crop_rel_name else None,
            }

        _preview_log(
            f"read-box done: draft={body.draft_id} field={body.field} elapsed={box_res.elapsed_seconds:.2f}s "
            f"status={fs_out['status']} conflict={merge_meta['conflict']} outcome={decision.outcome.value}"
        )
        return {
            "draft_id": body.draft_id,
            "field": body.field,
            "elapsed_seconds": round(box_res.elapsed_seconds, 3),
            "field_state": fs_out,
            "conflict": bool(merge_meta["conflict"]),
            "previous_value": merge_meta["previous_value"],
            "box_value": merge_meta["box_value"],
            "choices": merge_meta["choices"],
            "engine_readings": [
                {"engine": r.engine, "text": r.text, "confidence": round(r.confidence, 3)}
                for r in box_res.ocr_readings
            ],
            "matched_product": (
                {
                    "sku": matched_product.sku,
                    "name": matched_product.name,
                    "gtin": matched_product.gtin,
                    "approved": bool(getattr(matched_product, "approved", True)),
                }
                if matched_product is not None
                else None
            ),
            "suggested_name": updated_combined.suggested_name,
            "decision": decision.model_dump(mode="json"),
            "box_event": {
                "user": user["username"],
                "at": _iso(event_time),
                "field": body.field,
                "photo_index": body.photo_index,
                "box": list(box_res.pixel_box),
                "rotation_deg": body.rotation_deg,
            },
        }

    @app.post("/api/scan-to-stock/confirm", status_code=201)
    def scan_to_stock_confirm(
        body: ScanStockConfirmIn,
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        """Save a previewed pack to stock using server-stored evidence (one draft saves at most once)."""
        if bool(body.sku) == bool(body.create_product):
            raise HTTPException(422, "Choose an existing product (sku) or provide new product details (create_product).")

        sub_barcode = re.sub(r"\s", "", body.barcode) if body.barcode and body.barcode.strip() else None
        if sub_barcode and not gtin_is_valid(sub_barcode):
            raise HTTPException(422, f"'{sub_barcode}' is not a valid GTIN barcode.")
        sub_batch = re.sub(r"\s+", "", body.batch.strip().upper()) if body.batch and body.batch.strip() else None
        sub_expiry = body.expiry_date
        sub_mfg = body.mfg_date
        if sub_expiry and sub_mfg and sub_expiry <= sub_mfg:
            raise HTTPException(422, "The expiry date must be after the manufacture date.")
        sub_mrp = str(Decimal(body.mrp).quantize(Decimal("0.01"))) if body.mrp and body.mrp.strip() else None

        with scan_draft_lock:
            draft = _get_draft(body.draft_id, user)
            if draft["committed"]:
                return JSONResponse(
                    status_code=409,
                    content={"detail": "This scan draft has already been saved.", "code": "already_confirmed"},
                )
            if draft["confirming"]:
                return JSONResponse(
                    status_code=409,
                    content={"detail": "This scan draft is already being saved.", "code": "already_confirmed"},
                )
            combined = draft.get("combined")
            photos_snapshot = list(draft["photos"])
            box_events_snapshot = list(draft.get("box_events") or [])
            if combined is None or not photos_snapshot:
                raise HTTPException(422, "This scan draft has no analyzed photos.")
            draft["confirming"] = True

        try:
            current_time = now()
            if not body.confirm_duplicate:
                dup = inventory.find_recent_duplicate(
                    s, sub_barcode, sub_batch, current_time, duplicate_window_seconds
                )
                if dup is not None:
                    seconds_ago = max(
                        0, int((inventory.as_utc(current_time) - inventory.as_utc(dup.created_at)).total_seconds())
                    )
                    return JSONResponse(
                        status_code=409,
                        content={
                            "detail": (
                                f"Possible duplicate scan: barcode {sub_barcode} with batch {sub_batch} "
                                f"was already scanned {seconds_ago}s ago (stock #{dup.id}). Confirm to add another pack, or cancel."
                            ),
                            "code": "duplicate_scan",
                            "seconds_ago": seconds_ago,
                            "previous": stock_out(dup),
                        },
                    )

            if body.sku:
                product = get_product(s, body.sku)
                spec = spec_of(product)
                is_new_product = False
                product_approved = bool(getattr(product, "approved", True))
            else:
                cp = body.create_product
                assert cp is not None
                if s.get(Product, cp.sku) is not None:
                    raise HTTPException(409, f"Product '{cp.sku}' already exists.")
                cp_gtin = re.sub(r"\s", "", cp.gtin) if cp.gtin and cp.gtin.strip() else None
                if cp_gtin:
                    if not gtin_is_valid(cp_gtin):
                        raise HTTPException(422, f"'{cp_gtin}' is not a valid GTIN barcode.")
                    existing_gtin = product_by_gtin(s, cp_gtin)
                    if existing_gtin is not None:
                        raise HTTPException(409, f"Barcode {cp_gtin} is already registered to '{existing_gtin.sku}'.")
                spec = default_new_product_spec(
                    sku=cp.sku,
                    name=cp.name.strip(),
                    gtin=cp_gtin,
                    pack_type=cp.pack_type,
                    brand=cp.brand.strip() if cp.brand and cp.brand.strip() else None,
                    category=cp.category.strip() if cp.category and cp.category.strip() else None,
                    net_quantity=cp.net_quantity.strip() if cp.net_quantity and cp.net_quantity.strip() else None,
                    low_stock_level=cp.low_stock_level,
                    reminder_days=cp.reminder_days,
                )
                product = Product(
                    sku=spec.sku,
                    name=spec.name,
                    gtin=spec.gtin,
                    reminder_days=spec.reminder_days,
                    approved=False,
                    spec_json=spec.model_dump_json(),
                )
                is_new_product = True
                product_approved = False

            # Compare submitted form fields against server-confirmed values only (typed values never count as confirmed).
            fs_map = combined.field_states
            confirmed_vals: dict[str, object] = {
                "barcode": fs_map["barcode"].value if fs_map["barcode"].status == "confirmed" else None,
                "batch": fs_map["batch"].value if fs_map["batch"].status == "confirmed" else None,
                "expiry_date": (
                    date.fromisoformat(fs_map["expiry_date"].value)
                    if fs_map["expiry_date"].status == "confirmed" and fs_map["expiry_date"].value
                    else None
                ),
                "mfg_date": (
                    date.fromisoformat(fs_map["mfg_date"].value)
                    if fs_map["mfg_date"].status == "confirmed" and fs_map["mfg_date"].value
                    else None
                ),
                "mrp": fs_map["mrp"].value if fs_map["mrp"].status == "confirmed" else None,
            }
            submitted_vals: dict[str, object] = {
                "barcode": sub_barcode,
                "batch": sub_batch,
                "expiry_date": sub_expiry,
                "mfg_date": sub_mfg,
                "mrp": sub_mrp,
            }
            typed_fields = [
                fname
                for fname in ("barcode", "batch", "expiry_date", "mfg_date", "mrp")
                if submitted_vals[fname] != confirmed_vals[fname]
                and (submitted_vals[fname] is not None or confirmed_vals[fname] is not None)
            ]

            decision = evaluate_pack_decision(spec, combined, th, today())
            stock_status, needs_approval, note_msg = resolve_stock_state(
                decision.outcome,
                sub_expiry,
                today(),
                typed_fields=typed_fields,
                is_new_product=is_new_product,
                product_approved=product_approved,
            )

            if decision.outcome == Outcome.RECAPTURE:
                if is_new_product:
                    raise HTTPException(
                        422,
                        "Photo quality is too poor to judge (RECAPTURE). Retake the photo before saving a new product.",
                    )
                insp = save_inspection_record(
                    s,
                    data,
                    product.sku,
                    decision,
                    combined.evidence,
                    user["username"],
                    image=photos_snapshot[0]["bytes"],
                    bgr=photos_snapshot[0]["bgr"],
                )
                s.commit()
                with scan_draft_lock:
                    if body.draft_id in scan_drafts:
                        scan_drafts[body.draft_id]["committed"] = True
                _delete_draft_dir(body.draft_id)
                return {
                    "inspection": inspection_out(insp, detail=True),
                    "stock_item": None,
                    "stock_message": note_msg,
                    "product": {
                        "sku": product.sku,
                        "name": product.name,
                        "brand": spec.brand,
                        "net_quantity": spec.net_quantity,
                        "approved": bool(getattr(product, "approved", True)),
                    },
                    "needs_approval": False,
                    "typed_fields": typed_fields,
                }

            if is_new_product:
                s.add(product)
                s.flush()

            insp = save_inspection_record(
                s,
                data,
                product.sku,
                decision,
                combined.evidence,
                user["username"],
                image=photos_snapshot[0]["bytes"],
                bgr=photos_snapshot[0]["bgr"],
            )
            item = StockItem(
                sku=product.sku,
                inspection_id=insp.id,
                barcode=sub_barcode,
                batch=sub_batch,
                mfg_date=sub_mfg,
                expiry_date=sub_expiry,
                mrp=sub_mrp,
                status=stock_status,
                note=note_msg,
                needs_approval=needs_approval,
                approval_reason=note_msg if needs_approval else "",
                created_by=user["username"],
                created_at=current_time,
            )
            s.add(item)
            s.flush()

            for bev in box_events_snapshot:
                s.add(
                    Feedback(
                        inspection_id=insp.id,
                        kind="ocr_correction",
                        note=(
                            f"Box drawn for {bev['field']} (photo {bev['photo_index']}, "
                            f"box {bev['box']}, rot {bev['rotation_deg']}deg, "
                            f"{bev['elapsed_seconds']}s -> {bev['status']}: {bev['value'] or 'empty'})"
                        ),
                        user=bev["user"],
                        created_at=bev["at"],
                    )
                )

            for fname in typed_fields:
                s.add(
                    Feedback(
                        inspection_id=insp.id,
                        kind="ocr_correction",
                        note=f"Typed/chosen value for {fname}: {submitted_vals[fname] or 'empty'}",
                        user=user["username"],
                        created_at=current_time,
                    )
                )

            inventory.sync_reminders(s, today(), current_time, user=user["username"])
            s.commit()

            with scan_draft_lock:
                if body.draft_id in scan_drafts:
                    scan_drafts[body.draft_id]["committed"] = True
            _delete_draft_dir(body.draft_id)

            if item.status == "sellable":
                message = "Added to sellable stock."
            elif item.status == "damaged":
                message = "Marked as damaged stock."
            else:
                message = item.note or "Held for a person."
            return {
                "inspection": inspection_out(insp, detail=True),
                "stock_item": stock_out(item),
                "stock_message": message,
                "product": {
                    "sku": product.sku,
                    "name": product.name,
                    "brand": spec.brand,
                    "net_quantity": spec.net_quantity,
                    "approved": bool(getattr(product, "approved", True)),
                },
                "needs_approval": needs_approval,
                "typed_fields": typed_fields,
            }
        finally:
            with scan_draft_lock:
                if body.draft_id in scan_drafts:
                    scan_drafts[body.draft_id]["confirming"] = False

    # ------------------------------------------------------------------ batches

    batch_lock = threading.Lock()
    batches: dict[str, dict] = {}
    batch_queue: queue.Queue[Optional[tuple[str, dict]]] = queue.Queue()
    worker_started = False

    def _batch_snapshot(job: dict) -> dict:
        rep = job.get("report")
        return {
            "id": job["id"],
            "sku": job["sku"],
            "kind": job["kind"],
            "source_label": job["source_label"],
            "status": job["status"],
            "error": job.get("error"),
            "processed": job["processed"],
            "total": job["total"],
            "counts": dict(job["counts"]),
            "needs_person": sum(v for k, v in job["counts"].items() if k != "PASS"),
            "video_stats": job.get("video_stats"),
            "created_by": job["created_by"],
            "created_at": job["created_at"],
            "queue": [
                {
                    "inspection_id": i.inspection_id,
                    "image": i.image,
                    "outcome": i.outcome.value,
                    "top_reason": i.top_reason,
                    "score": i.score,
                    "summary": i.summary,
                }
                for i in (rep.queue if rep else [])
            ],
            "pdf_url": f"/api/batches/{job['id']}/pdf" if job["status"] == "done" else None,
            "csv_url": f"/api/batches/{job['id']}/csv" if job["status"] == "done" else None,
        }

    def _run_one_batch(batch_id: str, payload: dict) -> None:
        with batch_lock:
            job = batches[batch_id]
            job["status"] = "running"
        tmp_video: Optional[Path] = payload.get("video_path")
        try:
            video_stats = None
            if payload["kind"] == "video":
                assert tmp_video is not None
                entries, video_stats = extract_video_frames(tmp_video, sample_fps=payload["sample_fps"], th=th)
                with batch_lock:
                    job["total"] = len(entries)
                    job["video_stats"] = video_stats
            else:
                entries = payload["entries"]

            def _on_progress(done: int, _total: int, item) -> None:
                with batch_lock:
                    job["processed"] = done
                    job["counts"][item.outcome.value] = job["counts"].get(item.outcome.value, 0) + 1

            report = inspect_batch_items(
                entries,
                payload["spec"],
                analyzer,
                sessions,
                data,
                created_by=job["created_by"],
                thresholds=th,
                today=today(),
                total_hint=len(entries),
                on_progress=_on_progress,
            )
            with batch_lock:
                job["report"] = report
                job["counts"] = dict(report.counts)
                job["processed"] = report.total
                job["total"] = report.total
                job["status"] = "done"
        except Exception as exc:  # noqa: BLE001
            log.warning("Batch %s failed: %s", batch_id, exc)
            with batch_lock:
                job["status"] = "failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            payload.pop("entries", None)
            if tmp_video is not None:
                tmp_video.unlink(missing_ok=True)

    def _batch_worker() -> None:
        while True:
            item = batch_queue.get()
            if item is None:
                break
            batch_id, payload = item
            try:
                _run_one_batch(batch_id, payload)
            finally:
                batch_queue.task_done()

    def _ensure_batch_worker() -> None:
        nonlocal worker_started
        with batch_lock:
            if not worker_started:
                t = threading.Thread(target=_batch_worker, name="packvision-batch", daemon=True)
                t.start()
                worker_started = True

    @app.post("/api/batches", status_code=202)
    def create_batch(
        sku: str = Form(...),
        files: list[UploadFile] = File(...),
        sample_fps: float = Form(1.0),
        user: dict = Depends(current_user),
        s: Session = Depends(db),
    ) -> dict:
        if not files:
            raise HTTPException(422, "Upload at least one photo or one video file.")
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(413, f"Too many files (maximum {MAX_BATCH_FILES} per batch).")
        if not (0.1 <= sample_fps <= 10.0):
            raise HTTPException(422, "sample_fps must be between 0.1 and 10.0.")
        try:
            spec = resolve_spec(sku, s)
        except ValueError as exc:
            raise HTTPException(404, f"Unknown product '{sku}'. Create it first under /api/products.") from exc

        first_name = Path(files[0].filename or "upload").name
        is_video = len(files) == 1 and (
            Path(first_name).suffix.lower() in VIDEO_EXTS
            or (files[0].content_type or "").lower().startswith("video/")
        )

        batch_id = secrets.token_hex(8)
        payload: dict = {"spec": spec, "sample_fps": sample_fps}
        if is_video:
            batch_dir = data / "batches"
            batch_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(first_name).suffix.lower() or ".mp4"
            tmp_video = batch_dir / f"{batch_id}{ext}"
            written = 0
            try:
                with open(tmp_video, "wb") as out_f:
                    while True:
                        chunk = files[0].file.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_VIDEO_BYTES:
                            raise HTTPException(413, f"Video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB limit.")
                        out_f.write(chunk)
            except Exception:
                tmp_video.unlink(missing_ok=True)
                raise
            kind = "video"
            source_label = first_name
            total_hint = 0
            payload.update({"kind": "video", "video_path": tmp_video})
        else:
            max_total = 200 * 1024 * 1024
            total_bytes = 0
            entries = []
            for idx, uf in enumerate(files, start=1):
                fname = Path(uf.filename or f"photo_{idx}.jpg").name
                raw = uf.file.read(MAX_IMAGE_BYTES + 1)
                total_bytes += len(raw)
                if total_bytes > max_total:
                    raise HTTPException(413, "Total batch upload exceeds 200 MB limit.")
                entries.append((fname, raw, None))
            kind = "photos"
            source_label = f"{len(entries)} photo(s)"
            total_hint = len(entries)
            payload.update({"kind": "photos", "entries": entries})

        job = {
            "id": batch_id,
            "sku": spec.sku,
            "kind": kind,
            "source_label": source_label,
            "status": "queued",
            "error": None,
            "processed": 0,
            "total": total_hint,
            "counts": {o.value: 0 for o in Outcome},
            "video_stats": None,
            "created_by": user["username"],
            "created_at": _iso(now()),
            "report": None,
        }
        with batch_lock:
            if len(batches) >= 30:
                oldest = next((k for k, v in batches.items() if v["status"] in ("done", "failed")), None)
                if oldest:
                    del batches[oldest]
            batches[batch_id] = job
            snap = _batch_snapshot(job)

        _ensure_batch_worker()
        batch_queue.put((batch_id, payload))
        return snap

    @app.get("/api/batches")
    def list_batches(_: dict = Depends(current_user)) -> list[dict]:
        with batch_lock:
            return [_batch_snapshot(j) for j in reversed(list(batches.values()))]

    @app.get("/api/batches/{batch_id}")
    def read_batch(batch_id: str, _: dict = Depends(current_user)) -> dict:
        with batch_lock:
            job = batches.get(batch_id)
            if job is None:
                raise HTTPException(404, "Batch job not found.")
            return _batch_snapshot(job)

    def _finished_batch(batch_id: str) -> dict:
        with batch_lock:
            job = batches.get(batch_id)
            if job is None:
                raise HTTPException(404, "Batch job not found.")
            if job["status"] in ("queued", "running"):
                raise HTTPException(409, "Batch is still running.")
            if job["status"] == "failed" or job.get("report") is None:
                raise HTTPException(400, job.get("error") or "Batch failed.")
            return dict(job)

    @app.get("/api/batches/{batch_id}/pdf")
    def download_batch_pdf(batch_id: str, _: dict = Depends(current_user)) -> Response:
        job = _finished_batch(batch_id)
        pdf = batch_pdf(job["report"], source_label=job["source_label"], video_stats=job.get("video_stats"))
        return Response(
            pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="batch_{batch_id}.pdf"'},
        )

    @app.get("/api/batches/{batch_id}/csv")
    def download_batch_csv(batch_id: str, _: dict = Depends(current_user)) -> Response:
        job = _finished_batch(batch_id)
        text = batch_summary_csv(job["report"])
        return Response(
            text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="batch_{batch_id}.csv"'},
        )

    # ---------------------------------------------------------------- web screens

    @app.get("/", include_in_schema=False)
    def web_app() -> FileResponse:
        """The operator screens: one page that talks to the /api endpoints above."""
        return FileResponse(WEB_PAGE, media_type="text/html; charset=utf-8", headers=WEB_HEADERS)

    return app


WEB_PAGE = Path(__file__).parent / "web" / "index.html"
WEB_HEADERS = {
    # Everything comes from this server; photos and PDFs are shown from in-browser blob: URLs.
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; "
        "object-src blob:; frame-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self)",
    "Cache-Control": "no-store",
}


def app_factory() -> FastAPI:
    """Entry point for uvicorn (reads settings from environment variables)."""
    from .cloud_vision import load_dotenv

    load_dotenv()
    th_path = os.environ.get("PACKVISION_THRESHOLDS")
    origins = [o.strip() for o in os.environ.get("PACKVISION_CORS", "").split(",") if o.strip()]
    return create_app(
        database_url=os.environ.get("PACKVISION_DB", "sqlite:///packvision.db"),
        data_dir=os.environ.get("PACKVISION_DATA", "data"),
        admin_password=os.environ.get("PACKVISION_ADMIN_PASSWORD"),
        thresholds=Thresholds.from_file(th_path) if th_path else None,
        cors_origins=origins or None,
        analyzer=analyzer_from_env(),
    )


def main() -> None:
    """Allow running `python packvision/api.py` directly from VS Code or terminal."""
    import uvicorn

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)
    host = os.environ.get("PACKVISION_HOST", "127.0.0.1")
    port = int(os.environ.get("PACKVISION_PORT", "8000"))
    uvicorn.run(app_factory(), host=host, port=port)


if __name__ == "__main__":
    main()
