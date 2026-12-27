"""Database tables (SQLAlchemy 2.0). SQLite for the laptop demo, PostgreSQL by changing the URL.

    users        who can log in, and as what (operator or supervisor)
    products     one row per product (SKU); the full spec is stored as JSON
    inspections  one row per inspection: decision, evidence, image path, review state
    feedback     every operator/supervisor action on an inspection (never edited, only added)
"""

from __future__ import annotations

import logging
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Integer, String, Text, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .artifacts import save_evidence_artifacts
from .models import Decision, Evidence, Outcome
from .service import image_extension

log = logging.getLogger("packvision.db")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(16))  # operator | supervisor
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Product(Base):
    __tablename__ = "products"

    sku: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    gtin: Mapped[Optional[str]] = mapped_column(String(14), nullable=True, index=True)
    reminder_days: Mapped[int] = mapped_column(Integer, default=7)
    approved: Mapped[bool] = mapped_column(Boolean, default=True)
    spec_json: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku: Mapped[str] = mapped_column(String(64), ForeignKey("products.sku"), index=True)
    outcome: Mapped[str] = mapped_column(String(16), index=True)  # as decided by the engine
    summary: Mapped[str] = mapped_column(Text)
    decision_json: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[str] = mapped_column(Text)
    thresholds_version: Mapped[str] = mapped_column(String(128))
    image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_by: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    # open: waiting for a person (REVIEW/RECAPTURE) | resolved | not_needed (PASS/FAIL)
    review_status: Mapped[str] = mapped_column(String(16), default="not_needed", index=True)
    final_outcome: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)

    feedback: Mapped[list["Feedback"]] = relationship(back_populates="inspection", order_by="Feedback.id")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(Integer, ForeignKey("inspections.id"), index=True)
    # confirm | override | false_positive | false_negative | ocr_correction
    kind: Mapped[str] = mapped_column(String(24))
    new_outcome: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    user: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    inspection: Mapped[Inspection] = relationship(back_populates="feedback")


class StockItem(Base):
    """One physical pack that was scanned in. Quantity = number of rows.

    status:  sellable  passed, expiry known, can be sold (unless its expiry date has passed)
             held      waiting for a person (REVIEW), or passed but the expiry date is not known yet
             damaged   failed the inspection
             sold      handed out (earliest expiry first)
    A RECAPTURE scan creates no row at all: nothing is known about that pack yet.
    """

    __tablename__ = "stock_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku: Mapped[str] = mapped_column(String(64), ForeignKey("products.sku"), index=True)
    inspection_id: Mapped[int] = mapped_column(Integer, ForeignKey("inspections.id"), index=True)
    barcode: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    batch: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    mfg_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    expiry_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, index=True)
    mrp: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    status: Mapped[str] = mapped_column(String(12), index=True)
    note: Mapped[str] = mapped_column(Text, default="")
    created_by: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    sold_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    sold_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    needs_approval: Mapped[bool] = mapped_column(Boolean, default=False)
    approval_reason: Mapped[str] = mapped_column(Text, default="")
    approved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    inspection: Mapped[Inspection] = relationship()


class ExpiryReminder(Base):
    """One expiry-reminder task per sellable StockItem approaching or past expiry."""

    __tablename__ = "expiry_reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    stock_item_id: Mapped[int] = mapped_column(Integer, ForeignKey("stock_items.id"), unique=True, index=True)
    sku: Mapped[str] = mapped_column(String(64), ForeignKey("products.sku"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)  # open | snoozed | done
    snoozed_until: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    action: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_by: Mapped[str] = mapped_column(String(64), default="system")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    stock_item: Mapped[StockItem] = relationship()
    audits: Mapped[list["ReminderAudit"]] = relationship(back_populates="reminder", order_by="ReminderAudit.id")


class ReminderAudit(Base):
    """Immutable audit trail for expiry-reminder actions."""

    __tablename__ = "reminder_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reminder_id: Mapped[int] = mapped_column(Integer, ForeignKey("expiry_reminders.id"), index=True)
    stock_item_id: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(32))
    note: Mapped[str] = mapped_column(Text, default="")
    user: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    reminder: Mapped[ExpiryReminder] = relationship(back_populates="audits")


def _backup_sqlite_if_upgrade_needed(engine) -> None:
    """Copy a file-backed SQLite database to `<name>.bak` once, only when a schema upgrade is needed."""
    db_name = engine.url.database
    if not db_name or db_name == ":memory:":
        return
    db_file = Path(db_name)
    if not db_file.is_file() or db_file.stat().st_size == 0:
        return
    needs_upgrade = False
    with engine.connect() as conn:
        tables = {row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))}
        if "products" in tables:
            p_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(products)"))}
            s_cols = (
                {row[1] for row in conn.execute(text("PRAGMA table_info(stock_items)"))}
                if "stock_items" in tables
                else set()
            )
            if (
                "reminder_days" not in p_cols
                or "approved" not in p_cols
                or ("stock_items" in tables and not {"needs_approval", "approval_reason", "approved_by", "approved_at"}.issubset(s_cols))
                or "expiry_reminders" not in tables
                or "reminder_audits" not in tables
            ):
                needs_upgrade = True
    if not needs_upgrade:
        return
    engine.dispose()
    backup_file = db_file.with_name(f"{db_file.name}.bak")
    if not backup_file.exists():
        shutil.copy2(db_file, backup_file)
        log.info("Backed up SQLite database before schema upgrade to %s", backup_file)


def _upgrade_sqlite_schema(engine) -> None:
    """Add new columns to existing SQLite tables so older databases still open cleanly."""
    with engine.begin() as conn:
        p_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(products)"))}
        if p_cols and "reminder_days" not in p_cols:
            conn.execute(text("ALTER TABLE products ADD COLUMN reminder_days INTEGER NOT NULL DEFAULT 7"))
        if p_cols and "approved" not in p_cols:
            conn.execute(text("ALTER TABLE products ADD COLUMN approved BOOLEAN NOT NULL DEFAULT 1"))
        s_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(stock_items)"))}
        if s_cols:
            if "needs_approval" not in s_cols:
                conn.execute(text("ALTER TABLE stock_items ADD COLUMN needs_approval BOOLEAN NOT NULL DEFAULT 0"))
            if "approval_reason" not in s_cols:
                conn.execute(text("ALTER TABLE stock_items ADD COLUMN approval_reason TEXT NOT NULL DEFAULT ''"))
            if "approved_by" not in s_cols:
                conn.execute(text("ALTER TABLE stock_items ADD COLUMN approved_by VARCHAR(64)"))
            if "approved_at" not in s_cols:
                conn.execute(text("ALTER TABLE stock_items ADD COLUMN approved_at DATETIME"))


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    """A batch writes while people inspect: WAL lets readers and one writer work together, and the busy
    timeout makes a second writer wait instead of failing with "database is locked"."""
    cur = dbapi_conn.cursor()
    try:
        cur.execute("PRAGMA busy_timeout=30000")
        try:
            cur.execute("PRAGMA journal_mode=WAL")
        except Exception:  # noqa: BLE001 - e.g. in-memory or read-only database: keep the default journal
            pass
    finally:
        cur.close()


def make_session_factory(url: str) -> sessionmaker[Session]:
    """Create the tables if needed and return a session factory."""
    kwargs = {"connect_args": {"check_same_thread": False, "timeout": 30}} if url.startswith("sqlite") else {}
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _sqlite_pragmas)
        _backup_sqlite_if_upgrade_needed(engine)
    Base.metadata.create_all(engine)
    if url.startswith("sqlite"):
        _upgrade_sqlite_schema(engine)
    return sessionmaker(engine, expire_on_commit=False)


def save_inspection_record(
    session: Session,
    data_dir: Path,
    sku: str,
    decision: Decision,
    evidence: Evidence,
    created_by: str,
    *,
    image: Optional[bytes] = None,
    bgr: Optional[Any] = None,
) -> Inspection:
    """Persist one Inspection row plus its raw photo and FR10 evidence crops (never creates stock)."""
    (data_dir / "evidence").mkdir(parents=True, exist_ok=True)
    needs_person = decision.outcome in (Outcome.REVIEW, Outcome.RECAPTURE)
    insp = Inspection(
        sku=sku,
        outcome=decision.outcome.value,
        summary=decision.summary,
        decision_json=decision.model_dump_json(),
        evidence_json=evidence.model_dump_json(),
        thresholds_version=decision.thresholds_version,
        created_by=created_by,
        review_status="open" if needs_person else "not_needed",
    )
    session.add(insp)
    session.flush()
    if image is not None:
        rel = f"evidence/{insp.id}{image_extension(image)}"
        (data_dir / rel).write_bytes(image)
        insp.image_path = rel
        if bgr is not None:
            evidence = save_evidence_artifacts(bgr, evidence, data_dir, insp.id)
            insp.evidence_json = evidence.model_dump_json()
    session.commit()
    return insp
