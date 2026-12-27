"""Stock rules, kept apart from the web code so they can be tested on their own.

How a scan becomes stock
    PASS (expiry date known)      -> sellable
    PASS (expiry date not known)  -> held   (a person must enter the expiry date)
    REVIEW                        -> held   (a person must decide)
    FAIL                          -> damaged
    RECAPTURE                     -> nothing is stored (the photo could not be judged)
When a person later settles an inspection (confirm / override), the stock row follows it.

Details written on the stock row (batch, expiry, manufacture date, MRP) are only the values both OCR
engines agreed on. A value the engines did not agree on is left empty, never guessed.

Selling
    earliest expiry first; packs without a known expiry date and packs past their expiry date are never sold.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from .checks.barcode import gtin_is_valid
from .checks.text import parse_date, parse_price
from .db import ExpiryReminder, Feedback, Inspection, Product, ReminderAudit, StockItem
from .models import Evidence
from .spec import SkuSpec

STATUSES = ("sellable", "held", "damaged", "sold")
DEFAULT_REMINDER_DAYS = 7
REMINDER_STATUSES = ("open", "snoozed", "done")
REMINDER_DONE_ACTIONS = ("removed_from_shelf", "sold_at_discount", "returned_to_supplier", "other")

_FIELDS = {"batch": "text", "expiry_date": "expiry_date", "mfg_date": "mfg_date", "mrp": "price"}


class NotEnoughStock(Exception):
    def __init__(self, available: int) -> None:
        super().__init__(f"Only {available} sellable pack(s) available.")
        self.available = available


@dataclass
class Details:
    """What could be read from the pack with confidence. A missing value is None."""

    barcode: Optional[str] = None
    batch: Optional[str] = None
    expiry_date: Optional[date] = None
    mfg_date: Optional[date] = None
    mrp: Optional[str] = None
    unsure: list[str] = field(default_factory=list)  # fields that were seen but not confirmed
    past_expiry_date: Optional[date] = None  # past expiry held because no mfg_date was confirmed


def _canonical(kind: str, text: str) -> str:
    if kind in ("expiry_date", "mfg_date"):
        d = parse_date(text, end_of_month=(kind == "expiry_date"))
        return d.isoformat() if d else re.sub(r"\s+", " ", text.strip().upper())
    if kind == "price":
        p = parse_price(text)
        return str(p) if p is not None else re.sub(r"\s+", " ", text.strip().upper())
    return re.sub(r"\s+", "", text.strip().upper())


WEAKEST_READER_FLOOR = 0.10  # the less confident of two agreeing engines must still be above this


def read_details(
    evidence: Evidence,
    min_confidence: float = 0.6,
    today: Optional[date] = None,
) -> Details:
    """Take the values that two OCR engines agree on, each above the confidence floor."""
    today = today or date.today()
    out = Details()
    bc = evidence.barcode
    if bc and bc.decoded and bc.value:
        value = re.sub(r"\s", "", bc.value)
        if gtin_is_valid(value):
            out.barcode = value
    for name, kind in _FIELDS.items():
        readings = [r for r in evidence.ocr if r.field == name]
        if not readings:
            continue
        # Two different engines must give the same value. The more confident one must clear the floor; the
        # weaker one only has to be above a very low bar, because one engine often reads the right text
        # with low confidence while the other is certain (seen on real strips).
        strongest = max((r.confidence for r in readings), default=0.0)
        weakest = min((r.confidence for r in readings), default=0.0)
        sure = len({r.engine for r in readings}) >= 2 and strongest >= min_confidence and weakest >= WEAKEST_READER_FLOOR
        if not sure or len({_canonical(kind, r.text) for r in readings}) != 1:
            out.unsure.append(name)
            continue
        text = readings[0].text
        if kind == "expiry_date":
            out.expiry_date = parse_date(text, end_of_month=True)
            if out.expiry_date is None:
                out.unsure.append(name)
        elif kind == "mfg_date":
            out.mfg_date = parse_date(text, end_of_month=False)
            if out.mfg_date is None:
                out.unsure.append(name)
        elif kind == "price":
            p = parse_price(text)
            if p is None:
                out.unsure.append(name)
            else:
                out.mrp = str(p)
        else:
            out.batch = _canonical("text", text)
    if out.expiry_date is not None and out.mfg_date is not None and out.expiry_date <= out.mfg_date:
        out.expiry_date = None
        if "expiry_date" not in out.unsure:
            out.unsure.append("expiry_date")
    elif out.expiry_date is not None and out.mfg_date is None and out.expiry_date < today:
        out.past_expiry_date = out.expiry_date
        out.expiry_date = None
        if "expiry_date" not in out.unsure:
            out.unsure.append("expiry_date")
    return out


def outcome_of(insp: Inspection) -> str:
    """A person's final decision wins over the engine's."""
    return insp.final_outcome or insp.outcome


def status_for(outcome: str, expiry: Optional[date]) -> tuple[str, str]:
    """(status, reason a person should see when it is held)."""
    if outcome == "FAIL":
        return "damaged", ""
    if outcome == "PASS":
        if expiry is None:
            return "held", "Passed, but the expiry date could not be read. Enter it to release this pack."
        return "sellable", ""
    return "held", "Waiting for a person to decide (see the review queue)."


def add_item(
    s: Session,
    product: Product,
    insp: Inspection,
    details: Details,
    user: str,
    created_at: Optional[datetime] = None,
) -> Optional[StockItem]:
    """Create the stock row for a scan. RECAPTURE scans create nothing."""
    if insp.outcome == "RECAPTURE":
        return None
    status, reason = status_for(outcome_of(insp), details.expiry_date)
    if status == "held" and details.past_expiry_date is not None:
        reason = (
            f"Expiry date was read as {details.past_expiry_date.isoformat()}: "
            "this date is in the past, but there is no manufacture date to check it. Please look at the pack."
        )
    item = StockItem(
        sku=product.sku,
        inspection_id=insp.id,
        barcode=details.barcode,
        batch=details.batch,
        mfg_date=details.mfg_date,
        expiry_date=details.expiry_date,
        mrp=details.mrp,
        status=status,
        note=reason,
        created_by=user,
        **(dict(created_at=created_at) if created_at is not None else {}),
    )
    s.add(item)
    s.flush()
    return item


def settle(item: StockItem) -> None:
    """Re-derive the status after the inspection was settled or the details were corrected."""
    if item.status == "sold":
        return
    if getattr(item, "needs_approval", False):
        if outcome_of(item.inspection) == "FAIL":
            item.status, item.note = "damaged", ""
        else:
            item.status = "held"
            item.note = item.approval_reason or "Waiting for supervisor approval."
        return
    item.status, reason = status_for(outcome_of(item.inspection), item.expiry_date)
    if item.status == "held":
        item.note = reason


def approve_stock_item(
    s: Session,
    item: StockItem,
    product: Product,
    user: str,
    today: date,
    now: datetime,
    *,
    note: str = "",
    expected_mrp: Optional[str] = None,
) -> StockItem:
    """Supervisor approval for a PASS pack held due to typed edits or a newly created product.

    Never releases FAIL, REVIEW, or expired packs, and never changes the inspection outcome.
    """
    if item.status == "sold":
        raise ValueError("conflict:This pack has already been sold.")
    if item.inspection.outcome == "FAIL" or outcome_of(item.inspection) == "FAIL":
        raise ValueError("conflict:Damaged (FAIL) packs can never be released by Approve.")
    if item.inspection.outcome != "PASS":
        raise ValueError(
            "conflict:Approve only releases PASS packs held for a typed correction or a new product. "
            "REVIEW packs stay held and follow the Review queue."
        )
    if not item.needs_approval and product.approved:
        raise ValueError("conflict:This pack is not waiting for supervisor approval.")
    if item.expiry_date is None:
        raise ValueError("unprocessable:Cannot approve a pack without an expiry date.")
    if item.expiry_date < today:
        raise ValueError("conflict:Expired packs can never be approved as sellable.")

    if not product.approved:
        product.approved = True
        if expected_mrp is not None:
            spec = SkuSpec.model_validate_json(product.spec_json)
            for tf in spec.text_fields:
                if tf.name == "mrp" or tf.kind == "price":
                    tf.expected = expected_mrp
            product.spec_json = spec.model_dump_json()

    item.needs_approval = False
    item.approved_by = user
    item.approved_at = now
    item.status = "sellable"
    item.note = ""
    clean_note = note.strip()
    audit_msg = f"Supervisor approved stock #{item.id}" + (f": {clean_note}" if clean_note else "")
    s.add(
        Feedback(
            inspection_id=item.inspection_id,
            kind="confirm",
            new_outcome=None,
            note=audit_msg,
            user=user,
            created_at=now,
        )
    )
    s.flush()
    return item


def settle_for_inspection(s: Session, inspection_id: int) -> None:
    for item in s.scalars(select(StockItem).where(StockItem.inspection_id == inspection_id)):
        settle(item)


def as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def find_recent_duplicate(
    s: Session,
    barcode: Optional[str],
    batch: Optional[str],
    now: datetime,
    window_seconds: int = 300,
) -> Optional[StockItem]:
    """Return the most recent stock row with the same barcode + batch scanned within `window_seconds`."""
    if not barcode or not batch or window_seconds <= 0:
        return None
    norm_bc = re.sub(r"\s", "", barcode).zfill(14)
    norm_batch = _canonical("text", batch)
    now_utc = as_utc(now)
    cutoff = now_utc - timedelta(seconds=window_seconds)
    # SQLite stores naive UTC timestamps on DateTime columns, so compare against naive cutoff too.
    rows = s.scalars(
        select(StockItem)
        .where(
            StockItem.batch == norm_batch,
            StockItem.barcode.is_not(None),
            StockItem.created_at >= cutoff.replace(tzinfo=None),
        )
        .order_by(StockItem.created_at.desc(), StockItem.id.desc())
    )
    for item in rows:
        if item.barcode and re.sub(r"\s", "", item.barcode).zfill(14) == norm_bc:
            if as_utc(item.created_at) >= cutoff:
                return item
    return None


# ------------------------------------------------------------------ selling


def sellable_query(sku: str, today: date):
    return (
        select(StockItem)
        .where(
            StockItem.sku == sku,
            StockItem.status == "sellable",
            StockItem.expiry_date.is_not(None),
            StockItem.expiry_date >= today,
        )
        .order_by(StockItem.expiry_date, StockItem.id)
    )


def sell(s: Session, sku: str, quantity: int, user: str, today: date, now: datetime) -> list[StockItem]:
    """Sell `quantity` packs, earliest expiry first. All or nothing."""
    items = list(s.scalars(sellable_query(sku, today).limit(quantity)))
    if len(items) < quantity:
        raise NotEnoughStock(len(items))
    for it in items:
        it.status, it.sold_by, it.sold_at = "sold", user, now
    return items


# ------------------------------------------------------------ summary & alerts


def sellable_days_left(item: StockItem, today: date) -> Optional[int]:
    """Days left until expiry for a sellable pack with a known expiry date (negative if expired)."""
    if item.status != "sellable" or item.expiry_date is None:
        return None
    return (item.expiry_date - today).days


def summary(s: Session, today: date, products: Iterable[Product]) -> list[dict]:
    """Per product: how many packs in each state, and the nearest expiry among sellable packs."""
    items_by_sku: dict[str, list[StockItem]] = defaultdict(list)
    for it in s.scalars(select(StockItem)):
        items_by_sku[it.sku].append(it)
    rows = []
    for p in products:
        items = items_by_sku.get(p.sku)
        if not items:
            continue
        live = [i for i in items if (d := sellable_days_left(i, today)) is not None and d >= 0]
        expired = [i for i in items if (d := sellable_days_left(i, today)) is not None and d < 0]
        rows.append(
            {
                "sku": p.sku,
                "name": p.name,
                "sellable": len(live),
                "expired": len(expired),
                "held": sum(1 for i in items if i.status == "held"),
                "damaged": sum(1 for i in items if i.status == "damaged"),
                "sold": sum(1 for i in items if i.status == "sold"),
                "nearest_expiry": min((i.expiry_date for i in live), default=None),
            }
        )
    return rows


def alerts(s: Session, today: date, near_days: int, products: Iterable[Product], levels: dict[str, int]) -> dict:
    """Low stock, expiring soon, already expired, and packs waiting for a person."""
    names = {p.sku: p.name for p in products}
    all_items = list(s.scalars(select(StockItem)))
    live: dict[str, int] = defaultdict(int)
    near: dict[tuple, int] = defaultdict(int)
    expired: dict[tuple, int] = defaultdict(int)
    held = 0
    for it in all_items:
        days_left = sellable_days_left(it, today)
        if it.status == "held":
            held += 1
        elif days_left is not None:
            if days_left < 0:
                expired[(it.sku, it.batch, it.expiry_date)] += 1
            else:
                live[it.sku] += 1
                if days_left <= near_days:
                    near[(it.sku, it.batch, it.expiry_date)] += 1
    seen_skus = {it.sku for it in all_items}
    return {
        "low_stock": [
            {"sku": sku, "name": names.get(sku, sku), "available": live.get(sku, 0), "level": levels[sku]}
            for sku in sorted(seen_skus)
            if levels.get(sku, 0) > 0 and live.get(sku, 0) < levels[sku]
        ],
        "near_expiry": [
            {"sku": k[0], "name": names.get(k[0], k[0]), "batch": k[1], "expiry_date": k[2], "days_left": (k[2] - today).days, "count": n}
            for k, n in sorted(near.items(), key=lambda kv: (kv[0][2], kv[0][0]))
        ],
        "expired": [
            {"sku": k[0], "name": names.get(k[0], k[0]), "batch": k[1], "expiry_date": k[2], "count": n}
            for k, n in sorted(expired.items(), key=lambda kv: (kv[0][2], kv[0][0]))
        ],
        "held": held,
        "near_days": near_days,
    }


def _add_reminder_audit(
    s: Session,
    rem: ExpiryReminder,
    status: str,
    action: str,
    note: str,
    user: str,
    now: datetime,
) -> None:
    s.add(
        ReminderAudit(
            reminder_id=rem.id,
            stock_item_id=rem.stock_item_id,
            status=status,
            action=action,
            note=note,
            user=user,
            created_at=now,
        )
    )


def _window_for(product: Optional[Product]) -> int:
    days = getattr(product, "reminder_days", None) if product is not None else None
    return int(days) if days is not None else DEFAULT_REMINDER_DAYS


def sync_reminders(s: Session, today: date, now: datetime, user: str = "system") -> dict:
    """Create, reopen, and auto-close expiry reminder tasks using the shared sellable expiry rule."""
    products = {p.sku: p for p in s.scalars(select(Product))}
    all_items = list(s.scalars(select(StockItem).order_by(StockItem.id)))
    existing = {r.stock_item_id: r for r in s.scalars(select(ExpiryReminder))}
    items_by_id = {it.id: it for it in all_items}

    for it in all_items:
        days_left = sellable_days_left(it, today)
        window = _window_for(products.get(it.sku))
        in_window = days_left is not None and days_left <= window
        rem = existing.get(it.id)

        if in_window:
            if rem is None:
                rem = ExpiryReminder(
                    stock_item_id=it.id,
                    sku=it.sku,
                    status="open",
                    created_at=now,
                    updated_by=user,
                    updated_at=now,
                )
                s.add(rem)
                s.flush()
                existing[it.id] = rem
                _add_reminder_audit(s, rem, "open", "created", f"Within {window}-day expiry window", user, now)
            elif rem.status == "snoozed" and rem.snoozed_until is not None and today >= rem.snoozed_until:
                rem.status = "open"
                rem.snoozed_until = None
                rem.updated_by = user
                rem.updated_at = now
                _add_reminder_audit(s, rem, "open", "reopened", "Snooze period ended", user, now)
            elif rem.status == "done" and rem.action == "auto_closed":
                rem.status = "open"
                rem.action = None
                rem.note = ""
                rem.updated_by = user
                rem.updated_at = now
                _add_reminder_audit(s, rem, "open", "reopened", "Pack returned to sellable expiry window", user, now)
        elif rem is not None and rem.status in ("open", "snoozed"):
            rem.status = "done"
            rem.snoozed_until = None
            rem.action = "auto_closed"
            rem.note = f"Closed automatically ({it.status})"
            rem.updated_by = user
            rem.updated_at = now
            _add_reminder_audit(s, rem, "done", "auto_closed", rem.note, user, now)

    s.flush()
    return reminders_snapshot(s, today, products=products, all_items=all_items, items_by_id=items_by_id)


def _iso_dt(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return as_utc(dt).isoformat()


def reminders_snapshot(
    s: Session,
    today: date,
    *,
    products: Optional[dict[str, Product]] = None,
    all_items: Optional[list[StockItem]] = None,
    items_by_id: Optional[dict[int, StockItem]] = None,
) -> dict:
    """Current reminder tasks plus held-unconfirmed count."""
    if products is None:
        products = {p.sku: p for p in s.scalars(select(Product))}
    if all_items is None:
        all_items = list(s.scalars(select(StockItem)))
    if items_by_id is None:
        items_by_id = {it.id: it for it in all_items}

    held_unconfirmed = sum(
        1 for it in all_items if it.status == "held" or (it.status == "sellable" and it.expiry_date is None)
    )
    order_rank = {"open": 0, "snoozed": 1, "done": 2}
    rems = list(s.scalars(select(ExpiryReminder)))
    out_items: list[dict] = []
    for rem in rems:
        it = items_by_id.get(rem.stock_item_id)
        if it is None:
            continue
        prod = products.get(rem.sku)
        days_left = (it.expiry_date - today).days if it.expiry_date is not None else None
        out_items.append(
            {
                "id": rem.id,
                "stock_item_id": rem.stock_item_id,
                "sku": rem.sku,
                "product_name": prod.name if prod else rem.sku,
                "batch": it.batch,
                "expiry_date": it.expiry_date.isoformat() if it.expiry_date else None,
                "days_left": days_left,
                "expired": bool(days_left is not None and days_left < 0),
                "quantity": 1,
                "reminder_days": _window_for(prod),
                "stock_status": it.status,
                "status": rem.status,
                "snoozed_until": rem.snoozed_until.isoformat() if rem.snoozed_until else None,
                "action": rem.action,
                "note": rem.note,
                "created_at": _iso_dt(rem.created_at),
                "updated_by": rem.updated_by,
                "updated_at": _iso_dt(rem.updated_at),
                "audit": [
                    {
                        "id": a.id,
                        "status": a.status,
                        "action": a.action,
                        "note": a.note,
                        "user": a.user,
                        "created_at": _iso_dt(a.created_at),
                    }
                    for a in rem.audits
                ],
            }
        )
    out_items.sort(
        key=lambda r: (
            order_rank.get(r["status"], 9),
            r["days_left"] if r["days_left"] is not None else 99999,
            r["id"],
        )
    )
    return {
        "as_of": today.isoformat(),
        "open_count": sum(1 for r in out_items if r["status"] == "open"),
        "snoozed_count": sum(1 for r in out_items if r["status"] == "snoozed"),
        "done_count": sum(1 for r in out_items if r["status"] == "done"),
        "held_unconfirmed_expiry_count": held_unconfirmed,
        "items": out_items,
    }


def snooze_reminder(
    s: Session,
    reminder_id: int,
    until_date: date,
    user: str,
    now: datetime,
    note: str = "",
) -> ExpiryReminder:
    rem = s.get(ExpiryReminder, reminder_id)
    if rem is None:
        raise KeyError("Reminder not found.")
    if rem.status == "done":
        raise ValueError("Done reminder cannot be snoozed.")
    rem.status = "snoozed"
    rem.snoozed_until = until_date
    if note.strip():
        rem.note = note.strip()
    rem.updated_by = user
    rem.updated_at = now
    _add_reminder_audit(
        s,
        rem,
        "snoozed",
        "snoozed",
        f"Snoozed until {until_date.isoformat()}" + (f": {note.strip()}" if note.strip() else ""),
        user,
        now,
    )
    s.flush()
    return rem


def complete_reminder(
    s: Session,
    reminder_id: int,
    action: str,
    note: str,
    user: str,
    now: datetime,
) -> ExpiryReminder:
    if action not in REMINDER_DONE_ACTIONS:
        raise ValueError(f"Unsupported action '{action}'.")
    clean_note = (note or "").strip()
    if action == "other" and not clean_note:
        raise ValueError("A note is required when action is 'other'.")
    rem = s.get(ExpiryReminder, reminder_id)
    if rem is None:
        raise KeyError("Reminder not found.")
    rem.status = "done"
    rem.snoozed_until = None
    rem.action = action
    rem.note = clean_note
    rem.updated_by = user
    rem.updated_at = now
    _add_reminder_audit(s, rem, "done", action, clean_note, user, now)
    s.flush()
    return rem
