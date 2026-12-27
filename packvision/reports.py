"""Reports: a CSV export of the history, a one-page PDF per inspection, and a summary PDF.

PDFs are drawn with ReportLab (pure Python, installs with pip on Windows).
Every status is written as a word as well as coloured, so nothing depends on colour alone.
Page compression is off so the files stay small and their text stays searchable in tests.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Iterable, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

CSV_COLUMNS = [
    "id",
    "created_at",
    "sku",
    "outcome",
    "final_outcome",
    "review_status",
    "summary",
    "reasons",
    "thresholds_version",
    "created_by",
]

# --------------------------------------------------------------------------- CSV


def _safe_cell(value: Any) -> str:
    """Spreadsheet programs run text that starts with = + - @ as a formula; defuse it."""
    text = "" if value is None else str(value)
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def inspections_csv(rows: Iterable[dict]) -> str:
    """rows: dicts with the CSV_COLUMNS keys ('reasons' is a list of messages).

    A UTF-8 byte-order mark is added so Excel shows non-English text correctly.
    """
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        cells = dict(row)
        cells["reasons"] = " | ".join(cells.get("reasons") or [])
        writer.writerow([_safe_cell(cells.get(c)) for c in CSV_COLUMNS])
    return "﻿" + buf.getvalue()


# --------------------------------------------------------------------------- PDF

_STYLES = getSampleStyleSheet()
_BODY = ParagraphStyle("pv_body", parent=_STYLES["BodyText"], fontSize=9, leading=12)
_CELL = ParagraphStyle("pv_cell", parent=_BODY, fontSize=8, leading=10)
_H2 = ParagraphStyle("pv_h2", parent=_STYLES["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
_TITLE = ParagraphStyle("pv_title", parent=_STYLES["Title"], fontSize=18, spaceAfter=6)
_OUTCOME_COLOUR = {"PASS": "#1b7a3a", "FAIL": "#b3261e", "REVIEW": "#a35a00", "RECAPTURE": "#555555"}
_PAGE_WIDTH = A4[0] - 4 * cm


def _t(text: Any) -> str:
    """Escape for ReportLab; its built-in fonts only know Latin-1, so other letters become '?'."""
    return escape(str(text).encode("latin-1", "replace").decode("latin-1"))


def _p(text: Any, style: ParagraphStyle = _CELL) -> Paragraph:
    return Paragraph(_t(text), style)


def _head(text: str) -> Paragraph:
    return Paragraph(f"<b>{_t(text)}</b>", _CELL)


def _table(header: list[str], rows: list[list[Any]], widths: list[float]) -> Table:
    data = [[_head(h) for h in header]] + [[c if isinstance(c, Paragraph) else _p(c) for c in r] for r in rows]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def _status_word(status: str) -> str:
    return "not evaluated" if status == "SKIPPED" else status


def _check_status_label(c: dict) -> str:
    if c.get("check") == "anomaly" and c.get("status") == "SKIPPED":
        return "experiment, not used in decisions"
    return _status_word(c.get("status", ""))


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.drawString(2 * cm, 1.2 * cm, "PackVision AI - research prototype, not a validated inspection system.")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _build(story: list, title: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2 * cm,
        title=title,
        author="PackVision AI",
        pageCompression=0,
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def _photo(path: Optional[Path], max_w: float = 9 * cm, max_h: float = 9 * cm) -> Optional[Image]:
    """The stored photo, shrunk so the report stays small. None if it cannot be read."""
    if path is None:
        return None
    try:
        from PIL import Image as PilImage
        from PIL import ImageOps

        with PilImage.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1400, 1400))
            jpeg = io.BytesIO()
            im.save(jpeg, "JPEG", quality=85)
        jpeg.seek(0)
        w, h = im.size
        scale = min(max_w / w, max_h / h)
        return Image(jpeg, width=w * scale, height=h * scale)
    except Exception:  # an unreadable photo must never stop the report
        return None


def inspection_pdf(
    detail: dict,
    product_name: str,
    image_path: Optional[Path] = None,
    *,
    annotated_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> bytes:
    """One-page evidence report. detail is the API's full inspection record."""
    outcome = detail["outcome"]
    decision = detail.get("decision", {})
    evidence = detail.get("evidence", {})
    versions = detail.get("model_versions") or evidence.get("model_versions") or {}
    version_text = ", ".join(f"{k}: {v}" for k, v in sorted(versions.items())) if versions else "not recorded"
    story: list = [Paragraph("PackVision AI - Inspection report", _TITLE)]

    info = _table(
        ["Item", "Value"],
        [
            ["Inspection ID", detail["id"]],
            ["Product", f"{product_name} ({detail['sku']})"],
            ["Inspected at (UTC)", str(detail.get("created_at", ""))[:19].replace("T", " ")],
            ["Inspected by", detail.get("created_by", "")],
            ["Thresholds version", detail.get("thresholds_version", "")],
            ["Model versions", version_text],
            [
                "Quality score (0-100)",
                "not recorded"
                if (detail.get("decision") or {}).get("quality_score") is None
                else f"{detail['decision']['quality_score']} (for sorting only; it never changes the decision)",
            ],
        ],
        [_PAGE_WIDTH * 0.2, _PAGE_WIDTH * 0.38],
    )
    photo = _photo(annotated_path, _PAGE_WIDTH * 0.36, 7 * cm) or _photo(image_path, _PAGE_WIDTH * 0.36, 7 * cm)
    if photo is not None:
        top = Table([[info, photo]], colWidths=[_PAGE_WIDTH * 0.62, _PAGE_WIDTH * 0.38])
        top.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(top)
    else:
        story.append(info)

    colour = _OUTCOME_COLOUR.get(outcome, "#000000")
    big = ParagraphStyle("pv_big", parent=_BODY, fontSize=16, leading=20, textColor=colors.HexColor(colour), spaceBefore=10)
    story.append(Paragraph(f"<b>Result: {_t(outcome)}</b>", big))
    final = detail.get("final_outcome")
    if final:
        story.append(_p(f"Final decision after human review: {final}", _BODY))
    elif detail.get("review_status") == "open":
        story.append(_p("Waiting for a person to decide.", _BODY))
    else:
        story.append(_p("No human action needed.", _BODY))
    story.append(_p(detail.get("summary", ""), _BODY))

    story.append(Paragraph("Reasons", _H2))
    reasons = decision.get("reasons", [])
    if reasons:
        story.append(
            _table(
                ["Check", "Code", "Severity", "Message"],
                [[r["check"], r["code"], r["severity"], r["message"]] for r in reasons],
                [_PAGE_WIDTH * w for w in (0.13, 0.29, 0.12, 0.46)],
            )
        )
    else:
        story.append(_p("None. Every evaluated check was clean.", _BODY))

    story.append(Paragraph("Checks", _H2))
    story.append(
        _table(
            ["Check", "Status"],
            [[c["check"], _check_status_label(c)] for c in decision.get("checks", [])],
            [_PAGE_WIDTH * 0.4, _PAGE_WIDTH * 0.6],
        )
    )

    story.append(Paragraph("What was read from the photo", _H2))
    quality = evidence.get("quality") or {}
    barcode = evidence.get("barcode")
    score = evidence.get("damage_score")
    anomaly = evidence.get("anomaly_score")
    lines = [
        ["Sharpness / brightness", f"{quality.get('blur_score', 0):.0f} / {quality.get('brightness', 0):.0f}"],
        ["Damage detector ran", "yes" if evidence.get("detector_ran", True) else "no"],
        ["Damage model score", "not run" if score is None else f"{score:.3f}  (0 = looks fine, 1 = looks damaged)"],
        [
            "Anomaly score (FR8)",
            "experiment, not used in decisions (PatchCore AUROC 0.697 on capsules)"
            if anomaly is None
            else f"{anomaly:.3f}  (REVIEW only)",
        ],
        [
            "Barcode",
            (f"{barcode.get('value')} ({barcode.get('symbology')})" if barcode and barcode.get("decoded") else "not read"),
        ],
    ]
    for d in evidence.get("detections", []):
        lines.append([f"Detection: {d['label']}", f"confidence {d['confidence']:.2f}"])
    for o in evidence.get("ocr", []):
        lines.append([f"Text {o['field']} ({o['engine']})", f"{o['text']}  (confidence {o['confidence']:.2f})"])
    story.append(_table(["Item", "Value"], lines, [_PAGE_WIDTH * 0.35, _PAGE_WIDTH * 0.65]))

    crop_cells = []
    if data_dir is not None:
        base = data_dir.resolve()
        for c in evidence.get("crops", []):
            rel = c.get("path")
            if not rel:
                continue
            cand = (data_dir / rel).resolve()
            if base not in cand.parents or not cand.is_file():
                continue
            thumb = _photo(cand, 3.6 * cm, 2.4 * cm)
            if thumb is None:
                continue
            cap = f"{c.get('kind', '')}: {c.get('label', '')}" + (f" ({c['engine']})" if c.get("engine") else "")
            crop_cells.append([thumb, _p(cap)])
    if crop_cells:
        story.append(Paragraph("Evidence crops", _H2))
        cols = 4
        rows_data = []
        for i in range(0, len(crop_cells), cols):
            chunk = crop_cells[i : i + cols]
            while len(chunk) < cols:
                chunk.append(["", ""])
            rows_data.append([cell[0] for cell in chunk])
            rows_data.append([cell[1] for cell in chunk])
        crop_tbl = Table(rows_data, colWidths=[_PAGE_WIDTH / cols] * cols)
        crop_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc"))]))
        story.append(crop_tbl)

    feedback = detail.get("feedback", [])
    story.append(Paragraph("Human actions", _H2))
    if feedback:
        story.append(
            _table(
                ["When (UTC)", "Who", "Action", "Outcome", "Note"],
                [[f["created_at"], f["user"], f["kind"], f["new_outcome"] or "", f["note"]] for f in feedback],
                [_PAGE_WIDTH * w for w in (0.24, 0.12, 0.17, 0.10, 0.37)],
            )
        )
    else:
        story.append(_p("None yet.", _BODY))

    return _build(story, f"Inspection {detail['id']}")


def summary_pdf(stats: dict, scope: str, reminders: Optional[dict] = None) -> bytes:
    """Counts and rates for a period. stats is the API's /api/analytics answer."""
    story: list = [Paragraph("PackVision AI - Summary report", _TITLE), _p(scope, _BODY)]
    total = stats.get("total", 0)
    story.append(_p(f"Inspections in this period: {total}. Waiting for a person: {stats.get('open_reviews', 0)}.", _BODY))

    story.append(Paragraph("Results", _H2))
    story.append(
        _table(
            ["Result", "Count", "Share"],
            [[k, v, f"{stats['rates'][k]:.1%}"] for k, v in stats.get("outcomes", {}).items()],
            [_PAGE_WIDTH * 0.4, _PAGE_WIDTH * 0.3, _PAGE_WIDTH * 0.3],
        )
    )

    story.append(Paragraph("Reasons found", _H2))
    dist = stats.get("defect_distribution", {})
    if dist:
        story.append(_table(["Reason code", "Count"], [[k, v] for k, v in dist.items()], [_PAGE_WIDTH * 0.7, _PAGE_WIDTH * 0.3]))
    else:
        story.append(_p("No reasons recorded.", _BODY))

    story.append(Paragraph("Per check", _H2))
    per_check = stats.get("per_check", {})
    if per_check:
        story.append(
            _table(
                ["Check", "Evaluated", "Flagged", "Failed", "Flag rate"],
                [[k, v["evaluated"], v["flagged"], v["failed"], f"{v['flag_rate']:.1%}"] for k, v in per_check.items()],
                [_PAGE_WIDTH * w for w in (0.28, 0.18, 0.18, 0.18, 0.18)],
            )
        )
    else:
        story.append(_p("No checks recorded.", _BODY))

    story.append(Paragraph("Human feedback", _H2))
    fb = stats.get("feedback", {})
    if fb:
        story.append(_table(["Action", "Count"], [[k, v] for k, v in fb.items()], [_PAGE_WIDTH * 0.7, _PAGE_WIDTH * 0.3]))
    else:
        story.append(_p("None recorded.", _BODY))

    if reminders is not None:
        story.append(Paragraph("Reminders", _H2))
        story.append(
            _p(
                f"Open: {reminders.get('open_count', 0)} | "
                f"Snoozed: {reminders.get('snoozed_count', 0)} | "
                f"Done: {reminders.get('done_count', 0)} | "
                f"Held packs with an unknown or unconfirmed expiry: "
                f"{reminders.get('held_unconfirmed_expiry_count', 0)}",
                _BODY,
            )
        )
        active = [r for r in reminders.get("items", []) if r.get("status") in ("open", "snoozed")]
        if active:
            story.append(
                _table(
                    ["Product", "Batch", "Expiry", "Days left", "Qty", "Status"],
                    [
                        [
                            f"{r.get('product_name', r['sku'])} ({r['sku']})",
                            r.get("batch") or "-",
                            r.get("expiry_date") or "-",
                            (
                                f"EXPIRED ({abs(int(r['days_left']))}d ago)"
                                if r.get("expired") and r.get("days_left") is not None
                                else ("EXPIRED" if r.get("expired") else str(r.get("days_left")))
                            ),
                            str(r.get("quantity", 1)),
                            r.get("status", "open"),
                        ]
                        for r in active[:30]
                    ],
                    [_PAGE_WIDTH * w for w in (0.30, 0.16, 0.15, 0.13, 0.08, 0.18)],
                )
            )
        else:
            story.append(_p("No open expiry reminders.", _BODY))

    story.append(Spacer(1, 8))
    story.append(
        _p(
            "A flag is a REVIEW, FAIL or RECAPTURE result for that check. These are alert counts from "
            "unlabelled production use, not accuracy figures.",
            _BODY,
        )
    )
    return _build(story, "Summary report")


BATCH_CSV_COLUMNS = [
    "inspection_id",
    "image",
    "sku",
    "outcome",
    "top_reason",
    "score",
    "summary",
]


def batch_summary_csv(report: Any) -> str:
    """Per-pack CSV summary across all items in a batch report (formula-safe, UTF-8 BOM)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(BATCH_CSV_COLUMNS)
    for item in report.items:
        writer.writerow(
            [
                _safe_cell(getattr(item, "inspection_id", None) or ""),
                _safe_cell(item.image),
                _safe_cell(item.decision.sku if item.decision else item.pack_type),
                _safe_cell(item.outcome.value),
                _safe_cell(item.top_reason),
                _safe_cell(item.score),
                _safe_cell(getattr(item, "summary", "") or (item.decision.summary if item.decision else "")),
            ]
        )
    return "\ufeff" + buf.getvalue()


def batch_pdf(
    report: Any,
    source_label: str = "",
    video_stats: Optional[dict[str, int]] = None,
) -> bytes:
    """Batch intake PDF: PASS/FAIL/REVIEW/RECAPTURE counts and ranked review queue, worst first."""
    story: list = [Paragraph("PackVision AI - Batch inspection report", _TITLE)]
    meta = [
        f"Source: {source_label or 'batch upload'}",
        f"Inspected on: {report.inspected_on}",
        f"Thresholds: {report.thresholds_version}",
        f"Total items inspected: {report.total} (needing a person: {report.needs_person})",
    ]
    story.append(_p(" | ".join(meta), _BODY))

    if video_stats:
        story.append(
            _p(
                f"Video sampling: {video_stats.get('sampled', 0)} frame(s) sampled, "
                f"{video_stats.get('dropped_quality', 0)} dropped for quality, "
                f"{video_stats.get('dropped_duplicate', 0)} near-identical dropped, "
                f"{video_stats.get('kept', 0)} inspected. "
                "Note: one pack can appear in several frames and cross-frame tracking is not performed.",
                _BODY,
            )
        )

    story.append(Paragraph("Outcome counts", _H2))
    total = max(report.total, 1)
    story.append(
        _table(
            ["Outcome", "Count", "Share"],
            [[k, v, f"{(v / total):.1%}" if report.total else "0.0%"] for k, v in report.counts.items()],
            [_PAGE_WIDTH * 0.4, _PAGE_WIDTH * 0.3, _PAGE_WIDTH * 0.3],
        )
    )

    story.append(Paragraph("Packs needing a person (most doubtful first)", _H2))
    if report.queue:
        rows = []
        for idx, item in enumerate(report.queue, start=1):
            summary = getattr(item, "summary", "") or (item.decision.summary if item.decision else "")
            rows.append(
                [
                    idx,
                    getattr(item, "inspection_id", None) or "-",
                    item.image,
                    item.outcome.value,
                    item.top_reason,
                    f"{item.score:.3f}",
                    summary,
                ]
            )
        story.append(
            _table(
                ["#", "ID", "Photo / Frame", "Outcome", "Top reason", "Score", "Summary"],
                rows,
                [_PAGE_WIDTH * w for w in (0.06, 0.08, 0.22, 0.12, 0.18, 0.09, 0.25)],
            )
        )
    else:
        story.append(_p("None. Every item in this batch passed.", _BODY))

    story.append(Spacer(1, 8))
    story.append(_p("Batch intake is inspection-only and never adds rows to stock.", _BODY))
    return _build(story, "Batch inspection report")
