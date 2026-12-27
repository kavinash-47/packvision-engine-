"""Reports: CSV export (with spreadsheet-formula escaping), per-inspection PDF, summary PDF."""

import csv
import io

from test_api import (  # noqa: F401  (fixtures are used by name)
    analyzer,
    client,
    failing,
    op,
    passing,
    png_bytes,
    product,
    reviewing,
    sup,
    submit,
)

from packvision.reports import CSV_COLUMNS, inspections_csv


def parse_csv(text):
    assert text.startswith("﻿")
    return list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))


# ------------------------------------------------------------------ CSV unit ---


def test_csv_has_the_agreed_columns_and_joins_reasons():
    rows = parse_csv(inspections_csv([{"id": 1, "sku": "A", "outcome": "FAIL", "reasons": ["one", "two"]}]))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["reasons"] == "one | two"
    assert rows[0]["final_outcome"] == ""


def test_csv_defuses_spreadsheet_formulas():
    nasty = ["=HYPERLINK(\"http://x\")", "+1+1", "-2", "@SUM(A1)"]
    rows = parse_csv(inspections_csv([{"id": i, "sku": "A", "summary": s, "reasons": []} for i, s in enumerate(nasty)]))
    assert [r["summary"] for r in rows] == ["'" + s for s in nasty]


def test_csv_of_nothing_is_just_the_header():
    assert parse_csv(inspections_csv([])) == []


# ------------------------------------------------------------------ CSV API ---


def test_csv_endpoint_needs_login(client):
    assert client.get("/api/reports/inspections.csv").status_code == 401


def test_csv_endpoint_lists_inspections_and_honours_filters(client, sup, product, analyzer):
    submit(client, sup, passing())
    submit(client, sup, failing())
    r = client.get("/api/reports/inspections.csv", headers=sup)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    rows = parse_csv(r.text)
    assert sorted(x["outcome"] for x in rows) == ["FAIL", "PASS"]
    only_fail = parse_csv(client.get("/api/reports/inspections.csv?outcome=FAIL", headers=sup).text)
    assert [x["outcome"] for x in only_fail] == ["FAIL"]
    assert only_fail[0]["reasons"]  # a FAIL always carries its reasons
    assert only_fail[0]["created_by"] == "admin"


def test_csv_endpoint_rejects_a_bad_filter(client, sup):
    assert client.get("/api/reports/inspections.csv?outcome=MAYBE", headers=sup).status_code == 422


# ------------------------------------------------------------------ PDFs ---


def test_inspection_pdf_without_a_photo(client, sup, product):
    made = submit(client, sup, failing())
    r = client.get(f"/api/inspections/{made['id']}/report.pdf", headers=sup)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
    assert b"Result: FAIL" in r.content


def test_inspection_pdf_with_photo_and_feedback(client, sup, op, product):
    r = client.post(
        "/api/inspections",
        data={"sku": "TEST-SKU"},
        files={"file": ("p.png", png_bytes(), "image/png")},
        headers=op,
    )
    assert r.status_code == 201, r.text
    iid = r.json()["id"]
    pdf = client.get(f"/api/inspections/{iid}/report.pdf", headers=op)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert b"/Subtype /Image" in pdf.content  # the stored photo is embedded


def test_inspection_pdf_shows_human_review(client, sup, op, product, analyzer):
    analyzer.evidence = reviewing()
    made = submit(client, op, analyzer.evidence)
    assert made["outcome"] == "REVIEW"
    fb = client.post(
        f"/api/inspections/{made['id']}/feedback",
        json={"kind": "confirm", "new_outcome": "FAIL", "note": "crushed corner seen"},
        headers=op,
    )
    assert fb.status_code == 201, fb.text
    pdf = client.get(f"/api/inspections/{made['id']}/report.pdf", headers=op).content
    assert b"Final decision after human review: FAIL" in pdf
    assert b"crushed corner seen" in pdf


def test_inspection_pdf_unknown_id_and_no_login(client, sup):
    assert client.get("/api/inspections/9999/report.pdf", headers=sup).status_code == 404
    assert client.get("/api/inspections/1/report.pdf").status_code == 401


def test_pdf_text_is_escaped_and_non_latin_does_not_crash(client, sup, product):
    spec = dict(product)
    spec["name"] = "Tablet <b>5</b> & కార్టన్"  # markup and Telugu letters
    assert client.put("/api/products/TEST-SKU", json=spec, headers=sup).status_code == 200
    made = submit(client, sup, passing())
    r = client.get(f"/api/inspections/{made['id']}/report.pdf", headers=sup)
    assert r.status_code == 200 and r.content.startswith(b"%PDF")


def test_summary_pdf_for_an_empty_system(client, sup):
    r = client.get("/api/reports/summary.pdf", headers=sup)
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF")
    assert b"Inspections in this period: 0" in r.content


def test_summary_pdf_counts_and_needs_login(client, sup, product):
    submit(client, sup, passing())
    submit(client, sup, failing())
    r = client.get("/api/reports/summary.pdf?days=7", headers=sup)
    assert r.status_code == 200
    assert b"Inspections in this period: 2" in r.content
    assert b"Last 7 days" in r.content
    assert client.get("/api/reports/summary.pdf").status_code == 401
    assert client.get("/api/reports/summary.pdf?days=0", headers=sup).status_code == 422
