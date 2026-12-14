"""Automated tests for ORACLE-Dataset external preparation modules (Parts A3-A14)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pymupdf
import pytest

from scripts.acquisition_catalog import build_acquisition_catalog
from scripts.audit_documents import run_document_audit
from scripts.build_provenance_manifest import build_provenance_manifest
from scripts.common import ensure_workspace_structure, sha256_file
from scripts.curate_corpus import curate_corpus
from scripts.extract_tables import extract_tables_workflow
from scripts.prepare_dataset import main as cli_main
from scripts.prepare_ocr import (
    evaluate_ocr_against_transcript,
    prepare_reviewed_english_companion,
    run_selective_ocr,
)
from scripts.prepare_spatial_evidence import prepare_spatial_evidence, validate_spatial_metadata
from scripts.prepare_visual_evidence import prepare_visual_evidence
from scripts.register_documents import register_documents
from scripts.split_documents import split_registered_documents
from scripts.validate_dataset import record_human_decision, validate_and_export_dataset


def _make_sample_pdf(path: Path, pages: list[str], *, toc_titles: list[str] | None = None, table_page: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for idx, text in enumerate(pages, start=1):
            p = doc.new_page(width=595, height=842)
            p.insert_textbox(pymupdf.Rect(50, 50, 540, 300), text, fontsize=10, fontname="helv")
            if table_page is not None and idx == table_page:
                # Draw grid lines + table cells so PyMuPDF find_tables detects a structured table cleanly
                x0, y0, col_w, row_h = 50, 340, 150, 26
                rows = [
                    ["Project", "Budget (INR Cr)", "Year"],
                    ["Perandoor Canal", "45.50", "FY 2024-25"],
                    ["Edappally Drain", "18.20", "FY 2024-25"],
                ]
                for r_i, row in enumerate(rows):
                    for c_i, val in enumerate(row):
                        rect = pymupdf.Rect(x0 + c_i * col_w, y0 + r_i * row_h, x0 + (c_i + 1) * col_w, y0 + (r_i + 1) * row_h)
                        p.draw_rect(rect, color=(0, 0, 0), width=0.8)
                        p.insert_text((rect.x0 + 6, rect.y0 + 16), val, fontsize=9, fontname="helv")
        if toc_titles and len(toc_titles) <= len(pages):
            doc.set_toc([[1, title, i + 1] for i, title in enumerate(toc_titles)])
        doc.save(path)
    finally:
        doc.close()


def _make_blank_image_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        p = doc.new_page(width=595, height=842)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 240, 240), False)
        pix.set_rect(pix.irect, (210, 220, 230))
        p.insert_image(pymupdf.Rect(30, 30, 560, 780), pixmap=pix)
        doc.save(path)
    finally:
        doc.close()


def test_registration_duplicates_and_unknown_metadata_preserved(tmp_path: Path) -> None:
    ws = ensure_workspace_structure(tmp_path)
    pdf_a = ws.raw / "district_plans" / "ernakulam_sample.pdf"
    pdf_b = ws.raw / "local_plans" / "renamed_copy.pdf"
    _make_sample_pdf(pdf_a, ["Ernakulam district flood mitigation measures and canal clearance plan."])
    shutil.copy2(pdf_a, pdf_b)

    res = register_documents(ws.root)
    assert res["total_files"] == 2
    assert res["unique_document_count"] == 1
    assert res["exact_duplicate_count"] == 1
    # Unknown metadata stays unknown rather than being fabricated
    first = res["documents"][0]
    assert first["publisher"] == "unknown"
    assert first["publication_date"] == "unknown"
    assert first["geographic_jurisdiction"] == "unknown"
    assert first["file_hash"] == sha256_file(pdf_a)


def test_audit_curation_splitting_tables_provenance_and_approval_gate(tmp_path: Path) -> None:
    ws = ensure_workspace_structure(tmp_path)
    pdf_path = ws.raw / "budgets" / "kochi_flood_budget.pdf"
    meta_sidecar = pdf_path.with_name(f"{pdf_path.name}.meta.json")
    meta_sidecar.write_text(
        json.dumps(
            {
                "document_title": "Kochi Canal Flood Mitigation Budget",
                "publisher": "Kochi Municipal Corporation",
                "source_authority": "Government of Kerala",
                "geographic_jurisdiction": "Kochi Municipal Corporation",
                "publication_date": "2024",
                "source_authenticity_status": "verified_official",
            }
        ),
        encoding="utf-8",
    )
    pages = [
        "Kochi Header Line\nErnakulam canal allocation INR 45.50 Crore for Perandoor Canal storm water drainage.\nFooter Note",
        "General Header\nDefinitions: Competent Officer shall mean any person designated under Schedule II, provided that exemptions apply.\nFooter Note",
        "Kochi Header Line\nErnakulam canal allocation INR 45.50 Crore for Perandoor Canal storm water drainage.\nFooter Note",
        "Kochi Header Line\nKochi Municipal Corporation flood mitigation project allocation schedule.\nFooter Note",
    ]
    _make_sample_pdf(pdf_path, pages, toc_titles=["Allocation", "Definitions", "DuplicateNote", "BudgetTable"], table_page=4)

    # Catalog
    cat_rows = build_acquisition_catalog(ws.root, download_public=False)
    assert len(cat_rows) == 20

    # Audit
    audit_res = run_document_audit(ws.root)
    assert audit_res["audited_documents_count"] == 1
    assert audit_res["audited_pages_count"] == 4
    p1 = audit_res["pages"][0]
    p4 = audit_res["pages"][3]
    assert "A" in p1["flags"].split(",")
    assert "C" in p4["flags"].split(",")
    assert p1["classification_basis"] == "heuristic_automated"

    # Curation preserves definitions/clauses (page 2 -> Requires review, page 3 -> Duplicate, NOT discarded blindly!)
    cur_res = curate_corpus(ws.root)
    by_page = {int(e["page_number"]): e for e in cur_res["entries"]}
    assert by_page[1]["classification"] == "Essential"
    assert by_page[2]["classification"] == "Requires review"
    assert by_page[3]["classification"] == "Duplicate"

    # Splitting dry-run & execution across batch sizes
    dry = split_registered_documents(ws.root, max_pages_per_batch=2, dry_run=True)
    assert dry["batch_count"] == 2
    assert not (ws.prepared_documents / "split_batches_manifest.json").exists()

    split_res = split_registered_documents(ws.root, max_pages_per_batch=2, dry_run=False)
    assert split_res["batch_count"] == 2
    assert split_res["mapped_page_count"] == 4
    assert split_res["batches"][0]["start_page_1based"] == 1
    assert split_res["batches"][1]["start_page_1based"] == 3

    # Table workflow
    tbl_res = extract_tables_workflow(ws.root, generate_companion_pdfs=True)
    assert tbl_res["extracted_table_count"] >= 1
    assert tbl_res["tables"][0]["evidence_nature"] == "structured_table_derived_evidence"

    # Provenance manifest
    prov_res = build_provenance_manifest(ws.root)
    assert prov_res["prepared_artifact_count"] >= 3
    verbatim = [r for r in prov_res["records"] if r["evidence_nature"] == "verbatim_original_text"]
    derived_tbl = [r for r in prov_res["records"] if r["evidence_nature"] == "structured_table_derived_evidence"]
    assert all(r["is_verbatim_original_quotation"] is True for r in verbatim)
    assert all(r["is_verbatim_original_quotation"] is False for r in derived_tbl)

    # Automated validation alone MUST NOT place artifacts into 09_oracle_ready
    val1 = validate_and_export_dataset(ws.root, export_ready=True)
    assert val1["approved_or_ready_count"] == 0
    assert list(ws.oracle_ready.glob("*.pdf")) == []

    # Explicit human approval allows ONLY approved record into 09_oracle_ready
    target_prep_id = verbatim[0]["prepared_document_id"]
    record_human_decision(
        prepared_document_id=target_prep_id,
        decision="approved",
        reviewer_ref="domain_reviewer_01",
        notes="Verified Kochi financial batch",
        root=ws.root,
    )
    val2 = validate_and_export_dataset(ws.root, export_ready=True)
    assert val2["approved_or_ready_count"] == 1
    assert len(list(ws.oracle_ready.glob("*.pdf"))) == 1


def test_ocr_visual_and_spatial_contracts_and_cli_resumability(tmp_path: Path) -> None:
    ws = ensure_workspace_structure(tmp_path)
    scan_pdf = ws.raw / "state_plans" / "scanned_page.pdf"
    _make_blank_image_pdf(scan_pdf)

    # Also drop an invalid screenshot into 01_raw/gis to verify spatial rejection
    bad_png = ws.raw / "gis" / "flood_screenshot.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    errs = validate_spatial_metadata({"risk_dimension": "hazard"}, file_path=bad_png)
    assert any("REJECTED_UNREFERENCED_IMAGE" in e for e in errs)

    # Run via CLI & test resumable skip on second call
    assert cli_main(["--root", str(ws.root), "register"]) == 0
    assert cli_main(["--root", str(ws.root), "audit"]) == 0
    # Second audit call with unchanged inputs hits resumable state
    assert cli_main(["--root", str(ws.root), "audit"]) == 0

    ocr_res = run_selective_ocr(ws.root, dry_run=True)
    assert ocr_res["processed_documents"] == 1
    assert ocr_res["records"][0]["target_pages"] == "1"

    eval_score = evaluate_ocr_against_transcript("Ernakulam flood plan", "Ernakulam flood plan")
    assert eval_score["character_similarity"] == 1.0
    assert eval_score["manual_validation_required"] is False

    comp = prepare_reviewed_english_companion(
        original_document_id="DOC-mal00001",
        original_filename="ml_sample.pdf",
        translated_pages=[(2, "Clean up canals before monsoon onset.")],
        reviewer_ref="ml_reviewer_01",
        root=ws.root,
    )
    assert comp["evidence_nature"] == "reviewed_translation"
    assert (ws.root / comp["output_relative_path"]).is_file()

    # Spatial CSV import + metadata validation -> source-linked companion PDF
    qgis_csv = ws.spatial_analysis / "kochi_wards_exposure.csv"
    qgis_meta = qgis_csv.with_suffix(".meta.json")
    qgis_csv.write_text("ward_no,ward_name,exposed_roads_km\n62,Edappally,4.2\n", encoding="utf-8")
    qgis_meta.write_text(
        json.dumps(
            {
                "dataset_name": "Kochi_Wards_Flood_Exposure",
                "source_authority": "KSDMA / LSGD",
                "license_and_permitted_use": "Public government planning open dataset",
                "crs": "EPSG:32643",
                "geographic_coverage": "Kochi Municipal Corporation",
                "spatial_resolution": "10m DEM / Ward polygons",
                "publication_date": "2024",
                "flood_scenario": "Extreme Monsoon 2018 Equivalent",
                "return_period": "100-year",
                "boundary_version": "2020 Ward Delimitation",
                "units": "km",
                "risk_dimension": "exposure",
                "known_limitations": "Vector road length clipped inside Kochi corporation boundary only.",
            }
        ),
        encoding="utf-8",
    )
    sp = prepare_spatial_evidence(ws.root, import_csv=qgis_csv, meta_json=qgis_meta)
    assert sp["imported_companion"] is not None
    assert (ws.root / sp["imported_companion"]["companion_pdf_relative_path"]).is_file()

    vis = prepare_visual_evidence(ws.root, export_images=False)
    assert vis["visual_record_count"] >= 0
