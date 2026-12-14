"""Mandatory Original-Source Provenance Manifest Builder (Part A12)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.common import (
    PROVENANCE_EVIDENCE_NATURES,
    atomic_write_csv,
    atomic_write_json,
    deterministic_doc_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)

PROVENANCE_COLUMNS: tuple[str, ...] = (
    "prepared_document_id",
    "prepared_relative_path",
    "prepared_document_hash",
    "original_document_id",
    "original_document_hash",
    "original_publisher",
    "original_source_url",
    "original_pdf_pages",
    "printed_page_labels",
    "prepared_page_indices",
    "section_ids",
    "table_or_figure_ids",
    "processing_method",
    "evidence_nature",
    "is_verbatim_original_quotation",
    "transformation_history",
    "validation_status",
    "reviewer_ref",
)


def _format_int_list(vals: Sequence[int]) -> str:
    return ",".join(str(v) for v in vals)


def build_provenance_manifest(root: Path | str | None = None) -> dict[str, Any]:
    """
    Join registration, audit, split batches, OCR, table, visual, and spatial artifacts
    into a unified original-source provenance manifest and per-file sidecars.
    """
    paths = ensure_workspace_structure(root)
    doc_manifest = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id: dict[str, Mapping[str, Any]] = {
        str(d["document_id"]): d for d in (doc_manifest.get("documents") or []) if d.get("document_id")
    }
    split_manifest = read_json_safe(paths.prepared_documents / "split_batches_manifest.json") or {}
    table_manifest = read_json_safe(paths.extracted_tables / "table_manifest.json") or {}
    visual_manifest = read_json_safe(paths.visual_evidence / "visual_evidence_manifest.json") or {}
    spatial_manifest = read_json_safe(paths.spatial_analysis / "spatial_registry.json") or {}
    approvals = read_json_safe(paths.manifests / "human_approvals.json") or {}
    approvals_by_prep: dict[str, Mapping[str, Any]] = dict(approvals.get("approvals") or {})

    # Group page mappings from split batches
    mappings_by_prep: dict[str, list[Mapping[str, Any]]] = {}
    for mp in split_manifest.get("page_mappings") or []:
        mappings_by_prep.setdefault(str(mp["prepared_document_id"]), []).append(mp)

    entries: list[dict[str, Any]] = []
    seen_prep_paths: set[str] = set()

    # 1. Split PDF batches (verbatim native original pages)
    for batch in split_manifest.get("batches") or []:
        if batch.get("dry_run_only"):
            continue
        rel_path = str(batch.get("output_relative_path") or "")
        file_path = paths.root / rel_path
        if not rel_path or not file_path.is_file():
            continue
        seen_prep_paths.add(rel_path)

        orig_id = str(batch["original_document_id"])
        orig_meta = docs_by_id.get(orig_id) or {}
        prep_hash = sha256_file(file_path)
        prep_id = deterministic_doc_id(prep_hash)

        page_rows = sorted(
            mappings_by_prep.get(str(batch["prepared_document_id"]), []),
            key=lambda x: int(x["prepared_page_1based"]),
        )
        orig_pages = [int(r["original_page_1based"]) for r in page_rows] or list(
            range(int(batch["start_page_1based"]), int(batch["end_page_1based"]) + 1)
        )
        prep_pages = [int(r["prepared_page_1based"]) for r in page_rows] or list(range(1, len(orig_pages) + 1))
        printed_labels = [str(r.get("printed_page_label") or "") for r in page_rows if str(r.get("printed_page_label") or "")]
        approval = approvals_by_prep.get(prep_id) or {}

        record = {
            "prepared_document_id": prep_id,
            "prepared_relative_path": rel_path,
            "prepared_document_hash": prep_hash,
            "original_document_id": orig_id,
            "original_document_hash": str(orig_meta.get("file_hash") or "unknown"),
            "original_publisher": str(orig_meta.get("publisher") or "unknown"),
            "original_source_url": str(orig_meta.get("source_url") or "unknown"),
            "original_pdf_pages": _format_int_list(orig_pages),
            "printed_page_labels": "|".join(printed_labels),
            "prepared_page_indices": _format_int_list(prep_pages),
            "section_ids": str(batch.get("section_label") or ""),
            "table_or_figure_ids": "",
            "processing_method": f"pymupdf_split:{batch.get('split_strategy', 'unknown')}",
            "evidence_nature": "verbatim_original_text",
            "is_verbatim_original_quotation": True,
            "transformation_history": f"registered({orig_id}) -> audited -> split_batch(B{int(batch['batch_index']):03d})",
            "validation_status": str(approval.get("status") or "requires_review"),
            "reviewer_ref": str(approval.get("reviewer_ref") or ""),
            "page_mappings": [
                {
                    "prepared_page_1based": pp,
                    "original_page_1based": op,
                    "printed_page_label": (
                        str(page_rows[idx].get("printed_page_label") or "") if idx < len(page_rows) else ""
                    ),
                }
                for idx, (pp, op) in enumerate(zip(prep_pages, orig_pages))
            ],
        }
        entries.append(record)
        atomic_write_json(file_path.with_suffix(".provenance.json"), record)

    # 2. OCR searchable PDFs & reviewed translations
    for ocr_map_file in sorted(paths.searchable_pdfs.glob("*_ocr_page_map.json")):
        omap = read_json_safe(ocr_map_file) or {}
        orig_id = str(omap.get("original_document_id") or "")
        orig_meta = docs_by_id.get(orig_id) or {}
        ocr_pdf = paths.searchable_pdfs / f"{orig_id}_ocr_pages.pdf"
        if not ocr_pdf.is_file():
            continue
        rel_path = ocr_pdf.relative_to(paths.root).as_posix()
        seen_prep_paths.add(rel_path)
        prep_hash = sha256_file(ocr_pdf)
        prep_id = deterministic_doc_id(prep_hash)
        approval = approvals_by_prep.get(prep_id) or {}
        p_map = omap.get("page_map") or []
        orig_pages = [int(x["original_page_1based"]) for x in p_map]
        prep_pages = [int(x["prepared_page_1based"]) for x in p_map]
        record = {
            "prepared_document_id": prep_id,
            "prepared_relative_path": rel_path,
            "prepared_document_hash": prep_hash,
            "original_document_id": orig_id,
            "original_document_hash": str(orig_meta.get("file_hash") or "unknown"),
            "original_publisher": str(orig_meta.get("publisher") or "unknown"),
            "original_source_url": str(orig_meta.get("source_url") or "unknown"),
            "original_pdf_pages": _format_int_list(orig_pages),
            "printed_page_labels": "",
            "prepared_page_indices": _format_int_list(prep_pages),
            "section_ids": "selective_ocr_pages",
            "table_or_figure_ids": "",
            "processing_method": "ocrmypdf_selective_tesseract",
            "evidence_nature": "ocr_transcribed_text",
            "is_verbatim_original_quotation": False,
            "transformation_history": f"registered({orig_id}) -> audited(flag=B) -> selective_ocr",
            "validation_status": str(approval.get("status") or "requires_review"),
            "reviewer_ref": str(approval.get("reviewer_ref") or ""),
            "page_mappings": p_map,
        }
        entries.append(record)
        atomic_write_json(ocr_pdf.with_suffix(".provenance.json"), record)

    # 3. Companion table evidence PDFs (grouped per document)
    tables_by_comp_pdf: dict[str, list[Mapping[str, Any]]] = {}
    for tbl in table_manifest.get("tables") or []:
        rel = str(tbl.get("companion_pdf_relative_path") or "")
        if rel:
            tables_by_comp_pdf.setdefault(rel, []).append(tbl)
    for rel_path, tbls in sorted(tables_by_comp_pdf.items()):
        comp_pdf = paths.root / rel_path
        if not comp_pdf.is_file() or rel_path in seen_prep_paths:
            continue
        seen_prep_paths.add(rel_path)
        orig_id = str(tbls[0]["original_document_id"])
        orig_meta = docs_by_id.get(orig_id) or {}
        prep_hash = sha256_file(comp_pdf)
        prep_id = deterministic_doc_id(prep_hash)
        approval = approvals_by_prep.get(prep_id) or {}
        orig_pages = sorted({int(t["page_number"]) for t in tbls})
        table_ids = sorted({str(t["table_id"]) for t in tbls})
        if pymupdf is not None:
            with pymupdf.open(comp_pdf) as pdf:
                prep_pages = list(range(1, int(pdf.page_count) + 1))
        else:
            prep_pages = []
        record = {
            "prepared_document_id": prep_id,
            "prepared_relative_path": rel_path,
            "prepared_document_hash": prep_hash,
            "original_document_id": orig_id,
            "original_document_hash": str(orig_meta.get("file_hash") or "unknown"),
            "original_publisher": str(orig_meta.get("publisher") or "unknown"),
            "original_source_url": str(orig_meta.get("source_url") or "unknown"),
            "original_pdf_pages": _format_int_list(orig_pages),
            "printed_page_labels": "",
            "prepared_page_indices": _format_int_list(prep_pages),
            "section_ids": "prepared_tables_companion",
            "table_or_figure_ids": "|".join(table_ids),
            "processing_method": tbls[0].get("extractor_used", "pymupdf_native_find_tables"),
            "evidence_nature": "structured_table_derived_evidence",
            "is_verbatim_original_quotation": False,
            "transformation_history": f"registered({orig_id}) -> audited(flag=C) -> extract_tables -> companion_pdf",
            "validation_status": str(approval.get("status") or "requires_review"),
            "reviewer_ref": str(approval.get("reviewer_ref") or ""),
        }
        entries.append(record)
        atomic_write_json(comp_pdf.with_suffix(".provenance.json"), record)

    # 4. Validated visual companion PDFs
    vis_by_comp: dict[str, list[Mapping[str, Any]]] = {}
    for rec in visual_manifest.get("records") or []:
        rel = str(rec.get("companion_pdf_relative_path") or "")
        if rel:
            vis_by_comp.setdefault(rel, []).append(rec)
    for rel_path, recs in sorted(vis_by_comp.items()):
        comp_pdf = paths.root / rel_path
        if not comp_pdf.is_file() or rel_path in seen_prep_paths:
            continue
        seen_prep_paths.add(rel_path)
        orig_id = str(recs[0]["original_document_id"])
        orig_meta = docs_by_id.get(orig_id) or {}
        prep_hash = sha256_file(comp_pdf)
        prep_id = deterministic_doc_id(prep_hash)
        approval = approvals_by_prep.get(prep_id) or {}
        record = {
            "prepared_document_id": prep_id,
            "prepared_relative_path": rel_path,
            "prepared_document_hash": prep_hash,
            "original_document_id": orig_id,
            "original_document_hash": str(orig_meta.get("file_hash") or "unknown"),
            "original_publisher": str(orig_meta.get("publisher") or "unknown"),
            "original_source_url": str(orig_meta.get("source_url") or "unknown"),
            "original_pdf_pages": _format_int_list(sorted({int(r["original_page"]) for r in recs})),
            "printed_page_labels": "",
            "prepared_page_indices": "1..N",
            "section_ids": "visual_observations",
            "table_or_figure_ids": "|".join(sorted({str(r["figure_id"]) for r in recs})),
            "processing_method": "reviewed_visual_companion",
            "evidence_nature": "visual_observation",
            "is_verbatim_original_quotation": False,
            "transformation_history": f"registered({orig_id}) -> audited(flag=D) -> human_visual_review -> companion_pdf",
            "validation_status": str(approval.get("status") or "requires_review"),
            "reviewer_ref": str(approval.get("reviewer_ref") or ""),
        }
        entries.append(record)
        atomic_write_json(comp_pdf.with_suffix(".provenance.json"), record)

    # 5. Spatial companion PDFs imported from QGIS
    imp = spatial_manifest.get("imported_companion")
    if isinstance(imp, Mapping) and imp.get("companion_pdf_relative_path"):
        rel_path = str(imp["companion_pdf_relative_path"])
        comp_pdf = paths.root / rel_path
        if comp_pdf.is_file() and rel_path not in seen_prep_paths:
            prep_hash = sha256_file(comp_pdf)
            prep_id = deterministic_doc_id(prep_hash)
            meta = imp.get("metadata") or {}
            approval = approvals_by_prep.get(prep_id) or {}
            record = {
                "prepared_document_id": prep_id,
                "prepared_relative_path": rel_path,
                "prepared_document_hash": prep_hash,
                "original_document_id": str(imp.get("original_document_id") or prep_id),
                "original_document_hash": str(meta.get("source_hash") or prep_hash),
                "original_publisher": str(meta.get("source_authority") or "unknown"),
                "original_source_url": str(meta.get("source_url") or "unknown"),
                "original_pdf_pages": "1",
                "printed_page_labels": "",
                "prepared_page_indices": "1",
                "section_ids": f"gis:{meta.get('risk_dimension', 'exposure')}",
                "table_or_figure_ids": str(meta.get("dataset_name") or comp_pdf.stem),
                "processing_method": "external_qgis_spatial_summary",
                "evidence_nature": "computed_spatial_finding",
                "is_verbatim_original_quotation": False,
                "transformation_history": "external_qgis -> spatial_import -> companion_pdf",
                "validation_status": str(approval.get("status") or "requires_review"),
                "reviewer_ref": str(approval.get("reviewer_ref") or ""),
            }
            entries.append(record)
            atomic_write_json(comp_pdf.with_suffix(".provenance.json"), record)

    for entry in entries:
        if entry["evidence_nature"] not in PROVENANCE_EVIDENCE_NATURES:
            raise ValueError(f"Unsupported evidence_nature: {entry['evidence_nature']}")

    atomic_write_csv(paths.manifests / "provenance_manifest.csv", entries, PROVENANCE_COLUMNS)
    payload = {
        "schema_version": "oracle-provenance-manifest-1.0",
        "generated_at": utc_now_iso(),
        "prepared_artifact_count": len(entries),
        "evidence_natures_present": sorted({e["evidence_nature"] for e in entries}),
        "records": entries,
    }
    atomic_write_json(paths.manifests / "provenance_manifest.json", payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build mandatory original-source provenance manifests.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    args = parser.parse_args(argv)
    res = build_provenance_manifest(args.root)
    print(f"Built provenance manifest for {res['prepared_artifact_count']} prepared artifact(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
