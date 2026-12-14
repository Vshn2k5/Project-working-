"""Visual Evidence Registration, Image Export, and Companion Workflow (Part A10)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.audit_documents import run_document_audit
from scripts.common import (
    atomic_write_csv,
    atomic_write_json,
    deterministic_doc_id,
    deterministic_prefixed_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)
from scripts.prepare_ocr import _create_companion_pdf_from_text

VISUAL_MANIFEST_COLUMNS: tuple[str, ...] = (
    "figure_id",
    "original_document_id",
    "original_filename",
    "original_page",
    "visual_category",
    "original_caption",
    "extracted_observations",
    "measurement_units",
    "extraction_method",
    "review_status",
    "evidence_nature",
    "limitations",
    "exported_image_relative_path",
    "companion_pdf_relative_path",
)

_CAPTION_RE = re.compile(
    r"(?:Figure|Fig\.?|Map|Chart|Diagram|Plate|Photo)\s*[0-9A-Za-z.-]*\s*[:\-–.]\s*[^\n]{3,160}",
    re.IGNORECASE,
)


def _infer_visual_category(caption: str, page_text: str, *, drawings_count: int, image_count: int) -> str:
    combined = f"{caption} {page_text[:600]}".lower()
    if any(k in combined for k in ("map", "ward", "flood zone", "catchment", "hazard", "route")):
        return "planning_map_or_hazard_map"
    if any(k in combined for k in ("cross section", "schematic", "drawing", "engineering", "culvert", "profile")):
        return "engineering_diagram_or_drawing"
    if any(k in combined for k in ("chart", "graph", "histogram", "trend", "rainfall", "hydrograph")):
        return "statistical_graphic_or_chart"
    if image_count > 0 and drawings_count < 15:
        return "infrastructure_photograph_or_raster"
    return "visual_diagram_or_figure"


def prepare_visual_evidence(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
    min_image_dimension: int = 96,
    export_images: bool = True,
    reviewed_observations_file: Path | None = None,
) -> dict[str, Any]:
    """
    Identify meaningful non-decorative visuals on flagged pages, export PNG assets
    for human inspection, and build companion PDFs ONLY for validated visual records.
    Never infers numeric values from images or uses OCR alone to interpret charts.
    """
    paths = ensure_workspace_structure(root)
    audit_data = read_json_safe(paths.audit / "document_audit.json") or run_document_audit(paths.root, doc_ids=doc_ids)
    manifest = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id = {str(d["document_id"]): d for d in (manifest.get("documents") or [])}

    reviewed_map: dict[str, Mapping[str, Any]] = {}
    if reviewed_observations_file and reviewed_observations_file.is_file():
        loaded = read_json_safe(reviewed_observations_file) or {}
        for item in loaded.get("observations") or []:
            fid = str(item.get("figure_id") or "")
            if fid:
                reviewed_map[fid] = item

    wanted = set(doc_ids) if doc_ids else None
    flagged_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in audit_data.get("pages") or []:
        did = str(row["document_id"])
        if wanted is not None and did not in wanted:
            continue
        flags = set(str(row.get("flags") or "").split(","))
        if "D" in flags or "E" in flags:
            flagged_by_doc.setdefault(did, []).append(row)

    visual_records: list[dict[str, Any]] = []
    validated_companion_count = 0

    for doc_id, page_rows in sorted(flagged_by_doc.items()):
        doc_meta = docs_by_id.get(doc_id)
        if not doc_meta:
            continue
        pdf_path = paths.root / str(doc_meta["relative_path"])
        if pymupdf is None or not pdf_path.is_file():
            continue

        validated_pages_for_pdf: list[tuple[int, str]] = []
        with pymupdf.open(pdf_path) as doc:
            for p_row in sorted(page_rows, key=lambda r: int(r["page_number"])):
                p_num = int(p_row["page_number"])
                if p_num < 1 or p_num > doc.page_count:
                    continue
                page = doc[p_num - 1]
                p_text = str(page.get_text("text") or "").strip()
                imgs = page.get_images(full=True)
                cdraw_fn = getattr(page, "get_cdrawings", None)
                drawings = len((cdraw_fn() if callable(cdraw_fn) else page.get_drawings()) or [])

                # Skip small decorative logos/icons when drawings are also minimal
                meaningful_img = False
                for info in imgs:
                    w = int(info[2] or 0)
                    h = int(info[3] or 0)
                    if w >= min_image_dimension and h >= min_image_dimension:
                        meaningful_img = True
                        break
                if not meaningful_img and drawings < 25:
                    continue

                captions = [m.group(0).strip() for m in _CAPTION_RE.finditer(p_text)]
                if not captions:
                    captions = [f"Unlabelled visual on page {p_num}"]

                exported_rel = ""
                if export_images:
                    img_dir = paths.visual_evidence / doc_id
                    img_dir.mkdir(parents=True, exist_ok=True)
                    out_png = img_dir / f"{doc_id}_p{p_num:03d}_visual.png"
                    if not out_png.is_file():
                        pix = page.get_pixmap(dpi=150)
                        pix.save(str(out_png))
                    exported_rel = out_png.relative_to(paths.root).as_posix()

                for cap_idx, caption in enumerate(captions, start=1):
                    fig_id = deterministic_prefixed_id("FIG", f"{doc_id}:p{p_num}:{cap_idx}")
                    review_entry = reviewed_map.get(fig_id) or {}
                    review_status = str(review_entry.get("review_status") or "requires_review")
                    observations = str(review_entry.get("extracted_observations") or "").strip()
                    units = str(review_entry.get("measurement_units") or "unspecified").strip()
                    category = _infer_visual_category(
                        caption, p_text, drawings_count=drawings, image_count=len(imgs)
                    )
                    comp_rel = ""
                    if review_status == "validated" and observations:
                        comp_pdf = paths.visual_evidence / doc_id / f"{doc_id}_visual_evidence_companion.pdf"
                        comp_rel = comp_pdf.relative_to(paths.root).as_posix()
                        validated_pages_for_pdf.append(
                            (
                                p_num,
                                f"Figure ID: {fig_id} ({category})\n"
                                f"Caption: {caption}\n"
                                f"Units: {units}\n"
                                f"Evidence Nature: visual_observation (validated human observation; not inferred by OCR)\n"
                                f"Observations: {observations}\n",
                            )
                        )

                    visual_records.append(
                        {
                            "figure_id": fig_id,
                            "original_document_id": doc_id,
                            "original_filename": doc_meta.get("original_filename", pdf_path.name),
                            "original_page": p_num,
                            "visual_category": category,
                            "original_caption": caption,
                            "extracted_observations": observations,
                            "measurement_units": units,
                            "extraction_method": (
                                "pymupdf_page_pixmap_export_and_caption_detection"
                                if not observations
                                else "pymupdf_export_plus_reviewed_observation"
                            ),
                            "review_status": review_status,
                            "evidence_nature": "visual_observation",
                            "limitations": (
                                "Visual values are not automatically inferred by OCR or vision models; "
                                "requires human/domain verification before companion PDF export."
                            ),
                            "exported_image_relative_path": exported_rel,
                            "companion_pdf_relative_path": comp_rel,
                        }
                    )

        if validated_pages_for_pdf:
            comp_pdf = paths.visual_evidence / doc_id / f"{doc_id}_visual_evidence_companion.pdf"
            _create_companion_pdf_from_text(
                title=f"Validated Visual Evidence Companion — {doc_meta.get('original_filename', pdf_path.name)}",
                header_meta={
                    "Original Document ID": doc_id,
                    "Evidence Nature": "visual_observation",
                    "Validation Status": "validated",
                },
                pages=validated_pages_for_pdf,
                out_path=comp_pdf,
            )
            validated_companion_count += 1

    atomic_write_csv(
        paths.visual_evidence / "visual_evidence_manifest.csv",
        visual_records,
        VISUAL_MANIFEST_COLUMNS,
    )
    atomic_write_json(
        paths.visual_evidence / "visual_evidence_manifest.json",
        {
            "schema_version": "oracle-visual-evidence-1.0",
            "generated_at": utc_now_iso(),
            "visual_record_count": len(visual_records),
            "validated_companion_pdfs_created": validated_companion_count,
            "records": visual_records,
        },
    )
    return {
        "visual_record_count": len(visual_records),
        "validated_companion_pdfs_created": validated_companion_count,
        "records": visual_records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register and export meaningful visual evidence for inspection.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Specific DOC-ID(s).")
    parser.add_argument("--no-export-images", action="store_true", help="Register visuals without rendering PNGs.")
    parser.add_argument("--observations-json", type=Path, default=None, help="Optional reviewed observations JSON.")
    args = parser.parse_args(argv)
    res = prepare_visual_evidence(
        args.root,
        doc_ids=args.doc_id,
        export_images=not args.no_export_images,
        reviewed_observations_file=args.observations_json,
    )
    print(
        f"Registered {res['visual_record_count']} visual item(s); "
        f"validated companion PDFs created={res['validated_companion_pdfs_created']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
