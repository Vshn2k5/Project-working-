"""Page-Level PDF and Document Audit Script (Part A5)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.common import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    ensure_workspace_structure,
    read_json_safe,
    sha256_text,
    utc_now_iso,
)
from scripts.register_documents import register_documents

DOCUMENT_AUDIT_COLUMNS: tuple[str, ...] = (
    "document_id",
    "original_filename",
    "relative_path",
    "document_category",
    "page_count",
    "usable_native_pages",
    "ocr_required_pages",
    "complex_table_pages",
    "visual_evidence_pages",
    "spatial_evidence_pages",
    "manual_review_pages",
    "malayalam_pages",
    "duplicate_pages",
    "total_extracted_chars",
    "broken_encoding_pages",
    "repeated_header_lines",
    "repeated_footer_lines",
    "recommended_preprocessing",
    "classification_basis",
    "audited_at",
)

PAGE_AUDIT_COLUMNS: tuple[str, ...] = (
    "document_id",
    "page_number",
    "printed_page_label",
    "native_text_available",
    "extracted_text_length",
    "text_quality",
    "replacement_char_count",
    "broken_text_encoding",
    "english_char_count",
    "malayalam_char_count",
    "script_presence",
    "image_count",
    "image_coverage_ratio",
    "image_dominated",
    "likely_scanned",
    "potential_tables_count",
    "complex_layout",
    "vector_drawings_count",
    "maps_or_diagrams_signal",
    "has_repeated_header_or_footer",
    "empty_or_unreadable",
    "duplicate_of_page",
    "page_text_sha256",
    "flags",
    "flag_descriptions",
    "classification_basis",
    "text_preview",
)

_MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
_ENGLISH_RE = re.compile(r"[A-Za-z]")
_CID_OR_GARBAGE_RE = re.compile(r"\(cid:\d+\)|[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MAP_SPATIAL_RE = re.compile(
    r"\b(?:map|gis|latitude|longitude|crs|epsg|watershed|catchment|inundation\s+zone|"
    r"hazard\s+map|flood\s+zone|scale\s*1\s*[:/]\s*\d+|contour|elevation|ward\s+map)\b",
    re.IGNORECASE,
)
_VISUAL_RE = re.compile(
    r"\b(?:figure|fig\.?|chart|graph|diagram|schematic|cross[- ]?section|photo(?:graph)?|plate)\b",
    re.IGNORECASE,
)
_COLUMNAR_LINE_RE = re.compile(r"(?:\S+\s{2,}){2,}\S+|\b(?:INR|Rs\.?|Crore|Lakh|\d+%)\b", re.IGNORECASE)

FLAG_MEANINGS: dict[str, str] = {
    "A": "Usable native text",
    "B": "OCR required",
    "C": "Complex table processing required",
    "D": "Visual evidence review required",
    "E": "Spatial or GIS evidence processing required",
    "F": "Unreadable or manual review required",
}


def _compute_image_coverage(page: Any) -> tuple[int, float]:
    rect = page.rect
    page_area = max(float(rect.width * rect.height), 1.0)
    covered_area = 0.0
    info_fn = getattr(page, "get_image_info", None)
    if callable(info_fn):
        infos = info_fn(xrefs=False) or []
        for entry in infos:
            bbox = entry.get("bbox") if isinstance(entry, dict) else None
            if bbox and len(bbox) == 4:
                w = max(0.0, float(bbox[2]) - float(bbox[0]))
                h = max(0.0, float(bbox[3]) - float(bbox[1]))
                covered_area += w * h
        ratio = min(1.0, covered_area / page_area)
        return len(infos), round(ratio, 4)

    images = page.get_images(full=True)
    for info in images:
        xref = info[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        for r in rects:
            covered_area += max(0.0, float(r.width * r.height))
    ratio = min(1.0, covered_area / page_area)
    return len(images), round(ratio, 4)


def _detect_multi_column_layout(blocks: Sequence[tuple[Any, ...]]) -> bool:
    text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()]
    if len(text_blocks) < 4:
        return False
    left_starts = sum(1 for b in text_blocks if float(b[0]) < 240.0)
    right_starts = sum(1 for b in text_blocks if float(b[0]) >= 270.0)
    return left_starts >= 2 and right_starts >= 2


def _detect_potential_tables(
    page: Any,
    text: str,
    *,
    drawing_count: int,
    drawings: Sequence[Mapping[str, Any]] | None = None,
    deep_tables: bool = False,
) -> int:
    table_count = 0
    if text:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        aligned_lines = sum(1 for ln in lines if len(_COLUMNAR_LINE_RE.findall(ln)) >= 1)
        numeric_heavy_lines = sum(1 for ln in lines if len(re.findall(r"\d+(?:\.\d+)?", ln)) >= 3)
        if aligned_lines >= 4 or numeric_heavy_lines >= 5:
            table_count = 1

    # Fast grid-geometry check directly from pre-fetched vector drawings (avoids costly full-page find_tables on maps/charts)
    if table_count == 0 and drawings:
        cell_rects = 0
        horiz_lines = 0
        vert_lines = 0
        for dr in drawings[:1500]:
            items = dr.get("items") or ()
            for item in items:
                if not item:
                    continue
                op = item[0]
                if op == "re" and len(item) >= 2:
                    r = item[1]
                    if isinstance(r, (tuple, list)) and len(r) >= 4:
                        w = abs(float(r[2]) - float(r[0]))
                        h = abs(float(r[3]) - float(r[1]))
                    else:
                        w = abs(float(getattr(r, "width", 0.0)))
                        h = abs(float(getattr(r, "height", 0.0)))
                    if 20.0 <= w <= 520.0 and 10.0 <= h <= 120.0:
                        cell_rects += 1
                    elif h <= 2.5 and w >= 30.0:
                        horiz_lines += 1
                    elif w <= 2.5 and h >= 12.0:
                        vert_lines += 1
                elif op == "l" and len(item) >= 3:
                    p1, p2 = item[1], item[2]
                    x1, y1 = (float(p1[0]), float(p1[1])) if isinstance(p1, (tuple, list)) else (float(p1.x), float(p1.y))
                    x2, y2 = (float(p2[0]), float(p2[1])) if isinstance(p2, (tuple, list)) else (float(p2.x), float(p2.y))
                    dx = abs(x2 - x1)
                    dy = abs(y2 - y1)
                    if dy <= 2.5 and dx >= 30.0:
                        horiz_lines += 1
                    elif dx <= 2.5 and dy >= 12.0:
                        vert_lines += 1
            if cell_rects >= 6 or (horiz_lines >= 4 and vert_lines >= 3):
                table_count = 1
                break

    # Optional deep geometric find_tables pass (disabled by default during bulk page-level audit for scalability)
    if deep_tables and table_count == 0 and 6 <= drawing_count <= 250:
        try:
            finder = getattr(page, "find_tables", None)
            if callable(finder):
                found = finder(strategy="lines")
                tables = getattr(found, "tables", None) or []
                table_count = len(tables)
        except Exception:
            pass
    return table_count


def _detect_repeated_margin_lines(page_texts: Sequence[str]) -> tuple[set[str], set[str]]:
    if len(page_texts) < 3:
        return set(), set()
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for text in page_texts:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        top_norm = re.sub(r"\b\d+\b", "<NUM>", lines[0])
        bot_norm = re.sub(r"\b\d+\b", "<NUM>", lines[-1])
        if 3 <= len(top_norm) <= 120:
            top_counts[top_norm] += 1
        if 3 <= len(bot_norm) <= 120:
            bottom_counts[bot_norm] += 1
    threshold = max(3, int(len(page_texts) * 0.45))
    repeated_headers = {k for k, v in top_counts.items() if v >= threshold}
    repeated_footers = {k for k, v in bottom_counts.items() if v >= threshold}
    return repeated_headers, repeated_footers


def audit_pdf_document(pdf_path: Path, doc_meta: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run non-destructive PyMuPDF page-level inspection on a PDF file."""
    if pymupdf is None:
        raise RuntimeError("PyMuPDF (pymupdf) is required to audit PDF documents.")

    doc_id = str(doc_meta["document_id"])
    now_iso = utc_now_iso()
    page_rows: list[dict[str, Any]] = []

    with pymupdf.open(pdf_path) as pdf:
        raw_texts = [str(p.get_text("text") or "").strip() for p in pdf]
        repeated_headers, repeated_footers = _detect_repeated_margin_lines(raw_texts)
        seen_page_hashes: dict[str, int] = {}

        for idx, page in enumerate(pdf):
            page_num = idx + 1
            text = raw_texts[idx]
            char_len = len(text)
            repl_chars = text.count("\ufffd")
            cid_or_ctrl = len(_CID_OR_GARBAGE_RE.findall(text))
            en_chars = len(_ENGLISH_RE.findall(text))
            ml_chars = len(_MALAYALAM_RE.findall(text))
            alnum_or_ml = en_chars + ml_chars + len(re.findall(r"\d", text))

            if char_len == 0:
                printable_ratio = 0.0
                broken_encoding = False
            else:
                printable_ratio = alnum_or_ml / max(len(re.sub(r"\s+", "", text)), 1)
                broken_encoding = (
                    repl_chars >= 3
                    or (repl_chars / max(char_len, 1)) > 0.02
                    or cid_or_ctrl >= 3
                    or (char_len >= 40 and printable_ratio < 0.35 and ml_chars == 0)
                )

            if ml_chars > 0 and en_chars > 0:
                script_presence = "english+malayalam"
            elif ml_chars > 0:
                script_presence = "malayalam"
            elif en_chars > 0:
                script_presence = "english"
            else:
                script_presence = "none_detected"

            img_count, img_cov = _compute_image_coverage(page)
            image_dominated = img_count > 0 and img_cov >= 0.45
            likely_scanned = (char_len < 80 and img_count > 0) or (image_dominated and char_len < 200)
            native_text_available = char_len >= 40 and not broken_encoding

            raw_blocks = page.get_text("blocks")
            blocks = raw_blocks if isinstance(raw_blocks, list) else []
            complex_layout = _detect_multi_column_layout(blocks)
            cdrawings_fn = getattr(page, "get_cdrawings", None)
            cdrawings = (cdrawings_fn() if callable(cdrawings_fn) else page.get_drawings()) or []
            drawings_count = len(cdrawings)
            tables_count = _detect_potential_tables(
                page,
                text,
                drawing_count=drawings_count,
                drawings=cdrawings,
            )

            has_visual_signal = (
                bool(_VISUAL_RE.search(text))
                or (img_count > 0 and char_len >= 80)
                or drawings_count >= 25
            )
            has_spatial_signal = bool(_MAP_SPATIAL_RE.search(text)) or (drawings_count >= 120 and img_count > 0)

            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            has_repeated_hf = False
            if lines:
                t_norm = re.sub(r"\b\d+\b", "<NUM>", lines[0])
                b_norm = re.sub(r"\b\d+\b", "<NUM>", lines[-1])
                has_repeated_hf = t_norm in repeated_headers or b_norm in repeated_footers

            empty_or_unreadable = (char_len == 0 and img_count == 0) or (broken_encoding and img_count == 0)

            norm_for_hash = re.sub(r"\s+", " ", text).strip()
            page_hash = sha256_text(norm_for_hash) if norm_for_hash else ""
            dup_of_page: int | None = None
            if page_hash:
                if page_hash in seen_page_hashes:
                    dup_of_page = seen_page_hashes[page_hash]
                else:
                    seen_page_hashes[page_hash] = page_num

            if char_len == 0:
                text_quality = "empty"
            elif broken_encoding:
                text_quality = "broken_encoding"
            elif char_len < 80:
                text_quality = "sparse_fragment"
            else:
                text_quality = "usable_native"

            flags: list[str] = []
            if native_text_available and not likely_scanned:
                flags.append("A")
            if likely_scanned or (broken_encoding and img_count > 0):
                flags.append("B")
            if tables_count > 0:
                flags.append("C")
            if has_visual_signal or image_dominated:
                flags.append("D")
            if has_spatial_signal:
                flags.append("E")
            if empty_or_unreadable or broken_encoding or complex_layout:
                flags.append("F")
            if not flags:
                flags.append("F")

            try:
                printed_label = str(page.get_label() or "").strip()
            except Exception:
                printed_label = ""

            page_rows.append(
                {
                    "document_id": doc_id,
                    "page_number": page_num,
                    "printed_page_label": printed_label,
                    "native_text_available": native_text_available,
                    "extracted_text_length": char_len,
                    "text_quality": text_quality,
                    "replacement_char_count": repl_chars,
                    "broken_text_encoding": broken_encoding,
                    "english_char_count": en_chars,
                    "malayalam_char_count": ml_chars,
                    "script_presence": script_presence,
                    "image_count": img_count,
                    "image_coverage_ratio": img_cov,
                    "image_dominated": image_dominated,
                    "likely_scanned": likely_scanned,
                    "potential_tables_count": tables_count,
                    "complex_layout": complex_layout,
                    "vector_drawings_count": drawings_count,
                    "maps_or_diagrams_signal": has_spatial_signal or (drawings_count >= 25),
                    "has_repeated_header_or_footer": has_repeated_hf,
                    "empty_or_unreadable": empty_or_unreadable,
                    "duplicate_of_page": "" if dup_of_page is None else dup_of_page,
                    "page_text_sha256": page_hash,
                    "flags": ",".join(flags),
                    "flag_descriptions": "; ".join(FLAG_MEANINGS[f] for f in flags),
                    "classification_basis": "heuristic_automated",
                    "text_preview": re.sub(r"\s+", " ", text)[:140],
                }
            )

    rec_steps: list[str] = []
    if any("B" in r["flags"].split(",") for r in page_rows):
        rec_steps.append("selective_ocr")
    if any("C" in r["flags"].split(",") for r in page_rows):
        rec_steps.append("table_preparation")
    if any("D" in r["flags"].split(",") for r in page_rows):
        rec_steps.append("visual_evidence_review")
    if any("E" in r["flags"].split(",") for r in page_rows):
        rec_steps.append("spatial_gis_review")
    if len(page_rows) > 50:
        rec_steps.append("logical_batch_splitting")
    if not rec_steps:
        rec_steps.append("direct_native_text_curation")

    doc_summary = {
        "document_id": doc_id,
        "original_filename": doc_meta.get("original_filename", pdf_path.name),
        "relative_path": doc_meta.get("relative_path", ""),
        "document_category": doc_meta.get("document_category", "uncategorized"),
        "page_count": len(page_rows),
        "usable_native_pages": sum(1 for r in page_rows if "A" in r["flags"].split(",")),
        "ocr_required_pages": sum(1 for r in page_rows if "B" in r["flags"].split(",")),
        "complex_table_pages": sum(1 for r in page_rows if "C" in r["flags"].split(",")),
        "visual_evidence_pages": sum(1 for r in page_rows if "D" in r["flags"].split(",")),
        "spatial_evidence_pages": sum(1 for r in page_rows if "E" in r["flags"].split(",")),
        "manual_review_pages": sum(1 for r in page_rows if "F" in r["flags"].split(",")),
        "malayalam_pages": sum(1 for r in page_rows if int(r["malayalam_char_count"]) > 0),
        "duplicate_pages": sum(1 for r in page_rows if str(r["duplicate_of_page"]).strip() != ""),
        "total_extracted_chars": sum(int(r["extracted_text_length"]) for r in page_rows),
        "broken_encoding_pages": sum(1 for r in page_rows if r["broken_text_encoding"]),
        "repeated_header_lines": len(repeated_headers),
        "repeated_footer_lines": len(repeated_footers),
        "recommended_preprocessing": "|".join(rec_steps),
        "classification_basis": "heuristic_automated",
        "audited_at": now_iso,
    }
    return doc_summary, page_rows


def run_document_audit(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit all registered non-duplicate PDFs (auto-registering 01_raw first if needed)."""
    paths = ensure_workspace_structure(root)
    manifest_json = paths.manifests / "document_manifest.json"
    if not manifest_json.is_file():
        manifest = register_documents(paths.root)
    else:
        manifest = read_json_safe(manifest_json) or register_documents(paths.root)

    wanted = set(doc_ids) if doc_ids else None
    doc_summaries: list[dict[str, Any]] = []
    all_pages: list[dict[str, Any]] = []
    skipped_non_pdf: list[str] = []

    for doc in manifest.get("documents") or []:
        doc_id = str(doc.get("document_id") or "")
        if wanted is not None and doc_id not in wanted:
            continue
        if doc.get("is_exact_duplicate"):
            continue
        rel = str(doc.get("relative_path") or "")
        file_path = paths.root / rel
        if file_path.suffix.lower() != ".pdf" or not file_path.is_file():
            skipped_non_pdf.append(rel)
            continue
        summary, pages = audit_pdf_document(file_path, doc)
        doc_summaries.append(summary)
        all_pages.extend(pages)

    atomic_write_csv(paths.audit / "document_audit.csv", doc_summaries, DOCUMENT_AUDIT_COLUMNS)
    atomic_write_csv(paths.audit / "page_audit.csv", all_pages, PAGE_AUDIT_COLUMNS)
    payload = {
        "schema_version": "oracle-document-audit-1.0",
        "generated_at": utc_now_iso(),
        "classification_note": (
            "All flags generated by audit_documents.py are 'heuristic_automated' detections "
            "and must be kept distinct from human-validated classifications."
        ),
        "flag_legend": FLAG_MEANINGS,
        "audited_documents_count": len(doc_summaries),
        "audited_pages_count": len(all_pages),
        "skipped_non_pdf": skipped_non_pdf,
        "documents": doc_summaries,
        "pages": all_pages,
    }
    atomic_write_json(paths.audit / "document_audit.json", payload)

    md_lines = [
        "# ORACLE-Dataset Page-Level Document Audit Summary",
        "",
        f"- **Generated:** {payload['generated_at']}",
        f"- **Classification Basis:** `heuristic_automated` (requires human review before final corpus approval)",
        f"- **Documents Audited:** {len(doc_summaries)}",
        f"- **Pages Audited:** {len(all_pages)}",
        "",
        "| Doc ID | File | Pages | A (Native) | B (OCR) | C (Tables) | D (Visual) | E (Spatial) | F (Review) | Recommended |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for s in doc_summaries:
        md_lines.append(
            f"| {s['document_id']} | {s['original_filename']} | {s['page_count']} | "
            f"{s['usable_native_pages']} | {s['ocr_required_pages']} | {s['complex_table_pages']} | "
            f"{s['visual_evidence_pages']} | {s['spatial_evidence_pages']} | {s['manual_review_pages']} | "
            f"`{s['recommended_preprocessing']}` |"
        )
    atomic_write_text(paths.audit / "audit_summary.md", "\n".join(md_lines) + "\n")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PyMuPDF page-level audit on 01_raw PDFs.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Specific DOC-ID(s) to audit.")
    args = parser.parse_args(argv)
    res = run_document_audit(args.root, doc_ids=args.doc_id)
    print(
        f"Audited {res['audited_documents_count']} PDF(s), "
        f"{res['audited_pages_count']} page(s) -> 02_document_audit/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
