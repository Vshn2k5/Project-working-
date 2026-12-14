"""Selective OCR Preparation and Quality Evaluation Workflow (Part A8)."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.audit_documents import run_document_audit
from scripts.common import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    detect_capabilities,
    deterministic_doc_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)

OCR_MANIFEST_COLUMNS: tuple[str, ...] = (
    "document_id",
    "original_filename",
    "target_pages",
    "broken_text_pages",
    "requested_languages",
    "available_languages",
    "status",
    "output_relative_path",
    "output_document_id",
    "output_sha256",
    "failure_reason",
    "companion_translation_required",
    "processed_at",
)


def _create_companion_pdf_from_text(
    *,
    title: str,
    header_meta: Mapping[str, Any],
    pages: Sequence[tuple[int, str]],
    out_path: Path,
) -> Path:
    """Create a clean searchable companion PDF using PyMuPDF preserving page attributions."""
    if pymupdf is None:
        raise RuntimeError("PyMuPDF (pymupdf) is required to build companion PDFs.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        cover = doc.new_page(width=595, height=842)
        cover_lines = [
            title,
            "=" * min(len(title), 72),
            "",
        ]
        for k, v in header_meta.items():
            cover_lines.append(f"{k}: {v}")
        cover.insert_text((48, 56), "\n".join(cover_lines), fontsize=10, fontname="helv")

        for orig_page, content in pages:
            p = doc.new_page(width=595, height=842)
            body = f"[Original Document Page {orig_page}]\n\n{content}".strip()
            p.insert_textbox(pymupdf.Rect(48, 48, 547, 794), body, fontsize=9.5, fontname="helv")
        doc.save(out_path)
    finally:
        doc.close()
    return out_path


def evaluate_ocr_against_transcript(ocr_text: str, reference_transcript: str) -> dict[str, Any]:
    """Measure character similarity and word overlap against a manual reference transcript."""
    norm_ocr = re.sub(r"\s+", " ", ocr_text or "").strip()
    norm_ref = re.sub(r"\s+", " ", reference_transcript or "").strip()
    if not norm_ref:
        raise ValueError("reference_transcript cannot be empty.")
    char_similarity = round(SequenceMatcher(None, norm_ref, norm_ocr).ratio(), 4)
    ref_words = set(re.findall(r"\w+", norm_ref.lower()))
    ocr_words = set(re.findall(r"\w+", norm_ocr.lower()))
    word_recall = round(len(ref_words & ocr_words) / max(len(ref_words), 1), 4)
    return {
        "reference_chars": len(norm_ref),
        "ocr_chars": len(norm_ocr),
        "character_similarity": char_similarity,
        "word_recall": word_recall,
        "manual_validation_required": char_similarity < 0.90,
    }


def _select_pages_for_ocr(page_rows: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[int]]:
    ocr_pages: list[int] = []
    broken_pages: list[int] = []
    for row in sorted(page_rows, key=lambda r: int(r["page_number"])):
        p_num = int(row["page_number"])
        flags = set(str(row.get("flags") or "").split(","))
        broken = bool(row.get("broken_text_encoding"))
        if broken:
            broken_pages.append(p_num)
        if "B" in flags or broken:
            ocr_pages.append(p_num)
    return ocr_pages, broken_pages


def _validate_searchable_pdf(pdf_path: Path, expected_pages: int) -> tuple[bool, str]:
    if pymupdf is None:
        return True, "pymupdf_unavailable_unverified"
    try:
        with pymupdf.open(pdf_path) as doc:
            if int(doc.page_count) != expected_pages:
                return False, f"page_count_mismatch:{doc.page_count}!={expected_pages}"
            extracted = sum(len(str(p.get_text("text") or "").strip()) for p in doc)
            if extracted == 0:
                return False, "zero_text_after_ocr"
        return True, "validated_searchable"
    except Exception as exc:
        return False, f"pdf_open_failed:{type(exc).__name__}"


def prepare_reviewed_english_companion(
    *,
    original_document_id: str,
    original_filename: str,
    translated_pages: Sequence[tuple[int, str]],
    reviewer_ref: str,
    limitations: str = "Reviewed English companion derived from Malayalam source; original Malayalam PDF preserved.",
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Create a reviewed English companion PDF preserving source page provenance when Malayalam OCR is inadequate."""
    paths = ensure_workspace_structure(root)
    out_pdf = paths.searchable_pdfs / f"{original_document_id}_reviewed_en_companion.pdf"
    _create_companion_pdf_from_text(
        title=f"Reviewed English Companion for {original_filename}",
        header_meta={
            "Original Document ID": original_document_id,
            "Original Filename": original_filename,
            "Evidence Nature": "reviewed_translation",
            "Reviewer Reference": reviewer_ref,
            "Limitations": limitations,
        },
        pages=translated_pages,
        out_path=out_pdf,
    )
    out_hash = sha256_file(out_pdf)
    return {
        "prepared_document_id": deterministic_doc_id(out_hash),
        "original_document_id": original_document_id,
        "output_relative_path": out_pdf.relative_to(paths.root).as_posix(),
        "output_sha256": out_hash,
        "evidence_nature": "reviewed_translation",
        "reviewer_ref": reviewer_ref,
        "mapped_original_pages": [p for p, _ in translated_pages],
    }


def run_selective_ocr(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
    languages: str = "eng",
    workers: int = 2,
    timeout_seconds: int = 300,
    deskew: bool = True,
    rotate_pages: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Run selective OCR exclusively on pages flagged B (OCR required) or broken text encoding.
    Never modifies original files in 01_raw/. Reports missing OCRmyPDF/Tesseract cleanly.
    """
    paths = ensure_workspace_structure(root)
    caps = detect_capabilities()
    audit_path = paths.audit / "document_audit.json"
    audit_data = read_json_safe(audit_path) or run_document_audit(paths.root, doc_ids=doc_ids)
    manifest = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id = {str(d["document_id"]): d for d in (manifest.get("documents") or [])}

    wanted = set(doc_ids) if doc_ids else None
    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in audit_data.get("pages") or []:
        did = str(row["document_id"])
        if wanted is not None and did not in wanted:
            continue
        pages_by_doc.setdefault(did, []).append(row)

    req_langs = [x.strip() for x in languages.split("+") if x.strip()]
    avail_langs = set(caps.tesseract_languages)
    missing_langs = [lang for lang in req_langs if lang not in avail_langs] if caps.tesseract_path else req_langs
    ocr_engine_ready = bool(caps.ocrmypdf_path or caps.ocrmypdf_version) and bool(caps.tesseract_path)

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for doc_id, page_rows in sorted(pages_by_doc.items()):
        doc_meta = docs_by_id.get(doc_id)
        if not doc_meta:
            continue
        orig_path = paths.root / str(doc_meta["relative_path"])
        target_pages, broken_pages = _select_pages_for_ocr(page_rows)
        has_malayalam = any(int(r.get("malayalam_char_count") or 0) > 0 for r in page_rows)

        if not target_pages:
            records.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", orig_path.name),
                    "target_pages": "",
                    "broken_text_pages": "",
                    "requested_languages": languages,
                    "available_languages": "+".join(sorted(avail_langs)),
                    "status": "skipped_native_text_usable",
                    "output_relative_path": "",
                    "output_document_id": "",
                    "output_sha256": "",
                    "failure_reason": "",
                    "companion_translation_required": False,
                    "processed_at": utc_now_iso(),
                }
            )
            continue

        if dry_run:
            status = "dry_run_ocr_planned" if ocr_engine_ready else "blocked_missing_ocr_tools"
            records.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", orig_path.name),
                    "target_pages": ",".join(str(p) for p in target_pages),
                    "broken_text_pages": ",".join(str(p) for p in broken_pages),
                    "requested_languages": languages,
                    "available_languages": "+".join(sorted(avail_langs)),
                    "status": status,
                    "output_relative_path": "",
                    "output_document_id": "",
                    "output_sha256": "",
                    "failure_reason": "" if ocr_engine_ready else "ocrmypdf or tesseract not installed",
                    "companion_translation_required": has_malayalam and ("mal" in missing_langs),
                    "processed_at": utc_now_iso(),
                }
            )
            continue

        if not ocr_engine_ready or missing_langs:
            reason = (
                "ocrmypdf/tesseract unavailable in external environment"
                if not ocr_engine_ready
                else f"missing_tesseract_languages:{','.join(missing_langs)}"
            )
            failures.append({"document_id": doc_id, "pages": target_pages, "reason": reason})
            records.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", orig_path.name),
                    "target_pages": ",".join(str(p) for p in target_pages),
                    "broken_text_pages": ",".join(str(p) for p in broken_pages),
                    "requested_languages": languages,
                    "available_languages": "+".join(sorted(avail_langs)),
                    "status": "blocked_missing_ocr_tools",
                    "output_relative_path": "",
                    "output_document_id": "",
                    "output_sha256": "",
                    "failure_reason": reason,
                    "companion_translation_required": has_malayalam,
                    "processed_at": utc_now_iso(),
                }
            )
            continue

        # Run ocrmypdf ONLY on extracted subset of target pages so native usable pages are untouched
        subset_in = paths.searchable_pdfs / f"{doc_id}_ocr_input_subset.pdf"
        out_pdf = paths.searchable_pdfs / f"{doc_id}_ocr_pages.pdf"
        if pymupdf is None:
            raise RuntimeError("PyMuPDF (pymupdf) is required for selective OCR subset assembly.")
        with pymupdf.open(orig_path) as src_pdf:
            sub = pymupdf.open()
            try:
                for p_num in target_pages:
                    sub.insert_pdf(src_pdf, from_page=p_num - 1, to_page=p_num - 1)
                sub.save(subset_in)
            finally:
                sub.close()

        cmd = [sys.executable, "-m", "ocrmypdf"] if caps.ocrmypdf_version else [str(caps.ocrmypdf_path)]
        cmd.extend(["-l", languages, "--jobs", str(max(1, workers)), "--pages", f"1-{len(target_pages)}"])
        if rotate_pages:
            cmd.append("--rotate-pages")
        if deskew:
            cmd.append("--deskew")
        if broken_pages:
            cmd.append("--force-ocr")
        else:
            cmd.append("--skip-text")
        cmd.extend([str(subset_in), str(out_pdf)])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds, check=False)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()[:300]
                failures.append({"document_id": doc_id, "pages": target_pages, "reason": err})
                records.append(
                    {
                        "document_id": doc_id,
                        "original_filename": doc_meta.get("original_filename", orig_path.name),
                        "target_pages": ",".join(str(p) for p in target_pages),
                        "broken_text_pages": ",".join(str(p) for p in broken_pages),
                        "requested_languages": languages,
                        "available_languages": "+".join(sorted(avail_langs)),
                        "status": "ocr_failed",
                        "output_relative_path": "",
                        "output_document_id": "",
                        "output_sha256": "",
                        "failure_reason": err,
                        "companion_translation_required": has_malayalam,
                        "processed_at": utc_now_iso(),
                    }
                )
                continue

            valid_ok, valid_note = _validate_searchable_pdf(out_pdf, len(target_pages))
            out_hash = sha256_file(out_pdf) if out_pdf.is_file() else ""
            out_doc_id = deterministic_doc_id(out_hash) if out_hash else ""
            mapping_file = paths.searchable_pdfs / f"{doc_id}_ocr_page_map.json"
            atomic_write_json(
                mapping_file,
                {
                    "original_document_id": doc_id,
                    "prepared_document_id": out_doc_id,
                    "evidence_nature": "ocr_transcribed_text",
                    "page_map": [
                        {"prepared_page_1based": idx, "original_page_1based": orig_p}
                        for idx, orig_p in enumerate(target_pages, start=1)
                    ],
                },
            )
            records.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", orig_path.name),
                    "target_pages": ",".join(str(p) for p in target_pages),
                    "broken_text_pages": ",".join(str(p) for p in broken_pages),
                    "requested_languages": languages,
                    "available_languages": "+".join(sorted(avail_langs)),
                    "status": "ocr_completed_requires_review" if valid_ok else "ocr_validation_failed",
                    "output_relative_path": out_pdf.relative_to(paths.root).as_posix(),
                    "output_document_id": out_doc_id,
                    "output_sha256": out_hash,
                    "failure_reason": "" if valid_ok else valid_note,
                    "companion_translation_required": has_malayalam,
                    "processed_at": utc_now_iso(),
                }
            )
        except subprocess.TimeoutExpired:
            reason = f"ocr_timeout_after_{timeout_seconds}s"
            failures.append({"document_id": doc_id, "pages": target_pages, "reason": reason})
            records.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", orig_path.name),
                    "target_pages": ",".join(str(p) for p in target_pages),
                    "broken_text_pages": ",".join(str(p) for p in broken_pages),
                    "requested_languages": languages,
                    "available_languages": "+".join(sorted(avail_langs)),
                    "status": "ocr_timeout",
                    "output_relative_path": "",
                    "output_document_id": "",
                    "output_sha256": "",
                    "failure_reason": reason,
                    "companion_translation_required": has_malayalam,
                    "processed_at": utc_now_iso(),
                }
            )

    atomic_write_csv(paths.searchable_pdfs / "ocr_manifest.csv", records, OCR_MANIFEST_COLUMNS)
    atomic_write_json(
        paths.searchable_pdfs / "ocr_failures.json",
        {"generated_at": utc_now_iso(), "failures": failures, "capabilities": caps.to_dict()},
    )
    return {
        "capabilities": caps.to_dict(),
        "ocr_engine_ready": ocr_engine_ready,
        "missing_languages": missing_langs,
        "processed_documents": len(records),
        "failures": failures,
        "records": records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run selective OCR preparation for flagged pages.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Limit to specific DOC-ID(s).")
    parser.add_argument("--languages", default="eng", help="Tesseract language code(s): eng, mal, or eng+mal.")
    parser.add_argument("--workers", type=int, default=2, help="CPU worker count.")
    parser.add_argument("--timeout", type=int, default=300, help="OCR timeout per document (seconds).")
    parser.add_argument("--no-deskew", action="store_true", help="Disable deskewing.")
    parser.add_argument("--no-rotate", action="store_true", help="Disable auto-rotation.")
    parser.add_argument("--dry-run", action="store_true", help="Preview selective OCR plan without running OCR.")
    args = parser.parse_args(argv)
    res = run_selective_ocr(
        args.root,
        doc_ids=args.doc_id,
        languages=args.languages,
        workers=args.workers,
        timeout_seconds=args.timeout,
        deskew=not args.no_deskew,
        rotate_pages=not args.no_rotate,
        dry_run=args.dry_run,
    )
    print(
        f"Selective OCR checked {res['processed_documents']} doc(s); "
        f"engine_ready={res['ocr_engine_ready']}, failures={len(res['failures'])}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
