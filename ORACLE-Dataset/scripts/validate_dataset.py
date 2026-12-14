"""Dataset Validation, Human Approval Gates, and 09_oracle_ready Export (Part A13)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.build_provenance_manifest import build_provenance_manifest
from scripts.common import (
    PROVENANCE_EVIDENCE_NATURES,
    atomic_write_csv,
    atomic_write_json,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)

APPROVAL_COLUMNS: tuple[str, ...] = (
    "prepared_document_id",
    "original_document_id",
    "prepared_relative_path",
    "lifecycle_status",
    "automated_checks_passed",
    "human_approved",
    "reviewer_ref",
    "evidence_nature",
    "blocking_or_review_reasons",
    "ready_relative_path",
    "validated_at",
)

REQUIRED_PROVENANCE_FIELDS: tuple[str, ...] = (
    "original_document_id",
    "original_document_hash",
    "prepared_document_id",
    "prepared_document_hash",
    "original_publisher",
    "original_pdf_pages",
    "prepared_page_indices",
    "processing_method",
    "transformation_history",
    "evidence_nature",
)


def record_human_decision(
    *,
    prepared_document_id: str,
    decision: str,
    reviewer_ref: str,
    notes: str = "",
    root: Path | str | None = None,
) -> Path:
    """Persist an explicit human approval or rejection for a prepared artifact."""
    norm = decision.strip().lower()
    if norm not in ("approved", "rejected"):
        raise ValueError(f"Human decision must be 'approved' or 'rejected', got {decision!r}.")
    if not reviewer_ref.strip():
        raise ValueError("reviewer_ref is required when recording a human decision.")
    paths = ensure_workspace_structure(root)
    approvals_file = paths.manifests / "human_approvals.json"
    data = read_json_safe(approvals_file) or {"schema_version": "oracle-human-approvals-1.0", "approvals": {}}
    approvals = data.setdefault("approvals", {})
    approvals[prepared_document_id.strip()] = {
        "status": norm,
        "reviewer_ref": reviewer_ref.strip(),
        "notes": notes.strip(),
        "decided_at": utc_now_iso(),
    }
    data["updated_at"] = utc_now_iso()
    atomic_write_json(approvals_file, data)
    return approvals_file


def _check_pdf_readability_and_text(pdf_path: Path) -> tuple[bool, int, int, str]:
    if pymupdf is None:
        return True, 0, 0, "pymupdf_unavailable"
    try:
        with pymupdf.open(pdf_path) as doc:
            pages = int(doc.page_count)
            chars = sum(len(str(p.get_text("text") or "").strip()) for p in doc)
        if pages <= 0:
            return False, 0, 0, "zero_pages"
        if chars == 0:
            return False, pages, 0, "no_extractable_text"
        return True, pages, chars, "ok"
    except Exception as exc:
        return False, 0, 0, f"unreadable_pdf:{type(exc).__name__}"


def validate_and_export_dataset(
    root: Path | str | None = None,
    *,
    export_ready: bool = False,
) -> dict[str, Any]:
    """
    Validate original & prepared hashes, PDF readability, provenance completeness,
    metadata requirements, and enforce human approval gates before 09_oracle_ready export.
    Automated validation NEVER promotes records to 'approved' without human decision.
    """
    paths = ensure_workspace_structure(root)
    prov_manifest = read_json_safe(paths.manifests / "provenance_manifest.json") or build_provenance_manifest(paths.root)
    doc_manifest = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id = {str(d["document_id"]): d for d in (doc_manifest.get("documents") or []) if d.get("document_id")}
    approvals_data = read_json_safe(paths.manifests / "human_approvals.json") or {}
    approvals = approvals_data.get("approvals") or {}

    seen_prep_hashes: dict[str, str] = {}
    approval_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []

    for rec in prov_manifest.get("records") or []:
        prep_id = str(rec["prepared_document_id"])
        orig_id = str(rec["original_document_id"])
        rel_path = str(rec["prepared_relative_path"])
        prep_file = paths.root / rel_path
        orig_meta = docs_by_id.get(orig_id) or {}

        hard_failures: list[str] = []
        review_flags: list[str] = []

        # 1. File integrity checks
        if not prep_file.is_file():
            hard_failures.append(f"MISSING_PREPARED_FILE:{rel_path}")
        else:
            actual_prep_hash = sha256_file(prep_file)
            if actual_prep_hash != rec.get("prepared_document_hash"):
                hard_failures.append("PREPARED_FILE_HASH_MISMATCH")
            if actual_prep_hash in seen_prep_hashes and seen_prep_hashes[actual_prep_hash] != prep_id:
                hard_failures.append(f"DUPLICATE_PREPARED_CONTENT:{seen_prep_hashes[actual_prep_hash]}")
            else:
                seen_prep_hashes[actual_prep_hash] = prep_id

        if orig_meta:
            orig_file = paths.root / str(orig_meta.get("relative_path") or "")
            if not orig_file.is_file():
                hard_failures.append("MISSING_ORIGINAL_FILE")
            elif sha256_file(orig_file) != orig_meta.get("file_hash"):
                hard_failures.append("ORIGINAL_FILE_HASH_MISMATCH")
        else:
            review_flags.append("ORIGINAL_MANIFEST_ENTRY_MISSING")

        # 2. PDF readability & native text availability
        if prep_file.is_file() and prep_file.suffix.lower() == ".pdf":
            readable, page_cnt, text_chars, read_note = _check_pdf_readability_and_text(prep_file)
            if not readable:
                hard_failures.append(f"PDF_CHECK_FAILED:{read_note}")

        # 3. Provenance completeness
        for fld in REQUIRED_PROVENANCE_FIELDS:
            if not str(rec.get(fld) or "").strip():
                hard_failures.append(f"MISSING_PROVENANCE:{fld}")
        nature = str(rec.get("evidence_nature") or "")
        if nature not in PROVENANCE_EVIDENCE_NATURES:
            hard_failures.append(f"INVALID_EVIDENCE_NATURE:{nature}")

        # 4. Domain & metadata gates
        if str(orig_meta.get("publisher") or "unknown").lower() == "unknown":
            review_flags.append("METADATA_REVIEW_REQUIRED:publisher_unknown")
        if str(orig_meta.get("geographic_jurisdiction") or "unknown").lower() == "unknown":
            review_flags.append("METADATA_REVIEW_REQUIRED:jurisdiction_unknown")
        if nature == "ocr_transcribed_text":
            review_flags.append("OCR_HUMAN_VERIFICATION_REQUIRED")
        if nature == "structured_table_derived_evidence":
            review_flags.append("FINANCIAL_OR_ENGINEERING_TABLE_VERIFICATION_REQUIRED")
        if nature == "computed_spatial_finding":
            review_flags.append("GIS_METHODOLOGY_REVIEW_REQUIRED")

        automated_ok = len(hard_failures) == 0
        human_decision = approvals.get(prep_id) or {}
        decision_status = str(human_decision.get("status") or "").lower()
        reviewer_ref = str(human_decision.get("reviewer_ref") or rec.get("reviewer_ref") or "").strip()

        if hard_failures or decision_status == "rejected":
            lifecycle_status = "rejected"
            human_approved = False
            reasons = hard_failures + ([f"human_rejected:{human_decision.get('notes', '')}"] if decision_status == "rejected" else [])
            if prep_file.is_file():
                rej_dest = paths.rejected / prep_file.name
                shutil.copy2(prep_file, rej_dest)
            rejection_rows.append(
                {
                    "prepared_document_id": prep_id,
                    "original_document_id": orig_id,
                    "prepared_relative_path": rel_path,
                    "lifecycle_status": "rejected",
                    "reasons": reasons,
                    "reviewer_ref": reviewer_ref,
                    "rejected_at": utc_now_iso(),
                }
            )
            ready_rel = ""
        elif automated_ok and decision_status == "approved" and reviewer_ref:
            human_approved = True
            ready_rel = ""
            if export_ready and prep_file.is_file():
                dest = paths.oracle_ready / prep_file.name
                shutil.copy2(prep_file, dest)
                prov_src = prep_file.with_suffix(".provenance.json")
                if prov_src.is_file():
                    shutil.copy2(prov_src, dest.with_suffix(".provenance.json"))
                ready_rel = dest.relative_to(paths.root).as_posix()
                lifecycle_status = "ready_for_ingestion"
            else:
                val_dest = paths.validated / prep_file.name
                if prep_file.is_file():
                    shutil.copy2(prep_file, val_dest)
                lifecycle_status = "approved"
        else:
            human_approved = False
            ready_rel = ""
            if automated_ok and not review_flags:
                lifecycle_status = "validated"
                if prep_file.is_file():
                    shutil.copy2(prep_file, paths.validated / prep_file.name)
            else:
                lifecycle_status = "requires_review"

        approval_rows.append(
            {
                "prepared_document_id": prep_id,
                "original_document_id": orig_id,
                "prepared_relative_path": rel_path,
                "lifecycle_status": lifecycle_status,
                "automated_checks_passed": automated_ok,
                "human_approved": human_approved,
                "reviewer_ref": reviewer_ref,
                "evidence_nature": nature,
                "blocking_or_review_reasons": "; ".join(hard_failures + review_flags),
                "ready_relative_path": ready_rel,
                "validated_at": utc_now_iso(),
            }
        )

    atomic_write_csv(paths.manifests / "approval_manifest.csv", approval_rows, APPROVAL_COLUMNS)
    atomic_write_json(
        paths.manifests / "approval_manifest.json",
        {
            "schema_version": "oracle-approval-manifest-1.0",
            "generated_at": utc_now_iso(),
            "export_ready_executed": export_ready,
            "total_records": len(approval_rows),
            "approved_or_ready_count": sum(1 for r in approval_rows if r["human_approved"]),
            "validated_awaiting_approval_count": sum(
                1 for r in approval_rows if r["lifecycle_status"] == "validated"
            ),
            "requires_review_count": sum(
                1 for r in approval_rows if r["lifecycle_status"] == "requires_review"
            ),
            "rejected_count": len(rejection_rows),
            "records": approval_rows,
        },
    )
    atomic_write_json(
        paths.manifests / "rejection_manifest.json",
        {
            "schema_version": "oracle-rejection-manifest-1.0",
            "generated_at": utc_now_iso(),
            "rejected_count": len(rejection_rows),
            "records": rejection_rows,
        },
    )
    return {
        "total_records": len(approval_rows),
        "approved_or_ready_count": sum(1 for r in approval_rows if r["human_approved"]),
        "validated_count": sum(1 for r in approval_rows if r["lifecycle_status"] == "validated"),
        "requires_review_count": sum(1 for r in approval_rows if r["lifecycle_status"] == "requires_review"),
        "rejected_count": len(rejection_rows),
        "records": approval_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate prepared dataset artifacts and enforce approval gates.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--export-ready", action="store_true", help="Copy ONLY human-approved artifacts to 09_oracle_ready/.")
    parser.add_argument("--approve", type=str, default=None, help="Record human approval for a prepared_document_id.")
    parser.add_argument("--reject", type=str, default=None, help="Record human rejection for a prepared_document_id.")
    parser.add_argument("--reviewer", type=str, default="", help="Reviewer identifier when using --approve or --reject.")
    parser.add_argument("--notes", type=str, default="", help="Optional review notes.")
    args = parser.parse_args(argv)

    if args.approve:
        record_human_decision(
            prepared_document_id=args.approve,
            decision="approved",
            reviewer_ref=args.reviewer,
            notes=args.notes,
            root=args.root,
        )
    if args.reject:
        record_human_decision(
            prepared_document_id=args.reject,
            decision="rejected",
            reviewer_ref=args.reviewer,
            notes=args.notes,
            root=args.root,
        )

    res = validate_and_export_dataset(args.root, export_ready=args.export_ready)
    print(
        f"Validation complete: total={res['total_records']}, approved/ready={res['approved_or_ready_count']}, "
        f"validated={res['validated_count']}, requires_review={res['requires_review_count']}, "
        f"rejected={res['rejected_count']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
