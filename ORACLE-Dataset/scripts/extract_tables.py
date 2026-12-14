"""Complex Table Discovery, Preparation, and Companion Evidence Workflow (Part A9)."""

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
    detect_capabilities,
    deterministic_doc_id,
    deterministic_prefixed_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)
from scripts.prepare_ocr import _create_companion_pdf_from_text

TABLE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "table_id",
    "original_document_id",
    "original_filename",
    "page_number",
    "extractor_used",
    "row_count",
    "column_count",
    "currency",
    "units",
    "financial_year",
    "allocation_or_expenditure",
    "estimate_or_approved",
    "location_hint",
    "footnotes_present",
    "approval_status",
    "evidence_nature",
    "csv_relative_path",
    "json_relative_path",
    "companion_pdf_relative_path",
)

_CURRENCY_RE = re.compile(r"\b(?:INR|Rs\.?|Rupees|USD|\$)\b", re.IGNORECASE)
_UNITS_RE = re.compile(r"\b(?:crore|cr\.?|lakh|million|km|m2|sq\.?\s*km|cumec|m3/s|mm|cm)\b", re.IGNORECASE)
_FY_RE = re.compile(r"\b(?:FY\s*\d{4}(?:-\d{2,4})?|\d{4}-\d{2,4})\b", re.IGNORECASE)


def _infer_table_qualifiers(flat_text: str) -> dict[str, str]:
    currency = ", ".join(sorted({m.group(0) for m in _CURRENCY_RE.finditer(flat_text)})) or "not_detected"
    units = ", ".join(sorted({m.group(0) for m in _UNITS_RE.finditer(flat_text)})) or "not_detected"
    fy = ", ".join(sorted({m.group(0) for m in _FY_RE.finditer(flat_text)})) or "not_specified"
    lower = flat_text.lower()
    if "allocation" in lower and "expenditure" in lower:
        alloc_exp = "both_allocation_and_expenditure_verify_columns"
    elif "expenditure" in lower or "spent" in lower:
        alloc_exp = "expenditure_reported"
    elif "allocation" in lower or "outlay" in lower:
        alloc_exp = "allocation_reported"
    else:
        alloc_exp = "unspecified"

    if "approved" in lower and "estimate" in lower:
        est_app = "mixed_estimate_and_approved_verify_rows"
    elif "approved" in lower or "sanctioned" in lower:
        est_app = "approved_or_sanctioned"
    elif "estimate" in lower or "proposed" in lower or "budget estimate" in lower:
        est_app = "estimated_or_proposed"
    else:
        est_app = "unspecified"

    loc_match = re.findall(
        r"\b(?:Kochi|Ernakulam|Kerala|Perandoor|Mullassery|Edappally|Aluva|Ward\s+\d+)\b",
        flat_text,
        re.IGNORECASE,
    )
    location = ", ".join(sorted({m for m in loc_match})) or "unspecified"
    footnotes = "yes" if re.search(r"\b(?:note|footnote|\*|subject\s+to)\b", lower) else "none_detected"
    return {
        "currency": currency,
        "units": units,
        "financial_year": fy,
        "allocation_or_expenditure": alloc_exp,
        "estimate_or_approved": est_app,
        "location_hint": location,
        "footnotes_present": footnotes,
    }


def _extract_native_pymupdf_tables(pdf_path: Path, page_numbers: Sequence[int]) -> list[dict[str, Any]]:
    if pymupdf is None:
        return []
    extracted: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for p_num in page_numbers:
            if p_num < 1 or p_num > doc.page_count:
                continue
            page = doc[p_num - 1]
            finder = getattr(page, "find_tables", None)
            if not callable(finder):
                continue
            try:
                found = finder(strategy="lines")
            except TypeError:
                found = finder()
            for idx, tbl in enumerate(getattr(found, "tables", None) or [], start=1):
                raw_rows = tbl.extract() or []
                cleaned_rows = [
                    [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
                    for row in raw_rows
                    if any(str(cell or "").strip() for cell in row)
                ]
                if not cleaned_rows:
                    continue
                headers = cleaned_rows[0]
                body = cleaned_rows[1:] if len(cleaned_rows) > 1 else []
                extracted.append(
                    {
                        "page_number": p_num,
                        "table_ordinal": idx,
                        "extractor": "pymupdf_native_find_tables",
                        "headers": headers,
                        "rows": body,
                        "page_text_context": str(page.get_text("text") or "").strip(),
                    }
                )
    return extracted


def _try_docling_tables(pdf_path: Path) -> list[dict[str, Any]] | None:
    """Use Docling if installed; return None cleanly when unavailable."""
    try:
        from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]
    except ImportError:
        return None
    converter = DocumentConverter()
    res = converter.convert(str(pdf_path))
    out: list[dict[str, Any]] = []
    doc = getattr(res, "document", None)
    for idx, tbl in enumerate(getattr(doc, "tables", ()) or (), start=1):
        df = tbl.export_to_dataframe()
        headers = [str(c) for c in df.columns.tolist()]
        rows = [[str(v) for v in r] for r in df.values.tolist()]
        prov = getattr(tbl, "prov", ()) or ()
        p_num = int(getattr(prov[0], "page_no", 1)) if prov else 1
        out.append(
            {
                "page_number": p_num,
                "table_ordinal": idx,
                "extractor": "docling",
                "headers": headers,
                "rows": rows,
                "page_text_context": "",
            }
        )
    return out


def extract_tables_workflow(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
    prefer_docling: bool = True,
    generate_companion_pdfs: bool = True,
) -> dict[str, Any]:
    """Discover, export, and prepare human-reviewable table evidence records."""
    paths = ensure_workspace_structure(root)
    caps = detect_capabilities()
    audit_path = paths.audit / "document_audit.json"
    audit_data = read_json_safe(audit_path) or run_document_audit(paths.root, doc_ids=doc_ids)
    manifest = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id = {str(d["document_id"]): d for d in (manifest.get("documents") or [])}

    wanted = set(doc_ids) if doc_ids else None
    pages_by_doc: dict[str, list[int]] = {}
    for row in audit_data.get("pages") or []:
        did = str(row["document_id"])
        if wanted is not None and did not in wanted:
            continue
        flags = set(str(row.get("flags") or "").split(","))
        if "C" in flags:
            pages_by_doc.setdefault(did, []).append(int(row["page_number"]))

    manifest_rows: list[dict[str, Any]] = []
    for doc_id, candidate_pages in sorted(pages_by_doc.items()):
        doc_meta = docs_by_id.get(doc_id)
        if not doc_meta:
            continue
        pdf_path = paths.root / str(doc_meta["relative_path"])
        tables: list[dict[str, Any]] | None = None
        if prefer_docling and caps.docling_version:
            tables = _try_docling_tables(pdf_path)
        if not tables:
            tables = _extract_native_pymupdf_tables(pdf_path, sorted(set(candidate_pages)))

        doc_out_dir = paths.extracted_tables / doc_id
        companion_pages: list[tuple[int, str]] = []

        for tbl in tables:
            p_num = int(tbl["page_number"])
            ordinal = int(tbl["table_ordinal"])
            table_id = deterministic_prefixed_id("TBL", f"{doc_id}:p{p_num}:t{ordinal}")
            headers: list[str] = list(tbl["headers"])
            rows_data: list[list[str]] = list(tbl["rows"])

            flat_context = " | ".join(
                [" ".join(headers)]
                + [" ".join(r) for r in rows_data[:25]]
                + [tbl.get("page_text_context", "")[:800]]
            )
            qualifiers = _infer_table_qualifiers(flat_context)

            csv_path = doc_out_dir / f"{table_id}_p{p_num:03d}.csv"
            json_path = doc_out_dir / f"{table_id}_p{p_num:03d}.json"
            structured_rows = [
                {headers[i] if i < len(headers) and headers[i] else f"col_{i+1}": r[i] if i < len(r) else "" for i in range(max(len(headers), len(r)))}
                for r in rows_data
            ]
            col_names = list(structured_rows[0].keys()) if structured_rows else [h or f"col_{i+1}" for i, h in enumerate(headers)]
            atomic_write_csv(csv_path, structured_rows, col_names or ["value"])

            json_payload = {
                "table_id": table_id,
                "original_document_id": doc_id,
                "original_filename": doc_meta.get("original_filename", pdf_path.name),
                "page_number": p_num,
                "extractor_used": tbl["extractor"],
                "approval_status": "requires_human_review",
                "evidence_nature": "structured_table_derived_evidence",
                "headers": headers,
                "rows": structured_rows,
                "qualifiers": qualifiers,
                "limitations": "Automated table extraction requires human verification of financial figures, units, and multi-page continuity.",
            }
            atomic_write_json(json_path, json_payload)

            summary_lines = [
                f"Table ID: {table_id} | Source: {doc_id} ({doc_meta.get('original_filename', pdf_path.name)}) p.{p_num}",
                f"Evidence Nature: structured_table_derived_evidence (NOT verbatim government quote)",
                f"Approval Status: requires_human_review",
                f"Qualifiers: Currency={qualifiers['currency']}, Units={qualifiers['units']}, FY={qualifiers['financial_year']}, "
                f"Type={qualifiers['allocation_or_expenditure']} / {qualifiers['estimate_or_approved']}",
                f"Columns: {', '.join(col_names)}",
                "",
            ]
            for r_idx, row_dict in enumerate(structured_rows[:30], start=1):
                kv = "; ".join(f"{k}={v}" for k, v in row_dict.items() if str(v).strip())
                summary_lines.append(f"Row {r_idx} (orig p.{p_num}, {table_id}): {kv}")
            companion_pages.append((p_num, "\n".join(summary_lines)))

            comp_pdf_rel = ""
            if generate_companion_pdfs and companion_pages:
                comp_pdf = doc_out_dir / f"{doc_id}_table_evidence_companion.pdf"
                comp_pdf_rel = comp_pdf.relative_to(paths.root).as_posix()

            manifest_rows.append(
                {
                    "table_id": table_id,
                    "original_document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", pdf_path.name),
                    "page_number": p_num,
                    "extractor_used": tbl["extractor"],
                    "row_count": len(structured_rows),
                    "column_count": len(col_names),
                    "currency": qualifiers["currency"],
                    "units": qualifiers["units"],
                    "financial_year": qualifiers["financial_year"],
                    "allocation_or_expenditure": qualifiers["allocation_or_expenditure"],
                    "estimate_or_approved": qualifiers["estimate_or_approved"],
                    "location_hint": qualifiers["location_hint"],
                    "footnotes_present": qualifiers["footnotes_present"],
                    "approval_status": "requires_human_review",
                    "evidence_nature": "structured_table_derived_evidence",
                    "csv_relative_path": csv_path.relative_to(paths.root).as_posix(),
                    "json_relative_path": json_path.relative_to(paths.root).as_posix(),
                    "companion_pdf_relative_path": comp_pdf_rel,
                }
            )

        if generate_companion_pdfs and companion_pages:
            comp_pdf = doc_out_dir / f"{doc_id}_table_evidence_companion.pdf"
            _create_companion_pdf_from_text(
                title=f"Prepared Table Evidence Companion — {doc_meta.get('original_filename', pdf_path.name)}",
                header_meta={
                    "Original Document ID": doc_id,
                    "Evidence Nature": "structured_table_derived_evidence",
                    "Approval Gate": "REQUIRES_HUMAN_REVIEW before 09_oracle_ready export",
                    "Table Count": len(companion_pages),
                },
                pages=companion_pages,
                out_path=comp_pdf,
            )

    atomic_write_csv(paths.extracted_tables / "table_manifest.csv", manifest_rows, TABLE_MANIFEST_COLUMNS)
    atomic_write_json(
        paths.extracted_tables / "table_manifest.json",
        {
            "schema_version": "oracle-table-manifest-1.0",
            "generated_at": utc_now_iso(),
            "docling_available": bool(caps.docling_version),
            "fallback_engine": "pymupdf_native_find_tables",
            "extracted_table_count": len(manifest_rows),
            "tables": manifest_rows,
        },
    )
    return {
        "docling_available": bool(caps.docling_version),
        "extracted_table_count": len(manifest_rows),
        "tables": manifest_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract complex tables into CSV/JSON and companion PDFs.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Limit to specific DOC-ID(s).")
    parser.add_argument("--no-docling", action="store_true", help="Force native PyMuPDF table discovery.")
    parser.add_argument("--no-companion-pdf", action="store_true", help="Skip generating companion PDFs.")
    args = parser.parse_args(argv)
    res = extract_tables_workflow(
        args.root,
        doc_ids=args.doc_id,
        prefer_docling=not args.no_docling,
        generate_companion_pdfs=not args.no_companion_pdf,
    )
    print(
        f"Prepared {res['extracted_table_count']} table(s) "
        f"(docling_available={res['docling_available']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
