"""Safe Large-Document Logical PDF Splitting (Part A7)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
    deterministic_doc_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)
from scripts.register_documents import register_documents

SPLIT_BATCH_COLUMNS: tuple[str, ...] = (
    "prepared_document_id",
    "original_document_id",
    "original_filename",
    "batch_index",
    "section_label",
    "split_strategy",
    "start_page_1based",
    "end_page_1based",
    "batch_page_count",
    "max_pages_per_batch",
    "output_relative_path",
    "output_sha256",
    "dry_run_only",
)

PAGE_MAPPING_COLUMNS: tuple[str, ...] = (
    "prepared_document_id",
    "original_document_id",
    "prepared_page_1based",
    "original_page_1based",
    "printed_page_label",
    "section_label",
)

_CHAPTER_ANNEXURE_RE = re.compile(
    r"^\s*(?:chapter|annexure|annex|part|appendix|section)\s+[A-Z0-9IVX]+",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PlannedBatch:
    original_document_id: str
    original_filename: str
    batch_index: int
    section_label: str
    split_strategy: str
    start_page: int
    end_page: int

    @property
    def page_count(self) -> int:
        return self.end_page - self.start_page + 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_page_ranges(spec: str, total_pages: int) -> list[tuple[int, int, str]]:
    """Parse specs like '1-10,11-25' into validated 1-based inclusive tuples."""
    ranges: list[tuple[int, int, str]] = []
    for idx, token in enumerate(spec.split(","), start=1):
        cleaned = token.strip()
        if not cleaned:
            continue
        if "-" in cleaned:
            left, right = cleaned.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
        else:
            start = end = int(cleaned)
        if start < 1 or end < start or end > total_pages:
            raise ValueError(
                f"Invalid page range {cleaned!r} for PDF with {total_pages} page(s)."
            )
        ranges.append((start, end, f"range_{idx}_p{start}-{end}"))
    if not ranges:
        raise ValueError("Explicit page range specification produced no ranges.")
    return ranges


def _extract_logical_sections(pdf: Any) -> tuple[str, list[tuple[int, int, str]]]:
    """
    Determine natural section spans using PDF bookmarks (TOC) first, falling
    back to chapter/annexure headings detected at page starts.
    """
    total = int(pdf.page_count)
    if total == 0:
        return "empty", []

    toc = pdf.get_toc(simple=True) or []
    top_entries: list[tuple[int, str]] = []
    seen_starts: set[int] = set()
    for level, title, page_num in toc:
        if level in (1, 2) and isinstance(page_num, int) and 1 <= page_num <= total:
            if page_num not in seen_starts:
                seen_starts.add(page_num)
                top_entries.append((page_num, re.sub(r"\s+", " ", str(title)).strip()[:80] or f"section_p{page_num}"))

    if len(top_entries) >= 2:
        top_entries.sort(key=lambda x: x[0])
        if top_entries[0][0] > 1:
            top_entries.insert(0, (1, "front_matter"))
        spans: list[tuple[int, int, str]] = []
        for idx, (s_page, label) in enumerate(top_entries):
            e_page = (top_entries[idx + 1][0] - 1) if (idx + 1 < len(top_entries)) else total
            if e_page >= s_page:
                spans.append((s_page, e_page, label))
        return "pdf_bookmarks", spans

    heading_starts: list[tuple[int, str]] = []
    for idx in range(total):
        txt = (pdf[idx].get_text("text") or "").strip()
        first_lines = [ln.strip() for ln in txt.splitlines()[:5] if ln.strip()]
        for ln in first_lines:
            if _CHAPTER_ANNEXURE_RE.match(ln):
                heading_starts.append((idx + 1, ln[:80]))
                break

    if len(heading_starts) >= 2:
        if heading_starts[0][0] > 1:
            heading_starts.insert(0, (1, "front_matter"))
        spans = []
        for idx, (s_page, label) in enumerate(heading_starts):
            e_page = (heading_starts[idx + 1][0] - 1) if (idx + 1 < len(heading_starts)) else total
            if e_page >= s_page:
                spans.append((s_page, e_page, label))
        return "chapter_annexure_headings", spans

    return "bounded_page_windows", [(1, total, "full_document")]


def plan_document_batches(
    pdf_path: Path,
    *,
    original_document_id: str,
    max_pages_per_batch: int = 50,
    explicit_ranges: str | None = None,
) -> list[PlannedBatch]:
    """Plan logical split batches respecting max_pages_per_batch without exceeding boundaries needlessly."""
    if pymupdf is None:
        raise RuntimeError("PyMuPDF (pymupdf) is required to split PDF documents.")
    if max_pages_per_batch <= 0:
        raise ValueError("max_pages_per_batch must be positive.")

    with pymupdf.open(pdf_path) as pdf:
        total = int(pdf.page_count)
        if total == 0:
            return []
        if explicit_ranges:
            strategy = "explicit_page_ranges"
            sections = parse_page_ranges(explicit_ranges, total)
        else:
            strategy, sections = _extract_logical_sections(pdf)

    # Group consecutive short logical sections until adding another exceeds max_pages_per_batch,
    # and sub-split any single section longer than max_pages_per_batch cleanly.
    batches: list[PlannedBatch] = []
    batch_idx = 1

    if strategy == "explicit_page_ranges":
        for s_p, e_p, label in sections:
            cur = s_p
            part = 1
            while cur <= e_p:
                stop = min(cur + max_pages_per_batch - 1, e_p)
                sec_lbl = label if (cur == s_p and stop == e_p) else f"{label}_part{part}"
                batches.append(
                    PlannedBatch(
                        original_document_id=original_document_id,
                        original_filename=pdf_path.name,
                        batch_index=batch_idx,
                        section_label=sec_lbl,
                        split_strategy=strategy,
                        start_page=cur,
                        end_page=stop,
                    )
                )
                batch_idx += 1
                part += 1
                cur = stop + 1
        return batches

    acc_start: int | None = None
    acc_end: int | None = None
    acc_labels: list[str] = []

    def _flush() -> None:
        nonlocal acc_start, acc_end, acc_labels, batch_idx
        if acc_start is not None and acc_end is not None:
            joined = " + ".join(acc_labels[:3])
            if len(acc_labels) > 3:
                joined += f" (+{len(acc_labels) - 3} sections)"
            batches.append(
                PlannedBatch(
                    original_document_id=original_document_id,
                    original_filename=pdf_path.name,
                    batch_index=batch_idx,
                    section_label=joined[:100],
                    split_strategy=strategy,
                    start_page=acc_start,
                    end_page=acc_end,
                )
            )
            batch_idx += 1
        acc_start = None
        acc_end = None
        acc_labels = []

    for s_p, e_p, label in sections:
        sec_len = e_p - s_p + 1
        if sec_len > max_pages_per_batch:
            _flush()
            cur = s_p
            part = 1
            while cur <= e_p:
                stop = min(cur + max_pages_per_batch - 1, e_p)
                batches.append(
                    PlannedBatch(
                        original_document_id=original_document_id,
                        original_filename=pdf_path.name,
                        batch_index=batch_idx,
                        section_label=f"{label[:70]} (part {part})",
                        split_strategy=strategy,
                        start_page=cur,
                        end_page=stop,
                    )
                )
                batch_idx += 1
                part += 1
                cur = stop + 1
            continue

        if acc_start is None:
            acc_start = s_p
            acc_end = e_p
            acc_labels = [label]
        elif (e_p - acc_start + 1) <= max_pages_per_batch:
            acc_end = e_p
            acc_labels.append(label)
        else:
            _flush()
            acc_start = s_p
            acc_end = e_p
            acc_labels = [label]

    _flush()
    return batches


def split_document(
    pdf_path: Path,
    *,
    root: Path | str | None = None,
    original_document_id: str | None = None,
    max_pages_per_batch: int = 50,
    explicit_ranges: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run PDF splitting and emit stable prepared files + page mappings."""
    if pymupdf is None:
        raise RuntimeError("PyMuPDF (pymupdf) is required to split PDF documents.")
    paths = ensure_workspace_structure(root)
    orig_id = original_document_id or deterministic_doc_id(sha256_file(pdf_path))
    planned = plan_document_batches(
        pdf_path,
        original_document_id=orig_id,
        max_pages_per_batch=max_pages_per_batch,
        explicit_ranges=explicit_ranges,
    )

    out_dir = paths.prepared_documents / orig_id
    batch_rows: list[dict[str, Any]] = []
    page_mappings: list[dict[str, Any]] = []

    with pymupdf.open(pdf_path) as src_pdf:
        for batch in planned:
            filename = (
                f"{orig_id}_B{batch.batch_index:03d}"
                f"_p{batch.start_page:03d}-{batch.end_page:03d}.pdf"
            )
            out_path = out_dir / filename
            if dry_run:
                prep_id = f"DRYRUN-{orig_id}-B{batch.batch_index:03d}"
                out_hash = ""
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                # Duplicate output prevention: only rewrite when missing or page range changed
                new_pdf = pymupdf.open()
                try:
                    new_pdf.insert_pdf(
                        src_pdf,
                        from_page=batch.start_page - 1,
                        to_page=batch.end_page - 1,
                    )
                    new_bytes = new_pdf.tobytes(garbage=3, deflate=True)
                finally:
                    new_pdf.close()

                if not out_path.is_file() or out_path.read_bytes() != new_bytes:
                    out_path.write_bytes(new_bytes)
                out_hash = sha256_file(out_path)
                prep_id = deterministic_doc_id(out_hash)

            batch_rows.append(
                {
                    "prepared_document_id": prep_id,
                    "original_document_id": orig_id,
                    "original_filename": pdf_path.name,
                    "batch_index": batch.batch_index,
                    "section_label": batch.section_label,
                    "split_strategy": batch.split_strategy,
                    "start_page_1based": batch.start_page,
                    "end_page_1based": batch.end_page,
                    "batch_page_count": batch.page_count,
                    "max_pages_per_batch": max_pages_per_batch,
                    "output_relative_path": out_path.relative_to(paths.root).as_posix(),
                    "output_sha256": out_hash,
                    "dry_run_only": dry_run,
                }
            )
            for prep_idx, orig_page in enumerate(range(batch.start_page, batch.end_page + 1), start=1):
                try:
                    printed_lbl = str(src_pdf[orig_page - 1].get_label() or "").strip()
                except Exception:
                    printed_lbl = ""
                page_mappings.append(
                    {
                        "prepared_document_id": prep_id,
                        "original_document_id": orig_id,
                        "prepared_page_1based": prep_idx,
                        "original_page_1based": orig_page,
                        "printed_page_label": printed_lbl,
                        "section_label": batch.section_label,
                    }
                )

    return {
        "original_document_id": orig_id,
        "original_filename": pdf_path.name,
        "dry_run": dry_run,
        "max_pages_per_batch": max_pages_per_batch,
        "batches": batch_rows,
        "page_mappings": page_mappings,
    }


def parse_doc_ranges(items: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable CLI values like ['DOC-xxx=1-15,20-25'] into a doc_id->ranges map."""
    mapping: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Expected DOC-ID=RANGES format, got {raw!r}.")
        did, spec = raw.split("=", 1)
        did = did.strip()
        spec = spec.strip()
        if not did or not spec:
            raise ValueError(f"Expected non-empty DOC-ID=RANGES format, got {raw!r}.")
        mapping[did] = f"{mapping[did]},{spec}" if did in mapping else spec
    return mapping


def split_registered_documents(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
    max_pages_per_batch: int = 50,
    explicit_ranges: str | None = None,
    doc_ranges: Mapping[str, str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Split selected or all registered unique PDFs into 08_prepared_documents/."""
    paths = ensure_workspace_structure(root)
    manifest_path = paths.manifests / "document_manifest.json"
    manifest = read_json_safe(manifest_path) or register_documents(paths.root)
    wanted = set(doc_ids) if doc_ids else (set(doc_ranges.keys()) if doc_ranges and not doc_ids else None)

    all_batches: list[dict[str, Any]] = []
    all_page_mappings: list[dict[str, Any]] = []

    for doc in manifest.get("documents") or []:
        doc_id = str(doc.get("document_id") or "")
        if wanted is not None and doc_id not in wanted:
            continue
        if doc.get("is_exact_duplicate"):
            continue
        pdf_path = paths.root / str(doc.get("relative_path") or "")
        if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
            continue
        per_doc_range = (doc_ranges or {}).get(doc_id) or explicit_ranges
        res = split_document(
            pdf_path,
            root=paths.root,
            original_document_id=doc_id,
            max_pages_per_batch=max_pages_per_batch,
            explicit_ranges=per_doc_range,
            dry_run=dry_run,
        )
        all_batches.extend(res["batches"])
        all_page_mappings.extend(res["page_mappings"])

    if not dry_run:
        atomic_write_csv(paths.prepared_documents / "split_batches_manifest.csv", all_batches, SPLIT_BATCH_COLUMNS)
        atomic_write_csv(paths.prepared_documents / "split_page_mappings.csv", all_page_mappings, PAGE_MAPPING_COLUMNS)
        atomic_write_json(
            paths.prepared_documents / "split_batches_manifest.json",
            {
                "schema_version": "oracle-split-batches-1.0",
                "generated_at": utc_now_iso(),
                "max_pages_per_batch": max_pages_per_batch,
                "batch_count": len(all_batches),
                "mapped_page_count": len(all_page_mappings),
                "batches": all_batches,
                "page_mappings": all_page_mappings,
            },
        )
    return {
        "dry_run": dry_run,
        "max_pages_per_batch": max_pages_per_batch,
        "batch_count": len(all_batches),
        "mapped_page_count": len(all_page_mappings),
        "batches": all_batches,
        "page_mappings": all_page_mappings,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split large PDFs safely with original-page provenance.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Target DOC-ID(s) in document_manifest.")
    parser.add_argument("--max-pages", type=int, default=50, help="Max pages per batch (e.g., 25, 50, 100, 200).")
    parser.add_argument("--page-ranges", type=str, default=None, help="Optional explicit 1-based ranges (e.g., 1-10,11-25).")
    parser.add_argument("--doc-range", action="append", default=None, help="Per-document ranges DOC-ID=1-25 (repeatable).")
    parser.add_argument("--dry-run", action="store_true", help="Preview split plan without writing PDFs.")
    args = parser.parse_args(argv)
    res = split_registered_documents(
        args.root,
        doc_ids=args.doc_id,
        max_pages_per_batch=args.max_pages,
        explicit_ranges=args.page_ranges,
        doc_ranges=parse_doc_ranges(args.doc_range) or None,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if res["dry_run"] else "EXECUTED"
    print(f"[{mode}] Planned/created {res['batch_count']} batch(es), {res['mapped_page_count']} mapped page(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
