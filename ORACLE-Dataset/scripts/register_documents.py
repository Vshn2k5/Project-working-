"""Document Registration and Inventory Builder (Part A3)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

from scripts.common import (
    RAW_CATEGORIES,
    atomic_write_csv,
    atomic_write_json,
    deterministic_doc_id,
    ensure_workspace_structure,
    get_workspace_paths,
    read_csv_rows,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)

DOCUMENT_MANIFEST_COLUMNS: tuple[str, ...] = (
    "document_id",
    "document_title",
    "publisher",
    "source_authority",
    "source_url",
    "publication_date",
    "effective_date",
    "document_version",
    "geographic_jurisdiction",
    "language",
    "document_category",
    "original_filename",
    "relative_path",
    "file_hash",
    "file_size",
    "page_count",
    "source_authenticity_status",
    "processing_status",
    "validation_status",
    "ingestion_status",
    "is_exact_duplicate",
    "duplicate_of",
    "registered_at",
)

SUPPORTED_RAW_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".csv",
        ".json",
        ".geojson",
        ".gpkg",
        ".shp",
        ".tif",
        ".tiff",
        ".xlsx",
        ".xls",
        ".docx",
        ".txt",
        ".md",
    }
)


@dataclass(frozen=True, slots=True)
class DocumentManifestRecord:
    document_id: str
    document_title: str
    publisher: str
    source_authority: str
    source_url: str
    publication_date: str
    effective_date: str
    document_version: str
    geographic_jurisdiction: str
    language: str
    document_category: str
    original_filename: str
    relative_path: str
    file_hash: str
    file_size: int
    page_count: int | None
    source_authenticity_status: str
    processing_status: str
    validation_status: str
    ingestion_status: str
    is_exact_duplicate: bool
    duplicate_of: str | None
    registered_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_pdf_pages(file_path: Path) -> int | None:
    if file_path.suffix.lower() != ".pdf" or pymupdf is None:
        return None
    try:
        with pymupdf.open(file_path) as doc:
            return int(doc.page_count)
    except Exception:
        return None


def _load_sidecar_metadata(file_path: Path) -> dict[str, Any]:
    """Load optional sidecar `<filename>.meta.json` or `<stem>.meta.json` without inventing metadata."""
    candidates = (
        file_path.with_name(f"{file_path.name}.meta.json"),
        file_path.with_suffix(".meta.json"),
    )
    for cand in candidates:
        data = read_json_safe(cand)
        if isinstance(data, dict):
            return data
    return {}


def _load_catalog_by_filename(manifests_dir: Path) -> dict[str, dict[str, str]]:
    catalog_path = manifests_dir / "source_acquisition_catalog.csv"
    rows = read_csv_rows(catalog_path)
    by_rel: dict[str, dict[str, str]] = {}
    for row in rows:
        local_rel = (row.get("local_relative_path") or "").strip().replace("\\", "/")
        if local_rel:
            by_rel[local_rel] = row
    return by_rel


def _infer_category(raw_root: Path, file_path: Path) -> str:
    try:
        rel = file_path.relative_to(raw_root)
    except ValueError:
        return "uncategorized"
    if len(rel.parts) >= 2 and rel.parts[0] in RAW_CATEGORIES:
        return rel.parts[0]
    return "uncategorized"


def _clean_meta_value(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def register_documents(root: Path | str | None = None) -> dict[str, Any]:
    """
    Discover original files in 01_raw/, compute hashes & PDF page counts,
    detect exact duplicates, and write document_manifest.{csv,json}.
    """
    paths = ensure_workspace_structure(root)
    prior_json = read_json_safe(paths.manifests / "document_manifest.json") or {}
    prior_by_rel: dict[str, Mapping[str, Any]] = {
        str(rec.get("relative_path") or ""): rec
        for rec in (prior_json.get("documents") or [])
        if isinstance(rec, Mapping)
    }
    catalog_by_rel = _load_catalog_by_filename(paths.manifests)

    raw_files: list[Path] = []
    for path in sorted(paths.raw.rglob("*"), key=lambda p: str(p).lower()):
        if not path.is_file():
            continue
        if path.name.lower().endswith(".meta.json") or path.name.lower().startswith("readme"):
            continue
        if path.suffix.lower() not in SUPPORTED_RAW_EXTENSIONS:
            continue
        raw_files.append(path)

    seen_hashes: dict[str, str] = {}
    records: list[DocumentManifestRecord] = []
    exact_duplicates: list[dict[str, str]] = []
    now_iso = utc_now_iso()

    for file_path in raw_files:
        rel_path = file_path.relative_to(paths.root).as_posix()
        rel_under_raw = file_path.relative_to(paths.raw).as_posix()
        file_hash = sha256_file(file_path)
        doc_id = deterministic_doc_id(file_hash)
        size_bytes = file_path.stat().st_size
        page_count = _count_pdf_pages(file_path)
        category = _infer_category(paths.raw, file_path)

        is_dup = file_hash in seen_hashes
        dup_of = seen_hashes.get(file_hash)
        if not is_dup:
            seen_hashes[file_hash] = doc_id
        else:
            exact_duplicates.append(
                {
                    "duplicate_path": rel_path,
                    "duplicate_of_document_id": str(dup_of),
                    "file_hash": file_hash,
                }
            )

        sidecar = _load_sidecar_metadata(file_path)
        catalog_row = catalog_by_rel.get(rel_path) or catalog_by_rel.get(f"01_raw/{rel_under_raw}") or {}
        prior = prior_by_rel.get(rel_path) or {}

        title = _clean_meta_value(
            sidecar.get("document_title") or catalog_row.get("title") or file_path.stem.replace("_", " "),
            default=file_path.stem,
        )
        publisher = _clean_meta_value(sidecar.get("publisher") or catalog_row.get("publisher"))
        authority = _clean_meta_value(sidecar.get("source_authority") or catalog_row.get("source_authority"))
        source_url = _clean_meta_value(sidecar.get("source_url") or catalog_row.get("resolved_pdf_url") or catalog_row.get("official_source_page"))
        pub_date = _clean_meta_value(sidecar.get("publication_date") or catalog_row.get("publication_date"))
        eff_date = _clean_meta_value(sidecar.get("effective_date") or catalog_row.get("effective_date"), default="not_specified")
        version = _clean_meta_value(sidecar.get("document_version") or catalog_row.get("document_version"))
        jurisdiction = _clean_meta_value(sidecar.get("geographic_jurisdiction") or catalog_row.get("geographic_jurisdiction"))
        language = _clean_meta_value(sidecar.get("language") or catalog_row.get("language"))
        authenticity = _clean_meta_value(
            sidecar.get("source_authenticity_status") or catalog_row.get("authenticity_status"),
            default="unverified_local_file",
        )

        # Preserve downstream statuses only if the underlying file hash matches
        same_hash = prior.get("file_hash") == file_hash
        processing_status = str(prior.get("processing_status") or "acquired") if same_hash else "acquired"
        validation_status = str(prior.get("validation_status") or "not_validated") if same_hash else "not_validated"
        ingestion_status = str(prior.get("ingestion_status") or "not_ingested") if same_hash else "not_ingested"

        if is_dup:
            processing_status = "duplicate_exact"

        records.append(
            DocumentManifestRecord(
                document_id=doc_id,
                document_title=title,
                publisher=publisher,
                source_authority=authority,
                source_url=source_url,
                publication_date=pub_date,
                effective_date=eff_date,
                document_version=version,
                geographic_jurisdiction=jurisdiction,
                language=language,
                document_category=category,
                original_filename=file_path.name,
                relative_path=rel_path,
                file_hash=file_hash,
                file_size=size_bytes,
                page_count=page_count,
                source_authenticity_status=authenticity,
                processing_status=processing_status,
                validation_status=validation_status,
                ingestion_status=ingestion_status,
                is_exact_duplicate=is_dup,
                duplicate_of=dup_of,
                registered_at=now_iso,
            )
        )

    csv_rows: list[dict[str, Any]] = []
    for rec in records:
        row = rec.to_dict()
        row["page_count"] = "" if rec.page_count is None else rec.page_count
        row["duplicate_of"] = rec.duplicate_of or ""
        csv_rows.append(row)

    manifest_csv = paths.manifests / "document_manifest.csv"
    manifest_json = paths.manifests / "document_manifest.json"
    atomic_write_csv(manifest_csv, csv_rows, DOCUMENT_MANIFEST_COLUMNS)
    summary_payload = {
        "schema_version": "oracle-document-manifest-1.0",
        "generated_at": now_iso,
        "workspace_root": str(paths.root),
        "total_files": len(records),
        "unique_document_count": len(seen_hashes),
        "exact_duplicate_count": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "documents": [rec.to_dict() for rec in records],
    }
    atomic_write_json(manifest_json, summary_payload)
    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register raw documents in ORACLE-Dataset.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root directory.")
    args = parser.parse_args(argv)
    result = register_documents(args.root)
    print(
        f"Registered {result['total_files']} file(s) "
        f"({result['unique_document_count']} unique, {result['exact_duplicate_count']} exact duplicates)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
