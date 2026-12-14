"""Unified Resumable External Dataset Preparation CLI Runner (Part A14)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from scripts.acquisition_catalog import build_acquisition_catalog
from scripts.audit_documents import run_document_audit
from scripts.build_provenance_manifest import build_provenance_manifest
from scripts.common import (
    compute_stage_signature,
    detect_capabilities,
    ensure_workspace_structure,
    load_preparation_state,
    record_stage_result,
    save_preparation_state,
    stage_is_current,
    timed_call,
)
from scripts.curate_corpus import curate_corpus
from scripts.extract_tables import extract_tables_workflow
from scripts.prepare_ocr import run_selective_ocr
from scripts.prepare_spatial_evidence import prepare_spatial_evidence
from scripts.prepare_visual_evidence import prepare_visual_evidence
from scripts.register_documents import register_documents
from scripts.split_documents import parse_doc_ranges, split_registered_documents
from scripts.validate_dataset import validate_and_export_dataset


def _collect_raw_inputs(root: Path, doc_ids: Sequence[str] | None = None) -> list[Path]:
    paths = ensure_workspace_structure(root)
    files = [
        p
        for p in sorted(paths.raw.rglob("*"), key=lambda x: str(x).lower())
        if p.is_file() and not p.name.lower().startswith("readme")
    ]
    if doc_ids:
        manifest_path = paths.manifests / "document_manifest.json"
        if manifest_path.is_file():
            import json as _json

            m = _json.loads(manifest_path.read_text(encoding="utf-8"))
            wanted = {str(d["relative_path"]) for d in (m.get("documents") or []) if d.get("document_id") in set(doc_ids)}
            return [paths.root / rel for rel in sorted(wanted) if (paths.root / rel).is_file()]
    return files


def _run_resumable_stage(
    *,
    root: Path,
    state: dict[str, Any],
    stage_name: str,
    inputs: Sequence[Path],
    config: dict[str, Any],
    expected_outputs: Sequence[Path],
    force: bool,
    dry_run: bool,
    fn: Any,
) -> dict[str, Any]:
    sig = compute_stage_signature(stage=stage_name, inputs=inputs, config=config)
    if not force and not dry_run and stage_is_current(state, stage_name, sig, expected_outputs):
        return {"stage": stage_name, "skipped_unchanged": True, "signature": sig}

    t0 = timed_call()
    caps = detect_capabilities()
    tool_versions = {
        "python": caps.python_version,
        "pymupdf": caps.pymupdf_version,
        "pandas": caps.pandas_version,
        "openpyxl": caps.openpyxl_version,
        "tesseract": caps.tesseract_version,
        "ocrmypdf": caps.ocrmypdf_version,
        "docling": caps.docling_version,
        "qgis_process": caps.qgis_process_path,
    }
    try:
        result = fn()
        dur = timed_call() - t0
        if not dry_run:
            record_stage_result(
                state,
                stage_key=stage_name,
                signature=sig,
                status="completed",
                duration_seconds=dur,
                tool_versions=tool_versions,
                outputs=[p for p in expected_outputs if Path(p).exists()],
                details={"config": config},
            )
            save_preparation_state(state, root)
        return {"stage": stage_name, "skipped_unchanged": False, "duration_seconds": round(dur, 4), "result": result}
    except Exception as exc:
        dur = timed_call() - t0
        if not dry_run:
            record_stage_result(
                state,
                stage_key=stage_name,
                signature=sig,
                status="failed",
                duration_seconds=dur,
                tool_versions=tool_versions,
                errors=[f"{type(exc).__name__}: {exc}"],
                details={"config": config},
            )
            save_preparation_state(state, root)
        raise


def print_status(root: Path) -> int:
    paths = ensure_workspace_structure(root)
    caps = detect_capabilities()
    state = load_preparation_state(paths.root)
    payload = {
        "workspace_root": str(paths.root),
        "capabilities": caps.to_dict(),
        "preparation_state": state,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project Oracle external dataset preparation CLI runner.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cat = sub.add_parser("catalog", help="Build/update 10_manifests/source_acquisition_catalog.csv")
    p_cat.add_argument("--download", action="store_true", help="Attempt verified public HTTPS PDF downloads.")
    p_cat.add_argument("--catalog-id", action="append", default=None)

    for cmd in ("register", "audit", "curate", "split", "ocr", "tables", "visual", "spatial", "provenance", "validate", "export-ready", "run-all"):
        p = sub.add_parser(cmd, help=f"Execute the '{cmd}' preparation step.")
        p.add_argument("--doc-id", action="append", default=None, help="Process specific DOC-ID(s) only.")
        p.add_argument("--dry-run", action="store_true", help="Preview changes without modifying prepared PDFs/state.")
        p.add_argument("--force", action="store_true", help="Re-run even if input hashes & config match completed state.")
        if cmd in ("split", "run-all"):
            p.add_argument("--max-pages", type=int, default=50, help="Maximum pages per split batch (25/50/100/200).")
            p.add_argument("--page-ranges", type=str, default=None, help="Explicit page ranges (split only).")
            p.add_argument("--doc-range", action="append", default=None, help="Per-document range DOC-ID=1-25 (repeatable).")
        if cmd in ("ocr", "run-all"):
            p.add_argument("--languages", default="eng", help="OCR language packs (eng, mal, eng+mal).")
            p.add_argument("--workers", type=int, default=2, help="OCR CPU workers.")
        if cmd == "spatial":
            p.add_argument("--import-csv", type=Path, default=None, help="QGIS output CSV to import.")
            p.add_argument("--meta-json", type=Path, default=None, help="Metadata JSON for --import-csv.")
        if cmd == "validate":
            p.add_argument("--export-ready", action="store_true", help="Also copy approved files to 09_oracle_ready/.")

    sub.add_parser("status", help="Show environment capabilities and resumable preparation progress.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ensure_workspace_structure(args.root)
    cmd = args.command

    if cmd == "status":
        return print_status(paths.root)
    if cmd == "catalog":
        rows = build_acquisition_catalog(paths.root, download_public=args.download, catalog_ids=args.catalog_id)
        print(f"Catalog updated: {len(rows)} entries.")
        return 0

    state = load_preparation_state(paths.root)
    doc_ids = getattr(args, "doc_id", None)
    dry_run = bool(getattr(args, "dry_run", False))
    force = bool(getattr(args, "force", False))
    raw_inputs = _collect_raw_inputs(paths.root, doc_ids)

    def _run_register() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="register",
            inputs=raw_inputs,
            config={"scope": doc_ids or "all"},
            expected_outputs=[paths.manifests / "document_manifest.json", paths.manifests / "document_manifest.csv"],
            force=force,
            dry_run=dry_run,
            fn=lambda: register_documents(paths.root),
        )

    def _run_audit() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="audit",
            inputs=raw_inputs + [paths.manifests / "document_manifest.json"],
            config={"doc_ids": doc_ids},
            expected_outputs=[paths.audit / "document_audit.json", paths.audit / "page_audit.csv"],
            force=force,
            dry_run=dry_run,
            fn=lambda: run_document_audit(paths.root, doc_ids=doc_ids),
        )

    def _run_curate() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="curate",
            inputs=[paths.audit / "document_audit.json"],
            config={"doc_ids": doc_ids},
            expected_outputs=[paths.manifests / "curation_manifest.json", paths.manifests / "curation_manifest.csv"],
            force=force,
            dry_run=dry_run,
            fn=lambda: curate_corpus(paths.root, doc_ids=doc_ids),
        )

    def _run_split() -> dict[str, Any]:
        max_p = int(getattr(args, "max_pages", 50))
        ranges = getattr(args, "page_ranges", None)
        d_ranges = parse_doc_ranges(getattr(args, "doc_range", None)) or None
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="split",
            inputs=raw_inputs + [paths.manifests / "document_manifest.json"],
            config={"doc_ids": doc_ids, "max_pages": max_p, "ranges": ranges, "doc_ranges": d_ranges},
            expected_outputs=[paths.prepared_documents / "split_batches_manifest.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: split_registered_documents(
                paths.root,
                doc_ids=doc_ids,
                max_pages_per_batch=max_p,
                explicit_ranges=ranges,
                doc_ranges=d_ranges,
                dry_run=dry_run,
            ),
        )

    def _run_ocr() -> dict[str, Any]:
        langs = getattr(args, "languages", "eng")
        workers = int(getattr(args, "workers", 2))
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="ocr",
            inputs=[paths.audit / "document_audit.json"],
            config={"doc_ids": doc_ids, "languages": langs, "workers": workers},
            expected_outputs=[paths.searchable_pdfs / "ocr_manifest.csv"],
            force=force,
            dry_run=dry_run,
            fn=lambda: run_selective_ocr(
                paths.root, doc_ids=doc_ids, languages=langs, workers=workers, dry_run=dry_run
            ),
        )

    def _run_tables() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="tables",
            inputs=raw_inputs + [paths.audit / "document_audit.json"],
            config={"doc_ids": doc_ids},
            expected_outputs=[paths.extracted_tables / "table_manifest.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: extract_tables_workflow(paths.root, doc_ids=doc_ids),
        )

    def _run_visual() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="visual",
            inputs=raw_inputs + [paths.audit / "document_audit.json"],
            config={"doc_ids": doc_ids},
            expected_outputs=[paths.visual_evidence / "visual_evidence_manifest.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: prepare_visual_evidence(paths.root, doc_ids=doc_ids),
        )

    def _run_spatial() -> dict[str, Any]:
        imp_csv = getattr(args, "import_csv", None)
        m_json = getattr(args, "meta_json", None)
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="spatial",
            inputs=list((paths.raw / "gis").rglob("*")),
            config={"import_csv": str(imp_csv or "")},
            expected_outputs=[paths.spatial_analysis / "spatial_registry.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: prepare_spatial_evidence(paths.root, import_csv=imp_csv, meta_json=m_json),
        )

    def _run_provenance() -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="provenance",
            inputs=[p for p in (paths.prepared_documents / "split_batches_manifest.json", paths.extracted_tables / "table_manifest.json", paths.visual_evidence / "visual_evidence_manifest.json", paths.spatial_analysis / "spatial_registry.json") if p.exists()],
            config={},
            expected_outputs=[paths.manifests / "provenance_manifest.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: build_provenance_manifest(paths.root),
        )

    def _run_validate(*, export_flag: bool) -> dict[str, Any]:
        return _run_resumable_stage(
            root=paths.root,
            state=state,
            stage_name="export-ready" if export_flag else "validate",
            inputs=[paths.manifests / "provenance_manifest.json", paths.manifests / "human_approvals.json"],
            config={"export_ready": export_flag},
            expected_outputs=[paths.manifests / "approval_manifest.json"],
            force=force,
            dry_run=dry_run,
            fn=lambda: validate_and_export_dataset(paths.root, export_ready=export_flag),
        )

    dispatch = {
        "register": lambda: [_run_register()],
        "audit": lambda: [_run_audit()],
        "curate": lambda: [_run_curate()],
        "split": lambda: [_run_split()],
        "ocr": lambda: [_run_ocr()],
        "tables": lambda: [_run_tables()],
        "visual": lambda: [_run_visual()],
        "spatial": lambda: [_run_spatial()],
        "provenance": lambda: [_run_provenance()],
        "validate": lambda: [_run_validate(export_flag=bool(getattr(args, "export_ready", False)))],
        "export-ready": lambda: [_run_validate(export_flag=True)],
        "run-all": lambda: [
            _run_register(),
            _run_audit(),
            _run_curate(),
            _run_split(),
            _run_ocr(),
            _run_tables(),
            _run_visual(),
            _run_spatial(),
            _run_provenance(),
            _run_validate(export_flag=False),
        ],
    }
    outputs = dispatch[cmd]()
    print(json.dumps(outputs, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
