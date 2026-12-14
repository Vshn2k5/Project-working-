"""External GIS & Spatial Evidence Preparation Workflow (Part A11)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.common import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    detect_capabilities,
    deterministic_doc_id,
    deterministic_prefixed_id,
    ensure_workspace_structure,
    read_json_safe,
    sha256_file,
    utc_now_iso,
)
from scripts.prepare_ocr import _create_companion_pdf_from_text

SPATIAL_REGISTRY_COLUMNS: tuple[str, ...] = (
    "spatial_dataset_id",
    "dataset_name",
    "dataset_role",
    "risk_dimension",
    "relative_path",
    "file_hash",
    "source_authority",
    "license_and_permitted_use",
    "crs",
    "geographic_coverage",
    "spatial_resolution",
    "publication_date",
    "flood_scenario",
    "return_period",
    "boundary_version",
    "units",
    "known_limitations",
    "validation_status",
    "validation_errors",
)

REQUIRED_SPATIAL_METADATA_FIELDS: tuple[str, ...] = (
    "source_authority",
    "license_and_permitted_use",
    "crs",
    "geographic_coverage",
    "spatial_resolution",
    "publication_date",
    "flood_scenario",
    "return_period",
    "boundary_version",
    "units",
    "known_limitations",
)

VALID_RISK_DIMENSIONS: frozenset[str] = frozenset({"hazard", "exposure", "vulnerability", "overall_risk"})
SUPPORTED_SPATIAL_EXTENSIONS: frozenset[str] = frozenset(
    {".geojson", ".json", ".gpkg", ".shp", ".tif", ".tiff", ".kml"}
)


def validate_spatial_metadata(meta: Mapping[str, Any], *, file_path: Path) -> list[str]:
    """Validate mandatory georeferenced GIS dataset metadata and reject plain screenshots."""
    errors: list[str] = []
    if file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        errors.append("REJECTED_UNREFERENCED_IMAGE: Cannot compute spatial overlap from plain image screenshots.")
    for field_name in REQUIRED_SPATIAL_METADATA_FIELDS:
        val = str(meta.get(field_name) or "").strip()
        if not val or val.lower() == "unknown":
            errors.append(f"MISSING_REQUIRED_METADATA:{field_name}")
    dim = str(meta.get("risk_dimension") or "").strip().lower()
    if dim not in VALID_RISK_DIMENSIONS:
        errors.append(
            f"INVALID_RISK_DIMENSION: expected one of {sorted(VALID_RISK_DIMENSIONS)}, got {dim!r}"
        )
    return errors


def _write_qgis_instructions(spatial_dir: Path) -> Path:
    doc_path = spatial_dir / "QGIS_WORKFLOW.md"
    content = """# External QGIS / Spatial Processing Instructions (Part A11)

Project Oracle keeps full GIS engines external inside `D:\\Project_new\\ORACLE-Dataset\\06_spatial_analysis\\` and QGIS.

## Reproducible QGIS Processing Sequence

1. **CRS Alignment:** Reproject all vector layers (Kochi Municipal Wards, canal/drainage networks, road/bridge networks, critical facilities) and KSDMA flood hazard rasters to a common metric projected CRS for Kerala (e.g., `EPSG:32643` — WGS 84 / UTM zone 43N). Never perform area/length calculations in `EPSG:4326` degrees.
2. **Study-Area Clipping:** Clip regional/state layers cleanly to the verified Kochi Municipal Corporation / Ernakulam boundary (`Vector -> Geoprocessing Tools -> Clip`).
3. **Zonal Statistics & Hazard Classification:** Run `Zonal Statistics` (`Processing Toolbox -> Raster analysis -> Zonal statistics`) per ward boundary against each flood hazard scenario and return period cleanly preserving **hazard** depth/extent classes.
4. **Exposure Intersection:** Run `Intersection` (`Vector -> Geoprocessing Tools -> Intersection`) between flood hazard polygons and critical infrastructure/road/canal layers to compute **exposure** (separate from **vulnerability** and **overall_risk**).
5. **Export Verified Outputs:** Save tabular outputs as UTF-8 CSV under `06_spatial_analysis/qgis_outputs/` alongside a metadata JSON file (`source_authority`, `crs`, `return_period`, `flood_scenario`, `boundary_version`, `units`, `known_limitations`) and import them via:
   `D:\\Project_new\\ORACLE-Dataset\\.venv\\Scripts\\python.exe scripts\\prepare_spatial_evidence.py --import-csv 06_spatial_analysis\\qgis_outputs\\<file>.csv --meta-json 06_spatial_analysis\\qgis_outputs\\<file>.meta.json`
"""
    atomic_write_text(doc_path, content)
    return doc_path


def prepare_spatial_evidence(
    root: Path | str | None = None,
    *,
    import_csv: Path | None = None,
    meta_json: Path | None = None,
) -> dict[str, Any]:
    """
    Register raw GIS datasets in 01_raw/gis/, detect QGIS/GIS tooling, write reproducible
    QGIS instructions, and optionally import validated QGIS summary tables into companion PDFs.
    """
    paths = ensure_workspace_structure(root)
    caps = detect_capabilities()
    qgis_doc = _write_qgis_instructions(paths.spatial_analysis)

    gis_dir = paths.raw / "gis"
    records: list[dict[str, Any]] = []
    for path in sorted(gis_dir.rglob("*"), key=lambda p: str(p).lower()):
        if not path.is_file() or path.name.lower().endswith(".meta.json") or path.name.lower().startswith("readme"):
            continue
        sidecar = read_json_safe(path.with_name(f"{path.name}.meta.json")) or read_json_safe(path.with_suffix(".meta.json")) or {}
        f_hash = sha256_file(path)
        ds_id = deterministic_prefixed_id("GIS", f_hash)
        val_errors = validate_spatial_metadata(sidecar, file_path=path)
        records.append(
            {
                "spatial_dataset_id": ds_id,
                "dataset_name": str(sidecar.get("dataset_name") or path.stem),
                "dataset_role": str(sidecar.get("dataset_role") or "unknown"),
                "risk_dimension": str(sidecar.get("risk_dimension") or "unknown"),
                "relative_path": path.relative_to(paths.root).as_posix(),
                "file_hash": f_hash,
                "source_authority": str(sidecar.get("source_authority") or "unknown"),
                "license_and_permitted_use": str(sidecar.get("license_and_permitted_use") or "unknown"),
                "crs": str(sidecar.get("crs") or "unknown"),
                "geographic_coverage": str(sidecar.get("geographic_coverage") or "unknown"),
                "spatial_resolution": str(sidecar.get("spatial_resolution") or "unknown"),
                "publication_date": str(sidecar.get("publication_date") or "unknown"),
                "flood_scenario": str(sidecar.get("flood_scenario") or "unknown"),
                "return_period": str(sidecar.get("return_period") or "unknown"),
                "boundary_version": str(sidecar.get("boundary_version") or "unknown"),
                "units": str(sidecar.get("units") or "unknown"),
                "known_limitations": str(sidecar.get("known_limitations") or "Metadata sidecar missing or incomplete"),
                "validation_status": "validated" if not val_errors else "requires_review",
                "validation_errors": "; ".join(val_errors),
            }
        )

    imported_companion: dict[str, Any] | None = None
    if import_csv is not None:
        csv_path = import_csv if import_csv.is_absolute() else (paths.root / import_csv)
        if not csv_path.is_file():
            raise FileNotFoundError(f"QGIS summary CSV not found: {csv_path}")
        meta_path = meta_json if (meta_json and meta_json.is_absolute()) else (paths.root / meta_json if meta_json else csv_path.with_suffix(".meta.json"))
        meta = read_json_safe(meta_path) or {}
        val_errors = validate_spatial_metadata(meta, file_path=csv_path)
        if val_errors:
            raise ValueError(f"Cannot import spatial output without complete metadata: {val_errors}")

        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            qgis_rows = [dict(r) for r in csv.DictReader(fh)]
        csv_hash = sha256_file(csv_path)
        source_doc_id = str(meta.get("original_document_id") or deterministic_doc_id(csv_hash))
        lines = [
            f"Spatial Dataset Source: {meta.get('dataset_name', csv_path.stem)} ({source_doc_id})",
            f"Authority: {meta['source_authority']} | License: {meta['license_and_permitted_use']}",
            f"CRS: {meta['crs']} | Resolution: {meta['spatial_resolution']} | Coverage: {meta['geographic_coverage']}",
            f"Risk Dimension: {meta['risk_dimension']} | Scenario: {meta['flood_scenario']} | Return Period: {meta['return_period']}",
            f"Boundary Version: {meta['boundary_version']} | Units: {meta['units']}",
            f"Limitations: {meta['known_limitations']}",
            "Evidence Nature: computed_spatial_finding (NOT verbatim text)",
            "",
        ]
        for idx, row in enumerate(qgis_rows[:60], start=1):
            summary = "; ".join(f"{k}={v}" for k, v in row.items() if str(v).strip())
            lines.append(f"Feature {idx}: {summary}")

        out_pdf = paths.spatial_analysis / f"{source_doc_id}_{csv_path.stem}_spatial_companion.pdf"
        _create_companion_pdf_from_text(
            title=f"Computed Spatial Evidence Companion — {meta.get('dataset_name', csv_path.stem)}",
            header_meta={
                "Original Document / Dataset ID": source_doc_id,
                "Source Authority": meta["source_authority"],
                "CRS": meta["crs"],
                "Risk Dimension": meta["risk_dimension"],
                "Evidence Nature": "computed_spatial_finding",
            },
            pages=[(1, "\n".join(lines))],
            out_path=out_pdf,
        )
        out_hash = sha256_file(out_pdf)
        imported_companion = {
            "prepared_document_id": deterministic_doc_id(out_hash),
            "original_document_id": source_doc_id,
            "source_csv_relative_path": csv_path.relative_to(paths.root).as_posix(),
            "companion_pdf_relative_path": out_pdf.relative_to(paths.root).as_posix(),
            "output_sha256": out_hash,
            "feature_rows_imported": len(qgis_rows),
            "evidence_nature": "computed_spatial_finding",
            "metadata": meta,
        }
        atomic_write_json(paths.spatial_analysis / f"{csv_path.stem}_import_record.json", imported_companion)

    atomic_write_csv(paths.spatial_analysis / "spatial_registry.csv", records, SPATIAL_REGISTRY_COLUMNS)
    atomic_write_json(
        paths.spatial_analysis / "spatial_registry.json",
        {
            "schema_version": "oracle-spatial-registry-1.0",
            "generated_at": utc_now_iso(),
            "qgis_process_path": caps.qgis_process_path,
            "geopandas_available": bool(caps.geopandas_version),
            "pyogrio_available": bool(caps.pyogrio_version),
            "rasterio_available": bool(caps.rasterio_version),
            "qgis_instructions": qgis_doc.relative_to(paths.root).as_posix(),
            "registered_dataset_count": len(records),
            "datasets": records,
            "imported_companion": imported_companion,
        },
    )
    return {
        "qgis_available": bool(caps.qgis_process_path),
        "registered_dataset_count": len(records),
        "qgis_instructions": str(qgis_doc),
        "imported_companion": imported_companion,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register external GIS assets and import validated QGIS outputs.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--import-csv", type=Path, default=None, help="Path to validated QGIS output CSV.")
    parser.add_argument("--meta-json", type=Path, default=None, help="Metadata JSON paired with --import-csv.")
    args = parser.parse_args(argv)
    res = prepare_spatial_evidence(args.root, import_csv=args.import_csv, meta_json=args.meta_json)
    print(
        f"Spatial registry updated ({res['registered_dataset_count']} dataset(s); "
        f"qgis_available={res['qgis_available']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
