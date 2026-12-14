"""Shared utilities, capability detection, atomic persistence, and state tracking for ORACLE-Dataset."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

RAW_CATEGORIES: tuple[str, ...] = (
    "legislation",
    "national_plans",
    "state_plans",
    "district_plans",
    "local_plans",
    "historical_floods",
    "master_plan",
    "budgets",
    "engineering",
    "infrastructure",
    "gis",
)

PROVENANCE_EVIDENCE_NATURES: tuple[str, ...] = (
    "verbatim_original_text",
    "ocr_transcribed_text",
    "reviewed_translation",
    "structured_table_derived_evidence",
    "visual_observation",
    "computed_spatial_finding",
)

LIFECYCLE_STATES: tuple[str, ...] = (
    "acquired",
    "audited",
    "preprocessing_required",
    "prepared",
    "requires_review",
    "validated",
    "approved",
    "rejected",
    "ready_for_ingestion",
)


def resolve_dataset_root(root: Path | str | None = None) -> Path:
    """Resolve the independent ORACLE-Dataset root directory."""
    if root is not None:
        return Path(root).resolve()
    env_root = os.getenv("ORACLE_DATASET_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class WorkspacePaths:
    root: Path
    raw: Path
    audit: Path
    searchable_pdfs: Path
    extracted_tables: Path
    visual_evidence: Path
    spatial_analysis: Path
    prepared_documents: Path
    validated: Path
    oracle_ready: Path
    manifests: Path
    benchmarks: Path
    extraction_cache: Path
    embedding_cache: Path
    ingestion_checkpoints: Path
    rejected: Path
    scripts: Path
    tests: Path


def get_workspace_paths(root: Path | str | None = None) -> WorkspacePaths:
    """Return canonical directory paths for ORACLE-Dataset."""
    base = resolve_dataset_root(root)
    return WorkspacePaths(
        root=base,
        raw=base / "01_raw",
        audit=base / "02_document_audit",
        searchable_pdfs=base / "03_searchable_pdfs",
        extracted_tables=base / "04_extracted_tables",
        visual_evidence=base / "05_visual_evidence",
        spatial_analysis=base / "06_spatial_analysis",
        prepared_documents=base / "07_prepared_documents",
        validated=base / "08_validated",
        oracle_ready=base / "09_oracle_ready",
        manifests=base / "10_manifests",
        benchmarks=base / "11_benchmarks",
        extraction_cache=base / "12_extraction_cache",
        embedding_cache=base / "13_embedding_cache",
        ingestion_checkpoints=base / "14_ingestion_checkpoints",
        rejected=base / "15_rejected",
        scripts=base / "scripts",
        tests=base / "tests",
    )


def ensure_workspace_structure(root: Path | str | None = None) -> WorkspacePaths:
    """Create missing workspace directories without modifying existing files."""
    paths = get_workspace_paths(root)
    for attr in (
        paths.raw,
        paths.audit,
        paths.searchable_pdfs,
        paths.extracted_tables,
        paths.visual_evidence,
        paths.spatial_analysis,
        paths.prepared_documents,
        paths.validated,
        paths.oracle_ready,
        paths.manifests,
        paths.benchmarks,
        paths.extraction_cache,
        paths.embedding_cache,
        paths.ingestion_checkpoints,
        paths.rejected,
        paths.scripts,
        paths.tests,
    ):
        attr.mkdir(parents=True, exist_ok=True)
    for cat in RAW_CATEGORIES:
        (paths.raw / cat).mkdir(parents=True, exist_ok=True)
    return paths


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 hash of a file using streaming reads."""
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deterministic_doc_id(file_hash: str) -> str:
    """Match Project Oracle's DOC-<16 hex chars> document identifier scheme."""
    return f"DOC-{file_hash[:16]}"


def deterministic_prefixed_id(prefix: str, content: str, length: int = 12) -> str:
    return f"{prefix}-{sha256_text(content)[:length]}"


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"neo4j\+s://[^\s\"']+", re.IGNORECASE),
    re.compile(r"(password|api_key|token|secret)\s*[:=]\s*[^\s,;\"']+", re.IGNORECASE),
)


def sanitize_text_no_secrets(text: str) -> str:
    """Ensure credential-like tokens never leak into manifests or logs."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically write bytes via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    serialized = json.dumps(data, indent=indent, ensure_ascii=False, sort_keys=False) + "\n"
    atomic_write_text(path, serialized, encoding="utf-8")


def read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def atomic_write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    """Atomically write rows to a UTF-8 CSV file with exact column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _probe_module_version(module_name: str, attr: str = "__version__") -> str | None:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return None
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, attr, None)
        if ver is None and module_name == "pymupdf":
            ver = getattr(mod, "__doc__", "")
        return str(ver) if ver else "installed"
    except Exception:
        return "installed_unverified"


def _find_windows_executable(name: str, extra_candidates: Sequence[Path] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in extra_candidates:
        if "*" in str(candidate):
            parent = candidate.parent
            if parent.is_dir():
                for match in sorted(parent.glob(candidate.name)):
                    if match.is_file():
                        return str(match)
        elif candidate.is_file():
            return str(candidate)
    return None


@dataclass(frozen=True, slots=True)
class ToolCapabilities:
    python_version: str
    python_executable: str
    pymupdf_version: str | None
    pandas_version: str | None
    openpyxl_version: str | None
    pytest_version: str | None
    ocrmypdf_path: str | None
    ocrmypdf_version: str | None
    tesseract_path: str | None
    tesseract_version: str | None
    tesseract_languages: tuple[str, ...]
    docling_version: str | None
    qgis_process_path: str | None
    geopandas_version: str | None
    pyogrio_version: str | None
    rasterio_version: str | None
    missing_optional_tools: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_capabilities() -> ToolCapabilities:
    """Detect available Python packages and external OCR/table/GIS binaries cleanly."""
    pymupdf_ver = _probe_module_version("pymupdf")
    pandas_ver = _probe_module_version("pandas")
    openpyxl_ver = _probe_module_version("openpyxl")
    pytest_ver = _probe_module_version("pytest")
    docling_ver = _probe_module_version("docling")
    geopandas_ver = _probe_module_version("geopandas")
    pyogrio_ver = _probe_module_version("pyogrio")
    rasterio_ver = _probe_module_version("rasterio")

    tesseract_exe = _find_windows_executable(
        "tesseract",
        (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Users") / os.getlogin() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe"
            if hasattr(os, "getlogin")
            else Path("tesseract.exe"),
        ),
    )
    tesseract_ver: str | None = None
    tesseract_langs: list[str] = []
    if tesseract_exe:
        try:
            ver_out = subprocess.run(
                [tesseract_exe, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if ver_out.returncode == 0 and ver_out.stdout.strip():
                tesseract_ver = ver_out.stdout.splitlines()[0].strip()
            lang_out = subprocess.run(
                [tesseract_exe, "--list-langs"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if lang_out.returncode == 0:
                lines = [ln.strip() for ln in lang_out.stdout.splitlines() if ln.strip()]
                tesseract_langs = [ln for ln in lines if not ln.lower().startswith("list of available")]
        except Exception:
            pass

    ocrmypdf_exe = _find_windows_executable("ocrmypdf")
    ocrmypdf_ver: str | None = _probe_module_version("ocrmypdf")
    if ocrmypdf_exe and not ocrmypdf_ver:
        try:
            out = subprocess.run([ocrmypdf_exe, "--version"], capture_output=True, text=True, timeout=10, check=False)
            if out.returncode == 0 and out.stdout.strip():
                ocrmypdf_ver = out.stdout.splitlines()[0].strip()
        except Exception:
            pass

    qgis_exe = _find_windows_executable(
        "qgis_process",
        (
            Path(r"C:\Program Files\QGIS*\bin\qgis_process-qgis.bat"),
            Path(r"C:\Program Files\QGIS*\bin\qgis_process.bat"),
            Path(r"C:\OSGeo4W\bin\qgis_process.bat"),
        ),
    )

    missing: list[dict[str, str]] = []
    if not tesseract_exe:
        missing.append({
            "tool": "tesseract",
            "purpose": "Selective OCR engine for scanned English and Malayalam pages",
            "install_instruction": "winget install --id UB-Mannheim.TesseractOCR (include eng + mal tessdata traineddata files)",
        })
    elif "mal" not in tesseract_langs:
        missing.append({
            "tool": "tesseract-mal",
            "purpose": "Malayalam script OCR traineddata (mal)",
            "install_instruction": "Download mal.traineddata from tesseract-ocr/tessdata into Tesseract tessdata folder (or select Malayalam in installer)",
        })
    if not ocrmypdf_exe and not ocrmypdf_ver:
        missing.append({
            "tool": "ocrmypdf",
            "purpose": "Searchable PDF OCR layer generation with deskew/rotation",
            "install_instruction": r"D:\Project_new\ORACLE-Dataset\.venv\Scripts\python.exe -m pip install ocrmypdf (requires Tesseract & Ghostscript)",
        })
    if not docling_ver:
        missing.append({
            "tool": "docling",
            "purpose": "Complex multi-page financial/engineering PDF table extraction (optional upgrade over native PyMuPDF tables)",
            "install_instruction": r"D:\Project_new\ORACLE-Dataset\.venv\Scripts\python.exe -m pip install docling",
        })
    if not qgis_exe:
        missing.append({
            "tool": "qgis_process",
            "purpose": "External GIS vector/raster intersection and exposure calculations",
            "install_instruction": "Install QGIS LTR on Windows or process GIS externally in QGIS Desktop and import GeoJSON/CSV summaries via prepare_spatial_evidence.py",
        })

    return ToolCapabilities(
        python_version=sys.version.split()[0],
        python_executable=sys.executable,
        pymupdf_version=pymupdf_ver,
        pandas_version=pandas_ver,
        openpyxl_version=openpyxl_ver,
        pytest_version=pytest_ver,
        ocrmypdf_path=ocrmypdf_exe,
        ocrmypdf_version=ocrmypdf_ver,
        tesseract_path=tesseract_exe,
        tesseract_version=tesseract_ver,
        tesseract_languages=tuple(tesseract_langs),
        docling_version=docling_ver,
        qgis_process_path=qgis_exe,
        geopandas_version=geopandas_ver,
        pyogrio_version=pyogrio_ver,
        rasterio_version=rasterio_ver,
        missing_optional_tools=tuple(missing),
    )


def compute_stage_signature(
    *,
    stage: str,
    inputs: Sequence[Path],
    config: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic signature from input file hashes and stage config."""
    items: list[str] = [f"stage={stage}"]
    if config:
        items.append("cfg=" + json.dumps(dict(config), sort_keys=True, ensure_ascii=False))
    for path in sorted((Path(p) for p in inputs), key=lambda x: str(x).lower()):
        if path.is_file():
            items.append(f"file={path.name}:{sha256_file(path)}")
        else:
            items.append(f"missing={path.name}")
    return sha256_text("|".join(items))


def load_preparation_state(root: Path | str | None = None) -> dict[str, Any]:
    paths = get_workspace_paths(root)
    state_file = paths.manifests / "preparation_state.json"
    data = read_json_safe(state_file)
    if isinstance(data, dict) and "stages" in data:
        return data
    return {
        "schema_version": "oracle-dataset-state-1.0",
        "updated_at": utc_now_iso(),
        "stages": {},
    }


def save_preparation_state(state: dict[str, Any], root: Path | str | None = None) -> Path:
    paths = get_workspace_paths(root)
    state["updated_at"] = utc_now_iso()
    state_file = paths.manifests / "preparation_state.json"
    atomic_write_json(state_file, state)
    return state_file


def stage_is_current(
    state: Mapping[str, Any],
    stage_key: str,
    signature: str,
    expected_outputs: Sequence[Path],
) -> bool:
    """Return True if a stage already succeeded with identical inputs/config and outputs still exist."""
    entry = (state.get("stages") or {}).get(stage_key)
    if not isinstance(entry, dict):
        return False
    if entry.get("status") != "completed":
        return False
    if entry.get("signature") != signature:
        return False
    return all(Path(p).exists() for p in expected_outputs)


def record_stage_result(
    state: dict[str, Any],
    *,
    stage_key: str,
    signature: str,
    status: str,
    duration_seconds: float,
    tool_versions: Mapping[str, Any],
    outputs: Sequence[Path] = (),
    errors: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
) -> None:
    stages = state.setdefault("stages", {})
    stages[stage_key] = {
        "status": status,
        "signature": signature,
        "timestamp": utc_now_iso(),
        "duration_seconds": round(float(duration_seconds), 4),
        "tool_versions": dict(tool_versions),
        "outputs": [str(p) for p in outputs],
        "errors": [sanitize_text_no_secrets(e) for e in errors],
        "details": dict(details or {}),
    }


def timed_call() -> float:
    return time.perf_counter()
