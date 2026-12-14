# ORACLE-Dataset — External Foundational Knowledge Preparation Workspace

Independent dataset acquisition, page-level auditing, curation, splitting, selective OCR, table/visual/spatial preparation, provenance validation, and resumable batch ingestion staging workspace for **Project Oracle**.

> **Architectural Boundary:** This workspace is strictly an external preparation, archival, and recovery staging environment. It is **not** an alternative query-serving database or vector store, and must **never** hold Neo4j or LLM credentials. All live retrieval continues through Project Oracle's single Neo4j AuraDB Free knowledge graph (`d6cee752`) and existing FastAPI backend.

---

## Directory Structure

- `01_raw/` — Unmodified original documents organized by authoritative category (`legislation`, `national_plans`, `state_plans`, `district_plans`, `local_plans`, `historical_floods`, `master_plan`, `budgets`, `engineering`, `infrastructure`, `gis`).
- `02_document_audit/` — PyMuPDF page-level quality, script, table, visual, spatial, and encoding audits (`document_audit.csv`, `page_audit.csv`, `document_audit.json`, `audit_summary.md`).
- `03_searchable_pdfs/` — Selective OCR outputs (`ocrmypdf` / `tesseract`), failure logs, and reviewed English companion PDFs.
- `04_extracted_tables/` — Extracted structured tables (`.csv`, `.json`) and reviewable companion evidence PDFs.
- `05_visual_evidence/` — Exported visual figures/diagrams, inspection manifests, and validated companion PDFs.
- `06_spatial_analysis/` — External QGIS workflow documentation (`QGIS_WORKFLOW.md`), dataset registry, and verified GIS summary companion PDFs.
- `07_prepared_documents/` — Safe logically split PDF batches (`<= max_pages`) and curation review manifests.
- `08_validated/` — Artifacts passing automated validation checks, awaiting explicit human approval.
- `09_oracle_ready/` — **Human-approved** ingestion-ready PDFs + `.provenance.json` sidecars.
- `10_manifests/` — Canonical source acquisition catalog, document manifest, curation manifest, provenance manifest, approval/rejection gates, batch preview, and resumable state (`preparation_state.json`).
- `11_benchmarks/` — Reproducible scalability & storage-efficiency benchmark outputs.
- `12_extraction_cache/` — Persistent atomic chunk extraction cache (live vs `fixture_isolated`).
- `13_embedding_cache/` — Persistent validated 384-D `all-MiniLM-L6-v2` processing/recovery cache.
- `14_ingestion_checkpoints/` — Atomic per-document / per-chunk ingestion state checkpoints & write lock.
- `15_rejected/` — Artifacts that failed integrity/provenance validation or were explicitly rejected.
- `scripts/` — Standalone preparation CLI modules + Oracle batch ingestion runner.
- `tests/` — Automated pytest verification suite for the preparation pipeline.

---

## Python Environments & Tool Dependencies

- **Preparation Environment (`D:\Project_new\ORACLE-Dataset\.venv`):** Lightweight dependencies only (`pymupdf`, `pandas`, `openpyxl`, `pytest`).
- **Oracle Runtime Environment (`D:\Project_new\Project\.venv`):** Used automatically by `scripts/ingest_approved_corpus.py` for CPU `all-MiniLM-L6-v2` embeddings, LLM extraction, capacity checks, and AuraDB persistence.
- **Optional External Tools (Installed Separately if Required):**
  - `tesseract` + `eng` & `mal` traineddata (`winget install --id UB-Mannheim.TesseractOCR`)
  - `ocrmypdf` (`pip install ocrmypdf` inside `ORACLE-Dataset\.venv`, plus Ghostscript + Tesseract)
  - `docling` (`pip install docling` inside `ORACLE-Dataset\.venv` for enhanced multi-page tables)
  - QGIS Desktop / `qgis_process` (for external vector/raster clipping & zonal statistics)

---

## Windows PowerShell Operational Commands

### 1–2. Open External Workspace & Activate Preparation Environment
```powershell
Set-Location D:\Project_new\ORACLE-Dataset
.\.venv\Scripts\Activate.ps1
python -m scripts.prepare_dataset status
```

### 3. Build Acquisition Catalog & Register Raw Documents
```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_dataset catalog --download
.\.venv\Scripts\python.exe -m scripts.prepare_dataset register
```

### 4–6. Audit Pages, Curate Relevant Sections, and Split Large PDFs
```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_dataset audit
.\.venv\Scripts\python.exe -m scripts.prepare_dataset curate
.\.venv\Scripts\python.exe -m scripts.prepare_dataset split --max-pages 50 --dry-run
.\.venv\Scripts\python.exe -m scripts.prepare_dataset split --max-pages 50
```

### 7–9. Run Selective OCR, Complex Tables, Visual & Spatial Preparation
```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_dataset ocr --languages eng+mal --workers 2
.\.venv\Scripts\python.exe -m scripts.prepare_dataset tables
.\.venv\Scripts\python.exe -m scripts.prepare_dataset visual
.\.venv\Scripts\python.exe -m scripts.prepare_dataset spatial
# Or import reviewed QGIS output CSV + metadata JSON:
.\.venv\Scripts\python.exe -m scripts.prepare_dataset spatial --import-csv 06_spatial_analysis\qgis_outputs\ward_exposure.csv --meta-json 06_spatial_analysis\qgis_outputs\ward_exposure.meta.json
```

### 10–12. Generate Provenance, Validate, Approve, and Export Ready PDFs
```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_dataset provenance
.\.venv\Scripts\python.exe -m scripts.prepare_dataset validate
# Record explicit human approval for a verified prepared batch:
.\.venv\Scripts\python.exe -m scripts.validate_dataset --approve <PREPARED_DOC_ID> --reviewer "<reviewer_id>" --notes "Verified source & tables" --export-ready
```

### 13–18. Batch Ingestion Preview, Capacity Check, Authorized Execution, Resume & Recovery
*(Executed from `D:\Project_new\Project` using Oracle's `.venv`, or auto-delegated when called directly)*

```powershell
Set-Location D:\Project_new\Project
# 13. Preview approved batch without DB writes:
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode preview --batch-size 25
# 14. Check remaining AuraDB Free capacity (70% foundational budget):
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode check-capacity
# 15. Execute explicitly authorized batch against verified target database:
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode execute --approve-batch --expected-database d6cee752 --batch-size 25
# 16. Resume interrupted processing / reconcile commit-before-checkpoint state:
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode reconcile
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode execute --approve-batch --expected-database d6cee752 --retry-failed
# 17. Review checkpoint statuses:
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode status
# 18. Inspect reconstruction plan from cached extractions & embeddings:
.\.venv\Scripts\python.exe D:\Project_new\ORACLE-Dataset\scripts\ingest_approved_corpus.py --mode reconstruct --expected-database d6cee752
```
