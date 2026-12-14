"""
Document Scalability & Storage-Efficiency Benchmarks (Parts C2 & C3).

Measures genuine CPU runtime, peak traced memory (tracemalloc), chunk reduction,
and CPU all-MiniLM-L6-v2 embedding + PersistentEmbeddingCache throughput on real
pages from ORACLE-Dataset without fabricating LLM or Neo4j write metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Sequence

import pymupdf

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ORACLE_ROOT = Path(
    os.getenv("ORACLE_PROJECT_ROOT", str(DEFAULT_DATASET_ROOT.parent / "Project"))
)


def _ensure_oracle_benchmark_imports(*, need_embeddings: bool) -> bool:
    """Return True if Project Oracle runtime modules are importable in the current interpreter."""
    try:
        from src.config.settings import Settings  # noqa: F401
        from src.ingestion.pdf_reader import PDFReader  # noqa: F401
        if need_embeddings:
            from src.embeddings.embedder import SentenceTransformerEmbedder  # noqa: F401
        return True
    except ImportError:
        return False


def _delegate_to_oracle_venv(oracle_root: Path, raw_argv: Sequence[str]) -> int:
    """Delegate benchmark execution to Project Oracle's .venv Python when launched from ORACLE-Dataset .venv."""
    oracle_py = oracle_root / ".venv" / "Scripts" / "python.exe"
    if not oracle_py.is_file():
        print(
            f"[ERROR] Oracle Python environment not found at {oracle_py}; "
            "install project-oracle and oracle-dataset in Project\\.venv or set ORACLE_PROJECT_ROOT.",
            file=sys.stderr,
        )
        return 2
    cmd = [str(oracle_py), "-m", "scripts.run_benchmarks", *raw_argv]
    proc = subprocess.run(cmd, cwd=str(oracle_root), check=False)
    return int(proc.returncode)


def _build_subset_pdf(src_pdf: Path, target_pages: int, out_pdf: Path) -> int:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(src_pdf) as src:
        take = min(target_pages, int(src.page_count))
        dst = pymupdf.open()
        try:
            dst.insert_pdf(src, from_page=0, to_page=take - 1)
            dst.save(out_pdf)
        finally:
            dst.close()
    return take


def run_benchmarks(
    *,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    oracle_root: Path = DEFAULT_ORACLE_ROOT,
    source_pdf: Path | None = None,
    workloads: Sequence[int] = (10, 25, 50, 100, 200, 358),
    run_embeddings: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    from scripts.audit_documents import audit_pdf_document
    from src.config.settings import Settings
    from src.embeddings.cache import CachedEmbeddingModel
    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.ingestion.chunker import DocumentChunker
    from src.ingestion.pdf_reader import PDFReader
    from src.ingestion.text_cleaner import TextCleaner

    bench_dir = output_dir or (dataset_root / "11_benchmarks")
    tmp_dir = bench_dir / "_workloads"
    bench_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Pick largest multi-hundred-page real PDF available in 01_raw/
    if source_pdf is None:
        candidates = sorted(
            (dataset_root / "01_raw").rglob("*.pdf"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        # Prefer Orange Book / KSDMA / Ernakulam DDMP cleanly
        preferred = dataset_root / "01_raw" / "state_plans" / "kerala_orange_book_2026.pdf"
        source_pdf = preferred if preferred.is_file() else (candidates[0] if candidates else oracle_root / "data" / "raw" / "Floods.pdf")

    if not source_pdf.is_file():
        raise FileNotFoundError(f"Benchmark source PDF not found: {source_pdf}")

    with pymupdf.open(source_pdf) as probe_doc:
        total_src_pages = int(probe_doc.page_count)

    embedder = None
    if run_embeddings:
        s = Settings.from_environment()
        embedder = SentenceTransformerEmbedder(
            s.embedding_model,
            s.embedding_dimension,
            device=s.embedding_device,
            normalize_embeddings=s.embedding_normalize,
            local_files_only=True,
        )

    reader = PDFReader()
    cleaner = TextCleaner()
    baseline_chunker = DocumentChunker(skip_boilerplate_fragments=False)
    optimized_chunker = DocumentChunker(skip_boilerplate_fragments=True)

    results: list[dict[str, Any]] = []
    for n_pages in workloads:
        if n_pages > total_src_pages:
            actual_pdf = bench_dir / "_workloads" / f"workload_max_{total_src_pages}p.pdf"
            actual_pages = _build_subset_pdf(source_pdf, total_src_pages, actual_pdf)
        else:
            actual_pdf = bench_dir / "_workloads" / f"workload_{n_pages}p.pdf"
            actual_pages = _build_subset_pdf(source_pdf, n_pages, actual_pdf)

        # 1. PDF inspection (page-level audit)
        tracemalloc.start()
        t0 = time.perf_counter()
        audit_summary, page_rows = audit_pdf_document(
            actual_pdf,
            {"document_id": f"BENCH-{actual_pages}P", "original_filename": actual_pdf.name, "relative_path": actual_pdf.name, "document_category": "benchmark"},
        )
        audit_sec = time.perf_counter() - t0
        _, audit_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 2. Baseline ingestion text extraction + cleaning + chunking
        tracemalloc.start()
        t0 = time.perf_counter()
        raw_doc = reader.read(actual_pdf)
        native_sec = time.perf_counter() - t0
        base_clean = cleaner.clean_document(raw_doc, remove_repeated_margins=False, normalize_ocr_artifacts=False)
        base_chunks = baseline_chunker.chunk_document(base_clean)
        base_chunk_sec = time.perf_counter() - t0
        _, base_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        base_stats = DocumentChunker.analyze_chunk_efficiency(base_chunks)

        # 3. Optimized margin-stripping + boilerplate chunk filtering
        tracemalloc.start()
        t0 = time.perf_counter()
        opt_clean = cleaner.clean_document(raw_doc, remove_repeated_margins=True, normalize_ocr_artifacts=True)
        opt_chunks = optimized_chunker.chunk_document(opt_clean)
        opt_chunk_sec = time.perf_counter() - t0
        _, opt_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        opt_stats = DocumentChunker.analyze_chunk_efficiency(opt_chunks)

        # 4. Embedding benchmark (true cold Pass 1 vs warm Pass 2 cache reuse on isolated per-workload cache)
        emb_cold_sec = None
        emb_warm_sec = None
        emb_cache_hit_rate = None
        if embedder is not None and opt_chunks:
            w_cache_dir = bench_dir / "_bench_emb_cache" / f"w_{actual_pages}p"
            if w_cache_dir.exists():
                shutil.rmtree(w_cache_dir, ignore_errors=True)
            cached_embedder = CachedEmbeddingModel(embedder, w_cache_dir)
            before_hits = cached_embedder.cache_hits
            t0 = time.perf_counter()
            cached_embedder.embed_chunks(opt_chunks)
            emb_cold_sec = round(time.perf_counter() - t0, 4)

            t0 = time.perf_counter()
            cached_embedder.embed_chunks(opt_chunks)
            emb_warm_sec = round(time.perf_counter() - t0, 4)
            after_hits = cached_embedder.cache_hits
            warm_hits = after_hits - before_hits
            emb_cache_hit_rate = round(min(1.0, warm_hits / max(len(opt_chunks), 1)), 4)

        results.append(
            {
                "requested_pages": n_pages,
                "actual_pages": actual_pages,
                "source_pdf": source_pdf.name,
                "pdf_inspection_seconds": round(audit_sec, 4),
                "pdf_inspection_peak_mib": round(audit_peak / (1024 * 1024), 3),
                "native_extraction_seconds": round(native_sec, 4),
                "baseline_chunking_seconds": round(base_chunk_sec, 4),
                "baseline_peak_mib": round(base_peak / (1024 * 1024), 3),
                "baseline_chunk_stats": base_stats,
                "optimized_chunking_seconds": round(opt_chunk_sec, 4),
                "optimized_peak_mib": round(opt_peak / (1024 * 1024), 3),
                "optimized_chunk_stats": opt_stats,
                "chunk_count_delta": base_stats["chunk_count"] - opt_stats["chunk_count"],
                "char_reduction_bytes": base_stats["total_chars"] - opt_stats["total_chars"],
                "embedding_first_pass_seconds": emb_cold_sec,
                "embedding_cached_rerun_seconds": emb_warm_sec,
                "embedding_rerun_cache_hit_rate": emb_cache_hit_rate,
                "provenance_pages_mapped_pct": round(
                    100.0 * len({c.page_number for c in opt_chunks}) / max(sum(1 for p in opt_clean.pages if p.text.strip()), 1),
                    2,
                ),
                "ocr_status": "not_executed_external_tesseract_missing",
                "llm_extraction_status": "not_executed_remote_llm_deferred",
                "graph_persistence_status": "not_executed_live_db_protected",
            }
        )

    payload = {
        "schema_version": "oracle-scalability-benchmark-1.0",
        "source_pdf": str(source_pdf),
        "source_total_pages": total_src_pages,
        "workloads": results,
    }
    (bench_dir / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# ORACLE-Dataset Scalability & Storage Efficiency Benchmark",
        "",
        f"- **Source PDF:** `{source_pdf.name}` ({total_src_pages} pages)",
        f"- **Un-executed Stages (Explicitly Marked):** Live LLM Extraction (`remote LLM deferred`), Live AuraDB Persistence (`authorization boundary`), OCR (`Tesseract/OCRmyPDF not installed locally`).",
        "",
        "| Pages | Audit (s) | Baseline Chunks | Optimized Chunks | Char Saved | Embed Pass 1 (s) | Embed Cached Pass 2 (s) | Cache Hit Rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['actual_pages']} | {r['pdf_inspection_seconds']} | "
            f"{r['baseline_chunk_stats']['chunk_count']} | {r['optimized_chunk_stats']['chunk_count']} | "
            f"{r['char_reduction_bytes']} | {r['embedding_first_pass_seconds']} | "
            f"{r['embedding_cached_rerun_seconds']} | {r['embedding_rerun_cache_hit_rate']} |"
        )
    (bench_dir / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Execute real document scalability and storage efficiency benchmarks.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--oracle-root", type=Path, default=DEFAULT_ORACLE_ROOT)
    parser.add_argument("--source-pdf", type=Path, default=None)
    parser.add_argument("--workloads", type=str, default=None, help="Comma-separated page counts (e.g. 10,25).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output directory (defaults to 11_benchmarks/).")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args(raw_argv)

    if not _ensure_oracle_benchmark_imports(need_embeddings=not args.no_embeddings):
        return _delegate_to_oracle_venv(args.oracle_root, raw_argv)

    workloads: tuple[int, ...] = (10, 25, 50, 100, 200, 358)
    if args.workloads:
        workloads = tuple(int(x.strip()) for x in args.workloads.split(",") if x.strip())

    res = run_benchmarks(
        dataset_root=args.dataset_root,
        oracle_root=args.oracle_root,
        source_pdf=args.source_pdf,
        workloads=workloads,
        run_embeddings=not args.no_embeddings,
        output_dir=args.output_dir,
    )
    out_label = str(args.output_dir / "benchmark_results.json") if args.output_dir else "11_benchmarks/benchmark_results.json"
    print(f"Executed {len(res['workloads'])} workload benchmark(s) -> {out_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
