"""
Resumable, Capacity-Guarded Batch Ingestion & Recovery Runner (Parts B10, B12, C7).

Reuses Project Oracle's existing ingestion, embedding, extraction, quality-gate,
deduplication, capacity guard, and Neo4j repository services via Oracle's existing
virtual environment (`D:\\Project_new\\Project\\.venv`).
Never executes unauthorized writes against AuraDB or fabricates missing LLM extractions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

CHECKPOINT_STATES: tuple[str, ...] = (
    "pending",
    "parsed",
    "extraction_pending",
    "extracted",
    "validation_required",
    "validated",
    "embedded",
    "persistence_pending",
    "persisted",
    "verified",
    "failed",
    "blocked_capacity",
    "blocked_provider_unavailable",
)

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ORACLE_ROOT = Path(
    os.getenv("ORACLE_PROJECT_ROOT", str(DEFAULT_DATASET_ROOT.parent / "Project"))
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _ensure_oracle_imports(oracle_root: Path) -> bool:
    """Return True if Oracle dependencies (neo4j, pydantic, src) are importable in current interpreter."""
    _ = oracle_root
    try:
        import neo4j  # noqa: F401
        import pydantic  # noqa: F401
        from src.config.settings import Settings  # noqa: F401
        return True
    except ImportError:
        return False


def _delegate_to_oracle_venv(oracle_root: Path, raw_argv: Sequence[str]) -> int:
    """Delegate cleanly to Project Oracle's .venv Python if launched from ORACLE-Dataset .venv."""
    oracle_py = oracle_root / ".venv" / "Scripts" / "python.exe"
    if not oracle_py.is_file():
        print(
            f"[ERROR] Oracle Python environment not found at {oracle_py}; "
            "install project-oracle and oracle-dataset in Project\\.venv or set ORACLE_PROJECT_ROOT.",
            file=sys.stderr,
        )
        return 2
    cmd = [str(oracle_py), "-m", "scripts.ingest_approved_corpus", *raw_argv]
    proc = subprocess.run(cmd, cwd=str(oracle_root), check=False)
    return int(proc.returncode)


class BatchCheckpointStore:
    """Atomic per-document and per-chunk state store in 14_ingestion_checkpoints/."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def path_for_doc(self, doc_id: str) -> Path:
        return self.checkpoint_dir / f"{doc_id}_checkpoint.json"

    def load(self, doc_id: str) -> dict[str, Any]:
        p = self.path_for_doc(doc_id)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "document_id": doc_id,
            "status": "pending",
            "source_path": "",
            "chunks": {},
            "failures": [],
            "updated_at": _utc_now(),
        }

    def save(self, doc_id: str, payload: dict[str, Any]) -> Path:
        status = payload.get("status", "pending")
        if status not in CHECKPOINT_STATES:
            raise ValueError(f"Invalid checkpoint state: {status!r}")
        for ch in (payload.get("chunks") or {}).values():
            ch_state = ch.get("status", "pending")
            if ch_state not in CHECKPOINT_STATES:
                raise ValueError(f"Invalid chunk checkpoint state: {ch_state!r}")
        payload["updated_at"] = _utc_now()
        p = self.path_for_doc(doc_id)
        _atomic_write_json(p, payload)
        return p

    def list_all(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.checkpoint_dir.glob("*_checkpoint.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    out.append(data)
            except (OSError, json.JSONDecodeError):
                continue
        return out


def _load_approved_ready_items(dataset_root: Path, doc_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    approval_path = dataset_root / "10_manifests" / "approval_manifest.json"
    if not approval_path.is_file():
        return []
    payload = json.loads(approval_path.read_text(encoding="utf-8"))
    wanted = set(doc_ids) if doc_ids else None
    items: list[dict[str, Any]] = []
    for rec in payload.get("records") or []:
        if not rec.get("human_approved") or rec.get("lifecycle_status") not in ("approved", "ready_for_ingestion"):
            continue
        prep_id = str(rec.get("prepared_document_id") or "")
        orig_id = str(rec.get("original_document_id") or "")
        if wanted is not None and prep_id not in wanted and orig_id not in wanted:
            continue
        rel = rec.get("ready_relative_path") or rec.get("prepared_relative_path")
        if rel and (dataset_root / str(rel)).is_file():
            items.append({**rec, "resolved_file": dataset_root / str(rel)})
    return items


def _check_live_llm_availability(settings: Any, llm_provider: Any) -> tuple[bool, str]:
    """Verify configured live LLM provider reachability without falling back to FixtureReplayLLMProvider."""
    if getattr(llm_provider, "is_deterministic_fixture_provider", False):
        return False, "FixtureReplayLLMProvider cannot be used for real foundational corpus extraction."
    if hasattr(llm_provider, "list_models"):
        try:
            models = llm_provider.list_models()
            return True, f"provider_online ({len(models)} model(s) listed)"
        except Exception as exc:
            return False, f"provider_unreachable:{type(exc).__name__}:{exc}"
    if hasattr(llm_provider, "check_health"):
        ok = bool(llm_provider.check_health())
        return ok, "provider_ok" if ok else "provider_unhealthy"
    return True, "provider_assumed_ready_custom"


def reconcile_interrupted_checkpoint(
    *,
    doc_id: str,
    checkpoint: dict[str, Any],
    connection: Any,
) -> dict[str, Any]:
    """
    Reconcile cases where a Neo4j transaction committed right before interruption
    but the local checkpoint still showed 'persistence_pending'. Uses read-only Cypher.
    """
    with connection.read_session() as sess:
        row = sess.execute_read(
            lambda tx: tx.run(
                """
                MATCH (d:Document {id: $doc_id})
                OPTIONAL MATCH (d)-[:CONTAINS]->(c:Chunk)
                RETURN d.id AS doc_id, collect(c.id) AS chunk_ids
                """,
                doc_id=doc_id,
            ).single()
        )
    persisted_ids = set(row["chunk_ids"] or []) if row and row["doc_id"] else set()
    if not persisted_ids:
        return checkpoint

    chunks_map = checkpoint.setdefault("chunks", {})
    for cid, cinfo in chunks_map.items():
        if cid in persisted_ids and cinfo.get("status") in ("embedded", "persistence_pending", "persisted"):
            cinfo["status"] = "verified"
    if chunks_map and all(c.get("status") == "verified" for c in chunks_map.values()):
        checkpoint["status"] = "verified"
    elif persisted_ids:
        checkpoint["status"] = "persisted"
    return checkpoint


def run_batch_ingestion(
    *,
    dataset_root: Path,
    oracle_root: Path,
    mode: str,
    doc_ids: Sequence[str] | None = None,
    batch_size: int = 25,
    max_retries: int = 2,
    dry_run: bool = False,
    approve_batch: bool = False,
    expected_database: str | None = None,
    retry_failed: bool = False,
    connection: Any = None,
    settings: Any = None,
    embedder: Any = None,
    llm_provider: Any = None,
) -> dict[str, Any]:
    """
    Core batch ingestion orchestrator reused by CLI and unit/recovery tests.
    """
    from src.config.settings import Settings
    from src.embeddings.cache import CachedEmbeddingModel
    from src.embeddings.embedder import create_embedder
    from src.extraction.cache import PersistentExtractionCache
    from src.extraction.llm import LLMProviderError, create_llm_provider
    from src.extraction.pipeline import ExtractionPipeline
    from src.ingestion.chunker import DocumentChunker
    from src.ingestion.deduplication import (
        build_document_identity,
        classify_document_against_existing,
        fetch_existing_documents,
    )
    from src.ingestion.pdf_reader import PDFReader
    from src.ingestion.recovery import build_reconstruction_plan
    from src.ingestion.text_cleaner import TextCleaner
    from src.knowledge_graph.canonical import CanonicalEntityResolver
    from src.knowledge_graph.capacity import AuraDBCapacityGuard, acquire_ingestion_lock
    from src.knowledge_graph.connection import Neo4jConnection
    from src.knowledge_graph.repository import KnowledgeGraphRepository

    active_settings = settings or Settings.from_environment()
    owns_conn = False
    conn = connection
    if conn is None and mode in ("check-capacity", "preview", "execute", "reconstruct", "reconcile"):
        conn = Neo4jConnection(active_settings)
        owns_conn = True

    cp_store = BatchCheckpointStore(dataset_root / "14_ingestion_checkpoints")
    cap_guard = AuraDBCapacityGuard.from_settings(active_settings)

    try:
        if mode == "status":
            checkpoints = cp_store.list_all()
            return {"mode": "status", "checkpoints_count": len(checkpoints), "checkpoints": checkpoints}

        if mode == "reconstruct":
            plan = build_reconstruction_plan(
                dataset_root=dataset_root,
                connection=conn,
                target_database=expected_database or active_settings.neo4j_database,
            )
            return {"mode": "reconstruct", **plan.to_dict()}

        if mode == "check-capacity":
            assert conn is not None
            usage = cap_guard.inspect_current_usage(conn)
            node_budget = int(cap_guard.max_nodes_quota * cap_guard.budget_utilization)
            rel_budget = int(cap_guard.max_relationships_quota * cap_guard.budget_utilization)
            return {
                "mode": "check-capacity",
                "usage": usage.to_dict(),
                "quotas": {
                    "max_nodes_quota": cap_guard.max_nodes_quota,
                    "max_relationships_quota": cap_guard.max_relationships_quota,
                    "max_storage_bytes": cap_guard.max_storage_bytes,
                    "budget_utilization": cap_guard.budget_utilization,
                    "node_budget_limit": node_budget,
                    "relationship_budget_limit": rel_budget,
                    "remaining_node_budget": max(0, node_budget - usage.total_nodes),
                    "remaining_relationship_budget": max(0, rel_budget - usage.total_relationships),
                },
            }

        approved_items = _load_approved_ready_items(dataset_root, doc_ids=doc_ids)
        if mode == "reconcile":
            assert conn is not None
            updated = []
            for cp in cp_store.list_all():
                did = str(cp["document_id"])
                rec_cp = reconcile_interrupted_checkpoint(doc_id=did, checkpoint=cp, connection=conn)
                cp_store.save(did, rec_cp)
                updated.append({"document_id": did, "status": rec_cp["status"]})
            return {"mode": "reconcile", "reconciled": updated}

        # Prepare pipeline services reusing existing Oracle implementations
        reader = PDFReader()
        cleaner = TextCleaner()
        chunker = DocumentChunker(skip_boilerplate_fragments=True)
        ext_cache = PersistentExtractionCache(dataset_root / "12_extraction_cache")
        base_embedder = embedder or create_embedder(active_settings)
        cached_embedder = (
            base_embedder
            if isinstance(base_embedder, CachedEmbeddingModel)
            else CachedEmbeddingModel(base_embedder, dataset_root / "13_embedding_cache")
        )
        resolver = CanonicalEntityResolver()

        active_llm = llm_provider
        llm_ok = False
        llm_status_note = "not_initialized"
        if active_llm is None:
            try:
                active_llm = create_llm_provider(active_settings)
                llm_ok, llm_status_note = _check_live_llm_availability(active_settings, active_llm)
            except Exception as exc:
                llm_ok, llm_status_note = False, f"provider_config_or_unavailable:{type(exc).__name__}:{exc}"
        else:
            llm_ok, llm_status_note = _check_live_llm_availability(active_settings, active_llm)

        if mode == "preview":
            assert conn is not None
            usage = cap_guard.inspect_current_usage(conn)
            existing_docs = fetch_existing_documents(conn)
            preview_docs: list[dict[str, Any]] = []
            cand_node_ids: list[str] = []
            cand_rels: list[tuple[str, str, str]] = []
            total_chunks = 0
            total_chars = 0
            total_emb_floats = 0
            cached_ext_hits = 0

            pipeline = (
                ExtractionPipeline(
                    active_llm,
                    extraction_cache=ext_cache,
                    canonical_resolver=resolver,
                    use_canonical_claims=True,
                )
                if active_llm is not None
                else None
            )

            for item in approved_items:
                fpath: Path = item["resolved_file"]
                ident = build_document_identity(fpath)
                dup = classify_document_against_existing(ident, existing_docs)
                raw = reader.read(fpath)
                cleaned = cleaner.clean_document(raw, remove_repeated_margins=True, normalize_ocr_artifacts=True)
                chunks = chunker.chunk_document(cleaned)[:batch_size]
                emb_chunks = cached_embedder.embed_chunks(chunks) if chunks else []

                doc_ents = []
                doc_rels = []
                doc_claims = []
                doc_evs = []
                for ec in emb_chunks:
                    total_chunks += 1
                    total_chars += len(ec.chunk.text)
                    total_emb_floats += len(ec.embedding)
                    cand_node_ids.append(ec.chunk.chunk_id)
                    cand_rels.append((ident.document_id, "CONTAINS", ec.chunk.chunk_id))
                    if pipeline is not None:
                        cache_id = pipeline._build_cache_identity(ec.chunk)
                        hit = ext_cache.get(cache_id)
                        if hit is not None:
                            cached_ext_hits += 1
                            extracted = pipeline.extract_from_chunk(ec.chunk, jurisdiction=ident.jurisdiction)
                            doc_ents.extend(extracted["entities"])
                            doc_rels.extend(extracted["relationships"])
                            doc_claims.extend(extracted["claims"])
                            doc_evs.extend(extracted["evidence"])

                cand_node_ids.append(ident.document_id)
                cand_node_ids.extend(e.entity_id for e in doc_ents)
                cand_node_ids.extend(c.claim_id for c in doc_claims)
                cand_node_ids.extend(ev.evidence_id for ev in doc_evs)
                preview_docs.append(
                    {
                        "document_id": ident.document_id,
                        "original_document_id": item.get("original_document_id"),
                        "file": fpath.name,
                        "duplicate_check": dup.to_dict(),
                        "chunk_count": len(emb_chunks),
                        "cached_extractions_available": cached_ext_hits,
                        "proposed_entities": len({e.entity_id for e in doc_ents}),
                        "proposed_relationships": len(doc_rels),
                        "proposed_claims": len({c.claim_id for c in doc_claims}),
                        "proposed_evidence": len(doc_evs),
                        "llm_available_for_uncached_chunks": llm_ok,
                    }
                )

            cap_decision = cap_guard.evaluate_batch_capacity(
                usage=usage,
                candidate_node_ids=cand_node_ids,
                candidate_relationships=cand_rels,
                batch_chunks_count=max(total_chunks, 0),
                batch_text_chars=total_chars,
                batch_embedding_floats=total_emb_floats,
                connection=conn,
            )
            preview_payload = {
                "mode": "preview",
                "generated_at": _utc_now(),
                "approved_documents_count": len(approved_items),
                "llm_provider_available": llm_ok,
                "llm_status": llm_status_note,
                "embedding_cache_hits": cached_embedder.cache_hits,
                "embedding_cache_misses": cached_embedder.cache_misses,
                "documents": preview_docs,
                "capacity_check": cap_decision.to_dict(),
                "writes_executed": False,
            }
            _atomic_write_json(dataset_root / "10_manifests" / "approved_batch_preview.json", preview_payload)
            return preview_payload

        if mode != "execute":
            raise ValueError(f"Unsupported mode: {mode!r}")

        # Execution Safety Gates (Part C7)
        if not dry_run:
            if not approve_batch:
                raise PermissionError(
                    "Live batch execution blocked: --approve-batch confirmation is required."
                )
            if not expected_database or not expected_database.strip():
                raise ValueError("--expected-database must be provided explicitly for write verification.")
            assert conn is not None
            if conn.database != expected_database.strip():
                raise ValueError(
                    f"Target database mismatch: connected to {conn.database!r}, expected {expected_database!r}."
                )

        if not approved_items:
            return {"mode": "execute", "dry_run": dry_run, "writes_executed": False, "message": "No human-approved ready documents in 09_oracle_ready/."}

        assert conn is not None
        repo = KnowledgeGraphRepository(conn)
        pipeline = ExtractionPipeline(
            active_llm,  # type: ignore[arg-type]
            extraction_cache=ext_cache,
            canonical_resolver=resolver,
            use_canonical_claims=True,
        )

        results: list[dict[str, Any]] = []
        existing_docs = fetch_existing_documents(conn)

        for item in approved_items:
            fpath = item["resolved_file"]
            ident = build_document_identity(fpath)
            cp = cp_store.load(ident.document_id)
            cp["source_path"] = str(fpath)

            # Reconcile prior partial persistence before resuming
            if cp.get("status") == "persistence_pending":
                cp = reconcile_interrupted_checkpoint(doc_id=ident.document_id, checkpoint=cp, connection=conn)
                cp_store.save(ident.document_id, cp)
                if cp.get("status") == "verified" and not retry_failed:
                    results.append({"document_id": ident.document_id, "status": "reconciled_verified"})
                    continue

            if cp.get("status") == "verified" and not retry_failed:
                results.append({"document_id": ident.document_id, "status": "skipped_verified"})
                continue

            dup = classify_document_against_existing(ident, existing_docs)
            if dup.should_skip_reingestion and not retry_failed:
                cp["status"] = "verified"
                cp_store.save(ident.document_id, cp)
                results.append({"document_id": ident.document_id, "status": "skipped_exact_duplicate", "duplicate": dup.to_dict()})
                continue

            raw = reader.read(fpath)
            cleaned = cleaner.clean_document(raw, remove_repeated_margins=True, normalize_ocr_artifacts=True)
            chunks = chunker.chunk_document(cleaned)
            cp["status"] = "parsed"
            cp_store.save(ident.document_id, cp)

            # Process in bounded batch_size slices
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                chunk_states = cp.setdefault("chunks", {})
                pending_chunks = [
                    c
                    for c in batch_chunks
                    if (
                        chunk_states.get(c.chunk_id, {}).get("status") != "verified"
                        and (retry_failed or chunk_states.get(c.chunk_id, {}).get("status") != "failed")
                    )
                ]
                if not pending_chunks:
                    continue

                # Check embedding cache & embed
                emb_chunks = cached_embedder.embed_chunks(pending_chunks)
                for ec in emb_chunks:
                    chunk_states[ec.chunk.chunk_id] = {"status": "embedded", "page": ec.chunk.page_number}
                cp_store.save(ident.document_id, cp)

                # Extraction with cache + bounded retries
                all_entities = []
                all_relationships = []
                all_claims = []
                all_evidence = []
                blocked_provider = False
                failed_any = False

                for ec in emb_chunks:
                    cid = ec.chunk.chunk_id
                    cache_hit_available = ext_cache.get(pipeline._build_cache_identity(ec.chunk)) is not None
                    if not cache_hit_available and not llm_ok:
                        chunk_states[cid] = {"status": "blocked_provider_unavailable", "error": llm_status_note}
                        blocked_provider = True
                        continue

                    chunk_states[cid] = {"status": "extraction_pending"}
                    cp_store.save(ident.document_id, cp)

                    last_err: str | None = None
                    for attempt in range(max_retries + 1):
                        try:
                            ext = pipeline.extract_from_chunk(
                                ec.chunk,
                                raise_on_error=True,
                                jurisdiction=ident.jurisdiction,
                            )
                            gate = pipeline.last_quality_gate_decision
                            chunk_states[cid] = {"status": "extracted"}
                            if gate is not None and not gate.safe_for_persistence:
                                chunk_states[cid] = {
                                    "status": "validation_required",
                                    "gate_status": gate.status.value,
                                }
                                cp.setdefault("failures", []).append({"chunk_id": cid, "reason": "quality_gate_review_required"})
                                failed_any = True
                                break
                            chunk_states[cid] = {"status": "validated"}
                            all_entities.extend(ext["entities"])
                            all_relationships.extend(ext["relationships"])
                            all_claims.extend(ext["claims"])
                            all_evidence.extend(ext["evidence"])
                            last_err = None
                            break
                        except LLMProviderError as exc:
                            last_err = f"{exc.category}:{exc}"
                            if attempt < max_retries:
                                time.sleep(0.1 * (2**attempt))
                        except Exception as exc:
                            last_err = f"{type(exc).__name__}:{exc}"
                            break

                    if last_err is not None:
                        chunk_states[cid] = {"status": "failed", "error": last_err}
                        cp.setdefault("failures", []).append({"chunk_id": cid, "reason": last_err})
                        failed_any = True

                if blocked_provider:
                    cp["status"] = "blocked_provider_unavailable"
                    cp_store.save(ident.document_id, cp)
                    results.append({"document_id": ident.document_id, "status": "blocked_provider_unavailable", "reason": llm_status_note})
                    break

                if failed_any and not all_entities and not all_claims:
                    cp["status"] = "failed"
                    cp_store.save(ident.document_id, cp)
                    results.append({"document_id": ident.document_id, "status": "failed"})
                    continue

                # Capacity check under cross-process lock before commit
                with acquire_ingestion_lock(dataset_root / "14_ingestion_checkpoints" / "ingestion.lock"):
                    usage = cap_guard.inspect_current_usage(conn)
                    cand_node_ids = (
                        [ident.document_id]
                        + [ec.chunk.chunk_id for ec in emb_chunks if chunk_states.get(ec.chunk.chunk_id, {}).get("status") == "validated"]
                        + [e.entity_id for e in all_entities]
                        + [c.claim_id for c in all_claims]
                        + [ev.evidence_id for ev in all_evidence]
                    )
                    cand_rels = (
                        [(ident.document_id, "CONTAINS", ec.chunk.chunk_id) for ec in emb_chunks if chunk_states.get(ec.chunk.chunk_id, {}).get("status") == "validated"]
                        + [(e.source_chunk_id, "MENTIONS", e.entity_id) for e in all_entities]
                        + [(r.source_entity_id, r.relationship_type, r.target_entity_id) for r in all_relationships]
                        + [(ev.claim_id, "SUPPORTED_BY", ev.evidence_id) for ev in all_evidence]
                        + [(ev.evidence_id, "DERIVED_FROM", ev.chunk_id) for ev in all_evidence]
                        + [(c.claim_id, "ABOUT", c.subject_entity_id) for c in all_claims]
                    )
                    cap_decision = cap_guard.evaluate_batch_capacity(
                        usage=usage,
                        candidate_node_ids=cand_node_ids,
                        candidate_relationships=cand_rels,
                        batch_chunks_count=len(emb_chunks),
                        batch_text_chars=sum(len(ec.chunk.text) for ec in emb_chunks),
                        batch_embedding_floats=sum(len(ec.embedding) for ec in emb_chunks),
                        connection=conn,
                    )
                    if not cap_decision.safe_to_proceed:
                        cp["status"] = "blocked_capacity"
                        for ec in emb_chunks:
                            if chunk_states.get(ec.chunk.chunk_id, {}).get("status") == "validated":
                                chunk_states[ec.chunk.chunk_id]["status"] = "blocked_capacity"
                        cp_store.save(ident.document_id, cp)
                        results.append({"document_id": ident.document_id, "status": "blocked_capacity", "capacity": cap_decision.to_dict()})
                        break

                    if dry_run:
                        results.append({"document_id": ident.document_id, "status": "dry_run_ready", "capacity": cap_decision.to_dict()})
                        continue

                    validated_cids = {ec.chunk.chunk_id for ec in emb_chunks if chunk_states.get(ec.chunk.chunk_id, {}).get("status") == "validated"}
                    for cid in validated_cids:
                        chunk_states[cid]["status"] = "persistence_pending"
                    cp["status"] = "persistence_pending"
                    cp_store.save(ident.document_id, cp)

                    repo.upsert_document(
                        node_id=ident.document_id,
                        title=ident.title,
                        source=ident.source_path,
                        document_type="pdf",
                        publication_date=None,
                        content_sha256=ident.content_sha256,
                        original_document_id=ident.original_document_id,
                        original_document_hash=ident.original_document_hash,
                        edition_or_version=ident.document_version,
                        jurisdiction=ident.jurisdiction,
                    )
                    valid_ecs = [ec for ec in emb_chunks if ec.chunk.chunk_id in validated_cids]
                    repo.batch_upsert_chunks(
                        [
                            {
                                "id": ec.chunk.chunk_id,
                                "text": ec.chunk.text,
                                "page": ec.chunk.page_number,
                                "chunk_index": ec.chunk.chunk_index,
                                "source_path": ec.chunk.source_path,
                                "document_id": ec.chunk.document_id,
                                "embedding": list(ec.embedding),
                            }
                            for ec in valid_ecs
                        ]
                    )
                    repo.batch_link_document_chunks(
                        [{"document_id": ec.chunk.document_id, "chunk_id": ec.chunk.chunk_id} for ec in valid_ecs]
                    )
                    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
                    for e in all_entities:
                        by_label[e.label].append(
                            {
                                "id": e.entity_id,
                                "name": e.name,
                                "entity_type": e.entity_type,
                                "description": e.description,
                                "source_chunk_id": e.source_chunk_id,
                            }
                        )
                    for lbl, ents in by_label.items():
                        repo.batch_upsert_entities(lbl, ents)
                    by_rel: dict[str, list[dict[str, str]]] = defaultdict(list)
                    for r in all_relationships:
                        by_rel[r.relationship_type].append(
                            {
                                "source_id": r.source_entity_id,
                                "target_id": r.target_entity_id,
                                "description": r.description,
                                "source_chunk_id": r.source_chunk_id,
                            }
                        )
                    for rtype, rlist in by_rel.items():
                        repo.batch_link_relationships(rtype, rlist)
                    repo.batch_upsert_claims(
                        [
                            {
                                "id": c.claim_id,
                                "statement": c.statement,
                                "subject_entity_id": c.subject_entity_id,
                                "source_chunk_id": c.source_chunk_id,
                                "confidence": c.confidence,
                            }
                            for c in all_claims
                        ]
                    )
                    repo.batch_upsert_evidence(
                        [
                            {
                                "id": ev.evidence_id,
                                "claim_id": ev.claim_id,
                                "chunk_id": ev.chunk_id,
                                "text": ev.text,
                                "supports": ev.supports,
                            }
                            for ev in all_evidence
                        ]
                    )
                    repo.batch_link_relationships(
                        "SUPPORTED_BY",
                        [{"source_id": ev.claim_id, "target_id": ev.evidence_id, "description": "Supports claim", "source_chunk_id": ev.chunk_id} for ev in all_evidence],
                    )
                    repo.batch_link_relationships(
                        "DERIVED_FROM",
                        [{"source_id": ev.evidence_id, "target_id": ev.chunk_id, "description": "Derived from chunk", "source_chunk_id": ev.chunk_id} for ev in all_evidence],
                    )
                    repo.batch_link_relationships(
                        "ABOUT",
                        [{"source_id": c.claim_id, "target_id": c.subject_entity_id, "description": "Claim is about entity", "source_chunk_id": c.source_chunk_id} for c in all_claims],
                    )
                    repo.batch_link_relationships(
                        "MENTIONS",
                        [{"source_id": e.source_chunk_id, "target_id": e.entity_id, "description": "Entity found in chunk", "source_chunk_id": e.source_chunk_id} for e in all_entities],
                    )

                    for cid in validated_cids:
                        chunk_states[cid]["status"] = "persisted"
                    cp["status"] = "persisted"
                    cp_store.save(ident.document_id, cp)

                    # Read-back verification
                    cp = reconcile_interrupted_checkpoint(doc_id=ident.document_id, checkpoint=cp, connection=conn)
                    cp_store.save(ident.document_id, cp)
                    results.append({"document_id": ident.document_id, "status": cp["status"], "persisted_chunks": len(validated_cids)})

        return {
            "mode": mode,
            "dry_run": dry_run,
            "approved_documents": len(approved_items),
            "results": results,
        }
    finally:
        if owns_conn and conn is not None:
            conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Resumable capacity-guarded ingestion runner for ORACLE-Dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--oracle-root", type=Path, default=DEFAULT_ORACLE_ROOT)
    parser.add_argument(
        "--mode",
        choices=("status", "check-capacity", "preview", "execute", "reconcile", "reconstruct"),
        default="status",
    )
    parser.add_argument("--doc-id", action="append", default=None)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--approve-batch", action="store_true")
    parser.add_argument("--expected-database", type=str, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(raw_argv)

    if not _ensure_oracle_imports(args.oracle_root):
        return _delegate_to_oracle_venv(args.oracle_root, raw_argv)

    res = run_batch_ingestion(
        dataset_root=args.dataset_root,
        oracle_root=args.oracle_root,
        mode=args.mode,
        doc_ids=args.doc_id,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        dry_run=args.dry_run,
        approve_batch=args.approve_batch,
        expected_database=args.expected_database,
        retry_failed=args.retry_failed,
    )
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
