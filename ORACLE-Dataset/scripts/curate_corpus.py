"""Domain-Specific Conservative Corpus Curation (Part A6)."""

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
    atomic_write_text,
    ensure_workspace_structure,
    read_json_safe,
    utc_now_iso,
)

CURATION_COLUMNS: tuple[str, ...] = (
    "document_id",
    "original_filename",
    "page_number",
    "section_hint",
    "classification",
    "pilot_candidate",
    "matched_study_area_terms",
    "matched_domain_topics",
    "preserved_structural_signals",
    "reason",
    "text_length",
    "audit_flags",
    "classification_basis",
)

# Priority domain vocabularies mapped to Project Oracle specialist domains
_DOMAIN_PATTERNS: dict[str, re.Pattern[str]] = {
    "urban_flood_hazard": re.compile(
        r"\b(?:flood(?:ing|s)?|flash\s+flood|waterlog(?:ging|ged)|inundation|monsoon|cloudburst|storm\s+surge|tidal)\b",
        re.IGNORECASE,
    ),
    "drainage_and_canals": re.compile(
        r"\b(?:drainage|stormwater|storm[- ]water|canal|thodu|culvert|sluice|outfall|bund|embankment|desilt(?:ing)?|pumping)\b",
        re.IGNORECASE,
    ),
    "infrastructure_and_facilities": re.compile(
        r"\b(?:infrastructure|bridge|road|underpass|hospital|substation|school|shelter|critical\s+facility|water\s+supply|sewerage)\b",
        re.IGNORECASE,
    ),
    "budgets_and_finance": re.compile(
        r"\b(?:budget|allocation|expenditure|outlay|sdrf|ndrf|ndmf|crore|lakh|inr|rs\.?|relief\s+norm|financial\s+year|funding)\b",
        re.IGNORECASE,
    ),
    "legislation_and_governance": re.compile(
        r"\b(?:act,?\s*2005|ndma|sdma|ksdma|ddma|authority|section\s+\d+|gazette|building\s+rule|zoning|master\s+plan|regulation|amendment)\b",
        re.IGNORECASE,
    ),
    "mitigation_and_preparedness": re.compile(
        r"\b(?:mitigation|preparedness|early\s+warning|evacuation|deoc|sop|mock\s+drill|relief\s+camp|resilience|Breakthrough|IURWTS)\b",
        re.IGNORECASE,
    ),
    "engineering_standards": re.compile(
        r"\b(?:cpheeo|return\s+period|idf\s+curve|runoff|rational\s+method|hydraulic|gradient|freeboard|discharge|mannings)\b",
        re.IGNORECASE,
    ),
    "spatial_exposure": re.compile(
        r"\b(?:gis|hazard\s+map|ward|exposure|vulnerability|elevation|dem|catchment|watershed|low[- ]lying)\b",
        re.IGNORECASE,
    ),
}

_STUDY_AREA_RE = re.compile(
    r"\b(?:kochi|cochin|ernakulam|aluva|periyar|vembanad|perandoor|mullassery|edappally|thevara|"
    r"chilavannoor|kakkanad|fort\s+kochi|mattancherry|kerala|csml|kmrl)\b",
    re.IGNORECASE,
)
_BROADER_APPLICABILITY_RE = re.compile(
    r"\b(?:india|national|central\s+government|state\s+government|urban\s+local\s+bod(?:y|ies)|ulb|municipality|municipal\s+corporation|district)\b",
    re.IGNORECASE,
)

# Structural clauses that must NOT be discarded solely for lacking flood keywords
_STRUCTURAL_PRESERVE_RE: dict[str, re.Pattern[str]] = {
    "definitions": re.compile(r"\b(?:definitions?|shall\s+mean|means\s+and\s+includes|defined\s+under|interpretation)\b", re.IGNORECASE),
    "cross_references": re.compile(r"\b(?:under\s+section|read\s+with|referred\s+to\s+in|annexure|schedule\s+[IVX0-9]+|clause\s+\d+)\b", re.IGNORECASE),
    "legal_exceptions": re.compile(r"\b(?:notwithstanding|provided\s+that|subject\s+to|except|exempt(?:ed|ion)?|saving\s+clause)\b", re.IGNORECASE),
    "engineering_conditions": re.compile(r"\b(?:applicable\s+where|subject\s+to\s+condition|minimum\s+requirement|factor\s+of\s+safety|design\s+life)\b", re.IGNORECASE),
    "financial_units_or_periods": re.compile(r"\b(?:fy\s*\d{4}|per\s+annum|revising\s+norm|percent|%|rs\.?|inr|crore|lakh)\b", re.IGNORECASE),
    "amendments": re.compile(r"\b(?:amended|amendment|substituted|inserted|omitted|repealed|superseded)\b", re.IGNORECASE),
}

_BOILERPLATE_ONLY_RE = re.compile(
    r"^(?:this\s+page\s+is\s+intentionally\s+left\s+blank|table\s+of\s+contents?|contents?|index|cover\s+page)\b",
    re.IGNORECASE,
)


def classify_page_curation(
    *,
    doc_meta: Mapping[str, Any],
    page_audit: Mapping[str, Any],
    page_text: str,
) -> dict[str, Any]:
    """
    Classify one PDF page conservatively into:
    Essential | Supporting | Out of scope | Duplicate | Requires review.
    """
    page_num = int(page_audit["page_number"])
    dup_of = str(page_audit.get("duplicate_of_page") or "").strip()
    flags = set(str(page_audit.get("flags") or "").split(","))
    jurisdiction = str(doc_meta.get("geographic_jurisdiction") or "unknown").lower()

    if dup_of:
        return {
            "classification": "Duplicate",
            "pilot_candidate": False,
            "matched_study_area_terms": (),
            "matched_domain_topics": (),
            "preserved_structural_signals": (),
            "reason": f"Exact normalized text duplicate of page {dup_of} in {doc_meta['document_id']}.",
        }

    if not page_text.strip():
        if "B" in flags or "D" in flags or "E" in flags:
            return {
                "classification": "Requires review",
                "pilot_candidate": False,
                "matched_study_area_terms": (),
                "matched_domain_topics": (),
                "preserved_structural_signals": ("non_text_page_requires_ocr_or_visual",),
                "reason": "No native text on page, but OCR/visual/spatial content detected; do not discard automatically.",
            }
        return {
            "classification": "Out of scope",
            "pilot_candidate": False,
            "matched_study_area_terms": (),
            "matched_domain_topics": (),
            "preserved_structural_signals": (),
            "reason": "Empty page with zero extractable text and zero image/spatial flags.",
        }

    study_terms = tuple(sorted({m.group(0).lower() for m in _STUDY_AREA_RE.finditer(page_text)}))
    broader_terms = tuple(sorted({m.group(0).lower() for m in _BROADER_APPLICABILITY_RE.finditer(page_text)}))
    domain_topics = tuple(sorted(name for name, pat in _DOMAIN_PATTERNS.items() if pat.search(page_text)))
    structural = tuple(sorted(name for name, pat in _STRUCTURAL_PRESERVE_RE.items() if pat.search(page_text)))

    if _BOILERPLATE_ONLY_RE.match(page_text.strip()) and len(page_text.strip()) < 160 and not domain_topics and not structural:
        return {
            "classification": "Out of scope",
            "pilot_candidate": False,
            "matched_study_area_terms": study_terms,
            "matched_domain_topics": (),
            "preserved_structural_signals": (),
            "reason": "Short structural front-matter/blank notice (<160 chars) with zero domain or legal clauses.",
        }

    foreign_us_marker = bool(
        re.search(r"\b(?:united\s+states|noaa|fema|u\.s\.|houston|texas|oklahoma)\b", page_text, re.IGNORECASE)
    )
    in_kerala_kochi_doc = any(tok in jurisdiction for tok in ("kochi", "ernakulam", "kerala", "india"))

    if study_terms and domain_topics:
        classification = "Essential"
        reason = f"Matches Kochi/Ernakulam/Kerala study area ({', '.join(study_terms[:4])}) and domain topics ({', '.join(domain_topics[:4])})."
        pilot = True
    elif len(domain_topics) >= 2 and (in_kerala_kochi_doc or broader_terms or not foreign_us_marker):
        classification = "Essential"
        reason = f"High multi-topic domain relevance ({', '.join(domain_topics[:4])}) with national/Kerala/local applicability."
        pilot = True
    elif structural or domain_topics or broader_terms:
        if foreign_us_marker and not in_kerala_kochi_doc and not study_terms:
            classification = "Requires review"
            reason = (
                "Domain-relevant general/external guidance (contains non-Indian/US agency references); "
                "requires reviewer separation before municipal ingestion."
            )
            pilot = False
        elif structural and not domain_topics:
            classification = "Requires review"
            reason = (
                f"Lacks direct flood keywords, but contains structural clauses ({', '.join(structural)}) "
                "that may hold governing definitions, exceptions, financial qualifiers, or cross-references."
            )
            pilot = False
        else:
            classification = "Supporting"
            reason = (
                f"Supporting context (topics={', '.join(domain_topics) or 'institutional'}, "
                f"structural={', '.join(structural) or 'none'})."
            )
            pilot = bool(domain_topics)
    elif "B" in flags or "C" in flags or "D" in flags or "E" in flags or "F" in flags:
        classification = "Requires review"
        reason = "Requires OCR, table extraction, visual, or manual inspection before relevance can be ruled out."
        pilot = False
    else:
        classification = "Requires review"
        reason = "No direct domain or structural trigger; conservative policy routes non-boilerplate pages for human review."
        pilot = False

    return {
        "classification": classification,
        "pilot_candidate": pilot,
        "matched_study_area_terms": study_terms,
        "matched_domain_topics": domain_topics,
        "preserved_structural_signals": structural,
        "reason": reason,
    }


def curate_corpus(
    root: Path | str | None = None,
    *,
    doc_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate reviewable section/page inclusion & exclusion manifests without touching raw files."""
    paths = ensure_workspace_structure(root)
    audit_path = paths.audit / "document_audit.json"
    if not audit_path.is_file():
        audit_data = run_document_audit(paths.root, doc_ids=doc_ids)
    else:
        audit_data = read_json_safe(audit_path) or run_document_audit(paths.root, doc_ids=doc_ids)

    manifest_json = read_json_safe(paths.manifests / "document_manifest.json") or {}
    docs_by_id = {
        str(d["document_id"]): d for d in (manifest_json.get("documents") or []) if d.get("document_id")
    }
    wanted = set(doc_ids) if doc_ids else None

    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    for p in audit_data.get("pages") or []:
        did = str(p["document_id"])
        if wanted is not None and did not in wanted:
            continue
        pages_by_doc.setdefault(did, []).append(p)

    rows: list[dict[str, Any]] = []
    counts_by_class: dict[str, int] = {
        "Essential": 0,
        "Supporting": 0,
        "Out of scope": 0,
        "Duplicate": 0,
        "Requires review": 0,
    }

    for doc_id, page_list in sorted(pages_by_doc.items()):
        doc_meta = docs_by_id.get(doc_id)
        if not doc_meta:
            continue
        pdf_path = paths.root / str(doc_meta["relative_path"])
        page_texts: dict[int, str] = {}
        if pymupdf is not None and pdf_path.is_file():
            with pymupdf.open(pdf_path) as pdf:
                for idx, page in enumerate(pdf):
                    page_texts[idx + 1] = str(page.get_text("text") or "").strip()

        for p_audit in sorted(page_list, key=lambda r: int(r["page_number"])):
            p_num = int(p_audit["page_number"])
            p_text = page_texts.get(p_num, str(p_audit.get("text_preview") or ""))
            first_line = next((ln.strip()[:80] for ln in p_text.splitlines() if ln.strip()), "")
            decision = classify_page_curation(doc_meta=doc_meta, page_audit=p_audit, page_text=p_text)
            cls_name = decision["classification"]
            counts_by_class[cls_name] = counts_by_class.get(cls_name, 0) + 1
            rows.append(
                {
                    "document_id": doc_id,
                    "original_filename": doc_meta.get("original_filename", pdf_path.name),
                    "page_number": p_num,
                    "section_hint": first_line,
                    "classification": cls_name,
                    "pilot_candidate": decision["pilot_candidate"],
                    "matched_study_area_terms": "|".join(decision["matched_study_area_terms"]),
                    "matched_domain_topics": "|".join(decision["matched_domain_topics"]),
                    "preserved_structural_signals": "|".join(decision["preserved_structural_signals"]),
                    "reason": decision["reason"],
                    "text_length": int(p_audit.get("extracted_text_length") or 0),
                    "audit_flags": p_audit.get("flags", ""),
                    "classification_basis": "conservative_deterministic_proposal_requires_review",
                }
            )

    atomic_write_csv(paths.manifests / "curation_manifest.csv", rows, CURATION_COLUMNS)
    payload = {
        "schema_version": "oracle-curation-manifest-1.0",
        "generated_at": utc_now_iso(),
        "study_area": "Kochi / Ernakulam (with Kerala State and National legal/engineering applicability)",
        "planning_targets": {
            "pilot_reviewed_pages_target": "50-100 pages",
            "provisional_curated_corpus_target": "580-855 pages (provisional only; not a hard relevance cap)",
        },
        "total_pages_classified": len(rows),
        "counts_by_classification": counts_by_class,
        "pilot_candidate_pages": sum(1 for r in rows if r["pilot_candidate"]),
        "entries": rows,
    }
    atomic_write_json(paths.manifests / "curation_manifest.json", payload)

    excluded = [r for r in rows if r["classification"] in ("Out of scope", "Duplicate")]
    md = [
        "# Corpus Curation Review Manifest",
        "",
        f"- **Generated:** {payload['generated_at']}",
        f"- **Study Area:** {payload['study_area']}",
        f"- **Counts:** {counts_by_class}",
        f"- **Pilot Candidates (Deterministic):** {payload['pilot_candidate_pages']} page(s)",
        "",
        "## Excluded Pages & Recorded Reasons",
        "",
    ]
    if excluded:
        for ex in excluded:
            md.append(
                f"- `{ex['document_id']}` p.{ex['page_number']} ({ex['classification']}): {ex['reason']}"
            )
    else:
        md.append("- None excluded automatically.")
    atomic_write_text(paths.prepared_documents / "curation_review.md", "\n".join(md) + "\n")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Curate relevant document pages conservatively.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--doc-id", action="append", default=None, help="Specific DOC-ID(s) to curate.")
    args = parser.parse_args(argv)
    res = curate_corpus(args.root, doc_ids=args.doc_id)
    print(f"Curated {res['total_pages_classified']} page(s): {res['counts_by_classification']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
