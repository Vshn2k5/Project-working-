"""Foundational Authoritative Corpus Acquisition Catalog and Public Fetcher (Part A4)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import ssl
from typing import Any, Sequence
import urllib.error
import urllib.request

from scripts.common import (
    atomic_write_csv,
    atomic_write_json,
    ensure_workspace_structure,
    read_csv_rows,
    sha256_file,
    utc_now_iso,
)

CATALOG_COLUMNS: tuple[str, ...] = (
    "catalog_id",
    "item_number",
    "title",
    "document_category",
    "publisher",
    "source_authority",
    "geographic_jurisdiction",
    "language",
    "publication_date",
    "document_version",
    "official_source_page",
    "candidate_pdf_urls",
    "resolved_pdf_url",
    "acquisition_method",
    "authenticity_status",
    "acquisition_status",
    "local_relative_path",
    "downloaded_sha256",
    "http_status",
    "notes_and_requirements",
    "last_checked_at",
)


@dataclass(frozen=True, slots=True)
class CatalogSeedEntry:
    catalog_id: str
    item_number: int
    title: str
    document_category: str
    publisher: str
    source_authority: str
    geographic_jurisdiction: str
    language: str
    publication_date: str
    document_version: str
    official_source_page: str
    candidate_pdf_urls: str
    local_relative_path: str
    notes_and_requirements: str


# Authoritative 20-item catalog defined in Part A4. Unknown URLs remain empty; only verified official portals are listed.
DEFAULT_CATALOG_SEEDS: tuple[CatalogSeedEntry, ...] = (
    CatalogSeedEntry(
        catalog_id="CAT-001",
        item_number=1,
        title="The Disaster Management Act, 2005 (and applicable amendments)",
        document_category="legislation",
        publisher="Legislative Department, Ministry of Law and Justice / MHA",
        source_authority="Government of India (Statutory)",
        geographic_jurisdiction="India (National, applies to Kerala and Ernakulam)",
        language="en",
        publication_date="2005",
        document_version="Act No. 53 of 2005",
        official_source_page="https://www.indiacode.nic.in/handle/123456789/2045",
        candidate_pdf_urls="https://www.indiacode.nic.in/bitstream/123456789/2045/1/AA2005-53.pdf|https://ndma.gov.in/sites/default/files/PDF/DM_act2005.pdf",
        local_relative_path="01_raw/legislation/disaster_management_act_2005.pdf",
        notes_and_requirements="Verify India Code bitstream or MHA/NDMA official Act PDF and 2024/2025 Amendment Act if enacted.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-002",
        item_number=2,
        title="National Disaster Management Guidelines: Management of Urban Flooding",
        document_category="national_plans",
        publisher="National Disaster Management Authority (NDMA)",
        source_authority="Government of India",
        geographic_jurisdiction="India (National Urban)",
        language="en",
        publication_date="2010",
        document_version="2010 Guideline Edition",
        official_source_page="https://ndma.gov.in/Governance/Guidelines",
        candidate_pdf_urls="https://nidm.gov.in/PDF/guidelines/Management_of_Urban_Flooding.pdf|https://ndma.gov.in/sites/default/files/PDF/Guidelines/urban_flooding.pdf",
        local_relative_path="01_raw/national_plans/ndma_urban_flooding_guidelines_2010.pdf",
        notes_and_requirements="Core national urban flood framework distinguishing urban stormwater runoff from riverine flooding.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-003",
        item_number=3,
        title="National Disaster Management Plan (NDMP)",
        document_category="national_plans",
        publisher="National Disaster Management Authority (NDMA)",
        source_authority="Government of India",
        geographic_jurisdiction="India (National)",
        language="en",
        publication_date="2019",
        document_version="Revised 2019 Edition",
        official_source_page="https://ndma.gov.in/Governance/NDMP",
        candidate_pdf_urls="https://ndma.gov.in/sites/default/files/PDF/ndmp-2019.pdf",
        local_relative_path="01_raw/national_plans/ndmp_2019.pdf",
        notes_and_requirements="Defines national multi-hazard responsibilities, Sendai alignment, and state/ULB mandates.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-004",
        item_number=4,
        title="Kerala State Disaster Management Plan (SDMP) Main Report",
        document_category="state_plans",
        publisher="Kerala State Disaster Management Authority (KSDMA)",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kerala State",
        language="en",
        publication_date="2016",
        document_version="2016 Approved Edition (NDMA Repository)",
        official_source_page="https://ndma.gov.in/nationalstate-dm-plan",
        candidate_pdf_urls="https://ndma.gov.in/sites/default/files/PDF/SDMP/Kerala%20State%20Disaster%20Management%20Plan%202016.pdf",
        local_relative_path="01_raw/state_plans/kerala_sdmp_2016.pdf",
        notes_and_requirements="Hosted directly on NDMA official national/state plans portal; check sdma.kerala.gov.in for any newer revisions.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-005",
        item_number=5,
        title="Kerala State Disaster Management Plan Annexures (approx. 580 pages)",
        document_category="state_plans",
        publisher="Kerala State Disaster Management Authority (KSDMA)",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kerala State",
        language="en",
        publication_date="unknown",
        document_version="unknown",
        official_source_page="https://sdma.kerala.gov.in/state-disaster-management-plan/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2020/07/Annexures.pdf",
        local_relative_path="01_raw/state_plans/kerala_sdmp_annexures.pdf",
        notes_and_requirements="Large multi-hundred-page volume requiring page-level audit, curation, and chapter/batch splitting.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-006",
        item_number=6,
        title="Kerala Orange Book of Disaster Management (Monsoon Preparedness Volumes)",
        document_category="state_plans",
        publisher="Kerala State Disaster Management Authority (KSDMA)",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kerala State (including Ernakulam DEOC/IRS)",
        language="en",
        publication_date="2026",
        document_version="2026 SEC Edits Edition",
        official_source_page="https://sdma.kerala.gov.in/guidelines/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2026/06/Orange-Book-of-Disaster-Management-2026_WithSECEdits-2026.pdf|https://sdma.kerala.gov.in/wp-content/uploads/2025/08/Orange-Book-of-Disaster-Management-2025.pdf",
        local_relative_path="01_raw/state_plans/kerala_orange_book_2026.pdf",
        notes_and_requirements="Official KSDMA annual monsoon SOP and communication/IRS directory.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-007",
        item_number=7,
        title="KSDMA Malayalam Disaster Preparedness Documents and Advisory Booklets",
        document_category="state_plans",
        publisher="Kerala State Disaster Management Authority (KSDMA)",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kerala State",
        language="ml",
        publication_date="2023",
        document_version="June 2023 Final",
        official_source_page="https://sdma.kerala.gov.in/guidelines/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2023/06/Guidline-Malayalam-Final-1.pdf",
        local_relative_path="01_raw/state_plans/kerala_preparedness_malayalam.pdf",
        notes_and_requirements="Malayalam Unicode / OCR evaluation corpus; if OCR/embedding accuracy is insufficient, prepare reviewed English companion PDFs.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-008",
        item_number=8,
        title="Ernakulam District Disaster Management Plan (DDMP)",
        document_category="district_plans",
        publisher="Ernakulam District Disaster Management Authority (DDMA)",
        source_authority="Government of Kerala / District Collectorate Ernakulam",
        geographic_jurisdiction="Ernakulam District (includes Kochi)",
        language="en",
        publication_date="unknown",
        document_version="Official NDMA Repository Edition",
        official_source_page="https://ndma.gov.in/nationalstate-dm-plan",
        candidate_pdf_urls="https://ndma.gov.in/sites/default/files/PDF/DDMP/Kerala/Ernakulam.pdf",
        local_relative_path="01_raw/district_plans/ernakulam_ddmp.pdf",
        notes_and_requirements="District Disaster Management Plan for Ernakulam hosted on official NDMA repository.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-009",
        item_number=9,
        title="Relevant Local Self-Government Disaster Management Plans (Kochi Corporation / ULBs)",
        document_category="local_plans",
        publisher="Kochi Municipal Corporation / KILA / KSDMA / LSGD",
        source_authority="Local Self Government Department, Kerala",
        geographic_jurisdiction="Kerala LSGDs / Kochi Municipal Corporation",
        language="en+ml",
        publication_date="2019",
        document_version="LSGDM Plan Report 2019",
        official_source_page="https://sdma.kerala.gov.in/local-self-government-dm-plans/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2020/10/LSGDM-Plan-Report-2019.pdf",
        local_relative_path="01_raw/local_plans/ksdma_lsgdm_plan_report_2019.pdf",
        notes_and_requirements="Official KSDMA LSGDM framework & report; acquire ward-level Kochi Corporation plan manually if published separately on LSGD.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-010",
        item_number=10,
        title="Government of Kerala Flood Memoranda (2018 Flood Relief Memorandum 1)",
        document_category="historical_floods",
        publisher="Revenue & Disaster Management Department, Government of Kerala",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kerala State",
        language="en",
        publication_date="2019",
        document_version="Floods 2018 Memorandum 1",
        official_source_page="https://sdma.kerala.gov.in/disaster-memoranda/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2019/08/Memorandum1-Floods-2018.pdf",
        local_relative_path="01_raw/historical_floods/kerala_floods_2018_memorandum_1.pdf",
        notes_and_requirements="Contains historical district-wise damage and relief estimates; verify figures manually during table preparation.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-011",
        item_number=11,
        title="Kerala Post-Disaster Needs Assessment (PDNA) August 2018 Floods and Landslides",
        document_category="historical_floods",
        publisher="Government of Kerala / UN / World Bank / EU",
        source_authority="Government of Kerala & International Partners",
        geographic_jurisdiction="Kerala State (including Ernakulam/Kochi)",
        language="en",
        publication_date="2018-10",
        document_version="Final Report",
        official_source_page="https://www.undp.org/publications/post-disaster-needs-assessment-kerala",
        candidate_pdf_urls="https://www.ilo.org/wcmsp5/groups/public/---asia/---ro-bangkok/---sro-new_delhi/documents/publication/wcms_670572.pdf",
        local_relative_path="01_raw/historical_floods/kerala_pdna_2018.pdf",
        notes_and_requirements="Public PDNA report assessing damages, losses, and recovery budgets across 13 sectors.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-012",
        item_number=12,
        title="Master Plan for Kochi Municipal Corporation Area (2040 / Draft / Notified Volumes)",
        document_category="master_plan",
        publisher="Department of Town and Country Planning / Kochi Municipal Corporation",
        source_authority="Local Self Government Department, Government of Kerala",
        geographic_jurisdiction="Kochi Municipal Corporation Area",
        language="en",
        publication_date="unknown",
        document_version="2040 Planning Horizon",
        official_source_page="https://lsgkerala.gov.in/en/lakeshow/363",
        candidate_pdf_urls="",
        local_relative_path="01_raw/master_plan/kochi_master_plan_2040.pdf",
        notes_and_requirements="Statutory land-use zoning, wetland/canal conservation zones, and development regulations.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-013",
        item_number=13,
        title="Kochi Municipal Corporation Budgets and Financial Statements",
        document_category="budgets",
        publisher="Kochi Municipal Corporation",
        source_authority="Kochi Municipal Corporation, Government of Kerala",
        geographic_jurisdiction="Kochi Municipal Corporation",
        language="en+ml",
        publication_date="unknown",
        document_version="unknown",
        official_source_page="https://kochicorporation.lsgkerala.gov.in/",
        candidate_pdf_urls="",
        local_relative_path="01_raw/budgets/kochi_municipal_budget.pdf",
        notes_and_requirements="Municipal budget tables require human review preserving currency (INR), financial year, and allocation vs expenditure.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-014",
        item_number=14,
        title="Municipal Drainage, Pumping, and Flood-Mitigation Project Records (AMRUT / CSML)",
        document_category="infrastructure",
        publisher="Kochi Municipal Corporation / CSML / KWA / Irrigation Dept",
        source_authority="Government of Kerala / Local Bodies",
        geographic_jurisdiction="Kochi / Ernakulam",
        language="en",
        publication_date="unknown",
        document_version="unknown",
        official_source_page="https://csml.co.in/",
        candidate_pdf_urls="",
        local_relative_path="01_raw/infrastructure/kochi_municipal_infrastructure_records.pdf",
        notes_and_requirements="Download only publicly disclosed DPR summaries / official project status tables.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-015",
        item_number=15,
        title="CPHEEO Manual on Storm Water Drainage Systems & MoHUA Urban Flooding SOP",
        document_category="engineering",
        publisher="CPHEEO / Ministry of Housing and Urban Affairs (MoHUA)",
        source_authority="Government of India",
        geographic_jurisdiction="India (National Engineering Standards)",
        language="en",
        publication_date="2019",
        document_version="2019 Manual / 2017 SOP",
        official_source_page="https://mohua.gov.in/publication/manual-on-storm-water-drainage-systems--2019.php",
        candidate_pdf_urls="https://www.mohua.gov.in/upload/uploadfiles/files/SOP%20Urban%20flooding_5%20May%202017.pdf",
        local_relative_path="01_raw/engineering/mohua_urban_flooding_sop_2017.pdf",
        notes_and_requirements="SOP PDF directly on mohua.gov.in; CPHEEO 2019 Manual Vol I/II published via MoHUA portal.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-016",
        item_number=16,
        title="SDRF and NDRF Constitution, Administration and Item-Wise Financial Relief Norms",
        document_category="budgets",
        publisher="Ministry of Home Affairs / KSDMA",
        source_authority="Government of India / Government of Kerala",
        geographic_jurisdiction="India (National & Kerala State Relief Funds)",
        language="en",
        publication_date="2018",
        document_version="2015-20 Norms",
        official_source_page="https://sdma.kerala.gov.in/sdrf-norms/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2018/12/SDRF-NDRF-Norms-2015-20.pdf",
        local_relative_path="01_raw/budgets/mha_sdrf_ndrf_norms.pdf",
        notes_and_requirements="Preserves financial norm ceilings, effective periods, and eligibility conditions; check GoI 2022-26 revised norms on same page.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-017",
        item_number=17,
        title="Operation Breakthrough Records (Kochi Urban Flood Mitigation Programme)",
        document_category="infrastructure",
        publisher="KSDMA / District Administration Ernakulam / Kochi Corporation",
        source_authority="Government of Kerala",
        geographic_jurisdiction="Kochi / Ernakulam",
        language="en",
        publication_date="unknown",
        document_version="Phase I-III",
        official_source_page="https://ernakulam.nic.in/",
        candidate_pdf_urls="",
        local_relative_path="01_raw/infrastructure/operation_breakthrough_records.pdf",
        notes_and_requirements="Covers Perandoor, Mullassery, Edappally canals and cross-drainage desilting/bottleneck works.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-018",
        item_number=18,
        title="Integrated Urban Regeneration and Water Transport System (IURWTS) Canal Project Records",
        document_category="infrastructure",
        publisher="Kochi Metro Rail Limited (KMRL) / Government of Kerala",
        source_authority="Government of Kerala / KMRL",
        geographic_jurisdiction="Kochi Canal Network (Edappally, Chilavannoor, Thevara-Perandoor, Market, Konthuruthy)",
        language="en",
        publication_date="unknown",
        document_version="unknown",
        official_source_page="https://kochimetro.org/iurwts/",
        candidate_pdf_urls="",
        local_relative_path="01_raw/infrastructure/kmrl_iurwts_canal_records.pdf",
        notes_and_requirements="Acquire official KMRL IURWTS EIA/project disclosures preserving canal identifiers and flood capacity specs.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-019",
        item_number=19,
        title="Applicable Municipal and Town Planning Legislation (Kerala Municipality Act 1994 / Town & Country Planning Act 2016)",
        document_category="legislation",
        publisher="Law Department, Government of Kerala",
        source_authority="Government of Kerala (Statutory)",
        geographic_jurisdiction="Kerala Municipal Areas (including Kochi)",
        language="en",
        publication_date="1994 / 2016",
        document_version="Amended Acts",
        official_source_page="https://www.indiacode.nic.in/",
        candidate_pdf_urls="",
        local_relative_path="01_raw/legislation/kerala_municipality_planning_acts.pdf",
        notes_and_requirements="Statutory drain maintenance, encroachment removal, and building-rule enforcement powers.",
    ),
    CatalogSeedEntry(
        catalog_id="CAT-020",
        item_number=20,
        title="KSDMA Flood Hazard Maps and Verified Kochi/Ernakulam GIS Vector/Raster Datasets",
        document_category="gis",
        publisher="Kerala State Disaster Management Authority (KSDMA) / Open GIS Portals",
        source_authority="Government of Kerala / Verified Spatial Agencies",
        geographic_jurisdiction="Ernakulam / Kochi Municipal Wards",
        language="en",
        publication_date="2022",
        document_version="Flood Probability Report 2022 + Ernakulam Maps",
        official_source_page="https://sdma.kerala.gov.in/hazard-maps/",
        candidate_pdf_urls="https://sdma.kerala.gov.in/wp-content/uploads/2022/06/Flood-Probability-Report-2022_Final.pdf",
        local_relative_path="01_raw/gis/ksdma_flood_probability_report_2022.pdf",
        notes_and_requirements="Methodology report downloaded here; verified Ernakulam geospatial vector/raster shapefile package (Ernakulam.zip) also published on hazard-maps portal and requires CRS/license validation.",
    ),
)


def _download_pdf_if_permitted(url: str, dest: Path, timeout_seconds: float = 25.0) -> tuple[bool, int | None, str]:
    """Download a public file strictly respecting HTTP status codes and PDF/text validation."""
    headers = {"User-Agent": "ProjectOracleDatasetPrep/1.0 (+research; non-bypass)"}
    req = urllib.request.Request(url, headers=headers, method="GET")
    ssl_ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            status_code = int(getattr(resp, "status", 200))
            content_type = str(resp.headers.get("Content-Type") or "").lower()
            data = resp.read(80 * 1024 * 1024)  # Cap single auto-download to 80 MiB
            if dest.suffix.lower() == ".pdf" and not (
                data.startswith(b"%PDF-") or "application/pdf" in content_type
            ):
                return False, status_code, f"non_pdf_response:{content_type or 'unknown'}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True, status_code, "downloaded"
    except urllib.error.HTTPError as exc:
        return False, int(exc.code), f"http_error_{exc.code}"
    except urllib.error.URLError as exc:
        return False, None, f"url_error:{type(exc.reason).__name__}"
    except Exception as exc:
        return False, None, f"error:{type(exc).__name__}"


def build_acquisition_catalog(
    root: Path | str | None = None,
    *,
    download_public: bool = False,
    catalog_ids: Sequence[str] | None = None,
    timeout_seconds: float = 25.0,
) -> list[dict[str, Any]]:
    """
    Create or update 10_manifests/source_acquisition_catalog.csv with all 20
    authoritative items, optionally downloading publicly verified direct URLs.
    """
    paths = ensure_workspace_structure(root)
    catalog_csv = paths.manifests / "source_acquisition_catalog.csv"
    existing_by_id = {
        str(r.get("catalog_id") or ""): r for r in read_csv_rows(catalog_csv) if r.get("catalog_id")
    }
    selected = {cid.strip().upper() for cid in catalog_ids} if catalog_ids else None
    now_iso = utc_now_iso()

    rows: list[dict[str, Any]] = []
    for seed in DEFAULT_CATALOG_SEEDS:
        prior = existing_by_id.get(seed.catalog_id, {})
        dest_path = paths.root / seed.local_relative_path
        resolved_url = (prior.get("resolved_pdf_url") or "").strip()
        http_status = (prior.get("http_status") or "").strip()
        acq_status = (prior.get("acquisition_status") or "pending_acquisition").strip()
        acq_method = (prior.get("acquisition_method") or "official_portal_manual_or_direct").strip()
        auth_status = (prior.get("authenticity_status") or "official_portal_listed").strip()
        dl_hash = (prior.get("downloaded_sha256") or "").strip()

        if dest_path.is_file():
            dl_hash = sha256_file(dest_path)
            acq_status = "downloaded_available"
            auth_status = "verified_official_download" if resolved_url else "local_file_present_verify_origin"

        should_try_download = (
            download_public
            and (selected is None or seed.catalog_id in selected)
            and not dest_path.is_file()
            and bool(seed.candidate_pdf_urls.strip())
        )
        if should_try_download:
            candidates = [u.strip() for u in seed.candidate_pdf_urls.split("|") if u.strip()]
            outcomes: list[str] = []
            for cand_url in candidates:
                ok, code, msg = _download_pdf_if_permitted(cand_url, dest_path, timeout_seconds=timeout_seconds)
                http_status = "" if code is None else str(code)
                if ok:
                    resolved_url = cand_url
                    dl_hash = sha256_file(dest_path)
                    acq_status = "downloaded_available"
                    acq_method = "automated_public_https_get"
                    auth_status = "verified_official_download"
                    break
                outcomes.append(f"{cand_url} -> {msg}")
            else:
                acq_status = "portal_check_or_manual_download_required"
                auth_status = "official_portal_unavailable_or_redirected"
                if outcomes:
                    http_status = http_status or outcomes[-1][:60]

        if not dest_path.is_file() and not seed.candidate_pdf_urls.strip():
            acq_status = "manual_portal_acquisition_required"

        row = asdict(seed)
        row.update(
            {
                "resolved_pdf_url": resolved_url,
                "acquisition_method": acq_method,
                "authenticity_status": auth_status,
                "acquisition_status": acq_status,
                "downloaded_sha256": dl_hash,
                "http_status": http_status,
                "last_checked_at": now_iso,
            }
        )
        rows.append(row)

    atomic_write_csv(catalog_csv, rows, CATALOG_COLUMNS)
    atomic_write_json(
        paths.manifests / "source_acquisition_catalog.json",
        {
            "schema_version": "oracle-acquisition-catalog-1.0",
            "generated_at": now_iso,
            "total_items": len(rows),
            "downloaded_count": sum(1 for r in rows if r["acquisition_status"] == "downloaded_available"),
            "items": rows,
        },
    )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or update Project Oracle's source acquisition catalog.")
    parser.add_argument("--root", type=Path, default=None, help="Override ORACLE-Dataset root.")
    parser.add_argument("--download", action="store_true", help="Attempt verified public HTTPS downloads for permitted direct URLs.")
    parser.add_argument("--catalog-id", action="append", default=None, help="Limit download checks to specific CAT-XXX items.")
    args = parser.parse_args(argv)
    rows = build_acquisition_catalog(
        args.root,
        download_public=args.download,
        catalog_ids=args.catalog_id,
    )
    downloaded = sum(1 for r in rows if r["acquisition_status"] == "downloaded_available")
    print(f"Acquisition catalog written ({len(rows)} items, {downloaded} locally available).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
