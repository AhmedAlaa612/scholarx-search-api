from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, time, timezone
from math import ceil
from typing import Optional

from helpers.countries import normalize_countries
from helpers.embeddings import get_jina_embedding
from models.requests import ManualOpportunityRequest
from stores import pg_store, qdrant_store
from models.responses import (
    ManualOpportunityResponse,
    OpportunityListResponse,
    OpportunityDetail,
    PaginationMeta,
)

logger = logging.getLogger(__name__)


async def list_opportunities(
    lang: str = "en",
    page: int = 1,
    per_page: int = 12,
    category: Optional[str] = None,
    subtype: Optional[str] = None,
    country: Optional[str] = None,
    fund_type: Optional[str] = None,
    target_segment: Optional[str] = None,
    is_remote: Optional[bool] = None,
    q: Optional[str] = None,
) -> OpportunityListResponse:
    """
    Paginated listing of all opportunities with optional filters
    and optional title search.
    """
    items, total = await pg_store.list_opportunities(
        lang=lang,
        page=page,
        per_page=per_page,
        category=category,
        subtype=subtype,
        country=country,
        fund_type=fund_type,
        target_segment=target_segment,
        is_remote=is_remote,
        q=q,
    )

    total_pages = ceil(total / per_page) if total > 0 else 0

    return OpportunityListResponse(
        opportunities=[
            OpportunityDetail(id=item["id"], data=item["data"])
            for item in items
        ],
        pagination=PaginationMeta(
            page=page,
            per_page=per_page,
            total=total,
            total_pages=total_pages,
        ),
    )


async def get_opportunity(
    opportunity_id: str,
    lang: str = "en",
) -> Optional[OpportunityDetail]:
    """
    Fetch a single opportunity by ID.
    """
    result = await pg_store.get_opportunity_by_id(opportunity_id, lang=lang)
    if result is None:
        return None

    return OpportunityDetail(id=result["id"], data=result["data"])


async def create_manual_opportunity(
    payload: ManualOpportunityRequest,
) -> ManualOpportunityResponse:
    opp_id = str(uuid.uuid4())
    countries = normalize_countries(payload.country) or []
    data_en = {
        "id": opp_id,
        "title": payload.title_en,
        "description": payload.description_en,
        "eligibility": payload.eligibility_en,
        "country": countries,
        "deadline": payload.deadline,
        "fund_type": payload.fund_type,
        "type": {"category": payload.category, "subtype": payload.subtype},
        "application_link": str(payload.application_link),
        "target_segment": payload.target_segment,
        "is_remote": payload.is_remote,
        "open_to_egyptians": payload.open_to_egyptians,
        "is_active": True,
    }
    data_ar = {
        "id": opp_id,
        "title": payload.title_ar,
        "description": payload.description_ar,
        "eligibility": payload.eligibility_ar,
        "country": countries,
        "deadline": payload.deadline,
        "fund_type": payload.fund_type,
        "type": {"category": payload.category, "subtype": payload.subtype},
        "application_link": str(payload.application_link),
        "target_segment": payload.target_segment,
        "is_remote": payload.is_remote,
        "open_to_egyptians": payload.open_to_egyptians,
        "is_active": True,
    }

    rich_text = (
        f"{payload.title_en}\n{payload.description_en}\n"
        f"Eligibility: {payload.eligibility_en}\n"
    )
    embeddings = await get_jina_embedding([rich_text])
    embedding = embeddings[0]

    deadline_date = date.fromisoformat(payload.deadline) if payload.deadline else None
    deadline_ts = (
        int(datetime.combine(deadline_date, time.min, tzinfo=timezone.utc).timestamp())
        if deadline_date
        else None
    )
    is_active = deadline_date is None or deadline_date >= datetime.now(timezone.utc).date()
    qdrant_payload = {
        "program_id": opp_id,
        "title": payload.title_en,
        "country": countries,
        "fund_type": payload.fund_type,
        "category": payload.category,
        "subtype": payload.subtype,
        "documents_required": [],
        "exam_scores": [],
        "is_remote": payload.is_remote,
        "target_segment": payload.target_segment,
        "deadline": payload.deadline,
        "deadline_ts": deadline_ts,
        "is_active": is_active,
        "gpa": None,
        "has_language_requirements": False,
        "has_fee": False,
        "has_document_requirements": False,
    }

    await pg_store.upsert_opportunity(
        opportunity_id=opp_id,
        source="manual_form",
        source_url=str(payload.application_link),
        source_md=f"{payload.title_en}\n\n{payload.description_en}",
        data_en=data_en,
        data_ar=data_ar,
        title_en=payload.title_en,
        title_ar=payload.title_ar,
        category=payload.category,
        subtype=payload.subtype,
        country=countries,
        fund_type=payload.fund_type,
        target_segment=payload.target_segment,
        deadline=payload.deadline,
        is_remote=payload.is_remote,
        open_to_egyptians=payload.open_to_egyptians,
        is_active=True,
    )
    await qdrant_store.upsert_point(opp_id, embedding, qdrant_payload)

    return ManualOpportunityResponse(id=opp_id, status="indexed", is_active=True)
