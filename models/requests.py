from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, HttpUrl


class Language(str, Enum):
    EN = "en"
    AR = "ar"


class SearchRequest(BaseModel):
    """Body for POST /api/search"""

    query: str = Field(..., min_length=1, max_length=500, description="User search query (any language)")
    lang: Language = Field(default=Language.EN, description="Preferred response language")
    limit: int = Field(default=10, ge=1, le=50, description="Max results to return")


class OpportunitiesQueryParams(BaseModel):
    """Query parameters for GET /api/opportunities"""

    lang: Language = Field(default=Language.EN)
    page: int = Field(default=1, ge=1)
    per_page: int = Field(default=12, ge=1, le=50)

    # Title search
    q: Optional[str] = Field(default=None, max_length=200, description="Title search query (fuzzy/partial match)")

    # Optional filters
    category: Optional[str] = Field(default=None, description="academic or non_academic")
    subtype: Optional[str] = Field(default=None, description="masters, bachelor, phd, internship, etc.")
    country: Optional[str] = Field(default=None, description="Filter by country")
    fund_type: Optional[str] = Field(default=None, description="fully_funded or partially_funded")
    target_segment: Optional[str] = Field(default=None, description="high school, undergraduate, or graduate")
    is_remote: Optional[bool] = Field(default=None, description="Filter by remote/in-person")


class ManualOpportunityRequest(BaseModel):
    model_config = {"str_strip_whitespace": True}

    title_en: str = Field(min_length=3)
    title_ar: str = Field(min_length=3)
    description_en: str = Field(min_length=20)
    description_ar: str = Field(min_length=20)
    application_link: HttpUrl
    category: Literal["academic", "non_academic"]
    fund_type: List[Literal["fully_funded", "partially_funded"]] = Field(min_length=1)
    subtype: List[Literal[
        "masters", "bachelor", "phd", "fellowship", "internship", "camp",
        "conference", "exchange", "volunteering", "workshop", "prize",
    ]] = Field(min_length=1)
    target_segment: List[Literal["high school", "undergraduate", "graduate"]] = Field(min_length=1)
    eligibility_en: Optional[str] = None
    eligibility_ar: Optional[str] = None
    country: List[str] = Field(default_factory=list)
    deadline: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    is_remote: bool = False
    open_to_egyptians: bool = True
