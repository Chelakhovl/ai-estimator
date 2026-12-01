from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.schemas import CompletenessRequest, CompletenessResponse
from app.security import require_api_key
from app.services.completeness_review import review_completeness

router = APIRouter(prefix="/v1/review", tags=["missing-work-review"])


@router.post("/completeness", response_model=CompletenessResponse)
def completeness(
    payload: CompletenessRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> CompletenessResponse:
    return review_completeness(payload)
