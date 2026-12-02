from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.schemas import ClientTextRequest, ClientTextResponse
from app.security import require_api_key
from app.services.client_text import draft_client_text

router = APIRouter(prefix="/v1/writing", tags=["client-text"])


@router.post("/client-text", response_model=ClientTextResponse)
def client_text(
    payload: ClientTextRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> ClientTextResponse:
    return draft_client_text(payload)
