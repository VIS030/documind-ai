from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_state
from app.core.state import AppState
from app.database.connection import get_session
from app.schemas.document import StatsResponse

router = APIRouter(prefix="/api/v1", tags=["Statistics"])


@router.get("/stats", response_model=StatsResponse, summary="Index and storage statistics")
def stats(
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> StatsResponse:
    payload = state.documents.stats(session)
    return StatsResponse(**payload)
