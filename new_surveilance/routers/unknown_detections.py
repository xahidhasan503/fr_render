from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from models import UnknownDetection
from schemas import (
    UnknownDetectionCreate,
    UnknownDetectionUpdate,
    UnknownDetectionResponse
)
from db.deps import get_db

router = APIRouter(prefix="/unknown-detections", tags=["Unknown Detections"])


@router.post("/", response_model=UnknownDetectionResponse)
async def create_unknown_detection(
    data: UnknownDetectionCreate,
    db: AsyncSession = Depends(get_db)
):
    det = UnknownDetection(**data.dict())
    db.add(det)
    await db.commit()
    await db.refresh(det)
    return det


@router.patch("/{detection_id}", response_model=UnknownDetectionResponse)
async def resolve_detection(
    detection_id: int,
    data: UnknownDetectionUpdate,
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(UnknownDetection).where(UnknownDetection.id == detection_id)
    )
    det = result.scalar_one_or_none()

    if not det:
        raise HTTPException(404, "Detection not found")

    for field, value in data.dict(exclude_unset=True).items():
        setattr(det, field, value)

    await db.commit()
    await db.refresh(det)
    return det