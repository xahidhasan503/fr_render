from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from models import Camera
from schemas import CameraCreate, CameraUpdate, CameraResponse
from db.deps import get_db

router = APIRouter(prefix="/cameras", tags=["Cameras"])


@router.post("/", response_model=CameraResponse)
async def create_camera(
    data: CameraCreate,
    db: AsyncSession = Depends(get_db)
):
    cam = Camera(**data.dict())
    db.add(cam)
    await db.commit()
    await db.refresh(cam)
    return cam


@router.get("/", response_model=list[CameraResponse])
async def list_cameras(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera))
    return result.scalars().all()


@router.patch("/{camera_id}", response_model=CameraResponse)
async def update_camera(
    camera_id: int,
    data: CameraUpdate,
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Camera).where(Camera.id == camera_id)
    )
    cam = result.scalar_one_or_none()

    if not cam:
        raise HTTPException(404, "Camera not found")

    for field, value in data.dict(exclude_unset=True).items():
        setattr(cam, field, value)

    await db.commit()
    await db.refresh(cam)
    return cam



@router.delete("/{camera_id}", status_code=204)
async def delete_camera(
    camera_id: int,
    db: AsyncSession = Depends(get_db)
):
    # Fetch the camera first
    result = await db.execute(
        select(Camera).where(Camera.id == camera_id)
    )
    cam = result.scalar_one_or_none()

    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    # Delete the camera
    await db.delete(cam)
    await db.commit()

    # No content response
    return None