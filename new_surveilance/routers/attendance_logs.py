from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from models import AttendanceLog
from schemas import AttendanceLogCreate, AttendanceLogResponse
from db.deps import get_db

router = APIRouter(prefix="/attendance_logs", tags=["Attendance_Logs"])


@router.post("/", response_model=AttendanceLogResponse)
async def create_attendance(
    data: AttendanceLogCreate,
    db: AsyncSession = Depends(get_db)
):
    log = AttendanceLog(**data.dict())
    db.add(log)
    await db.commit()
    await db.refresh(log)
    return log


@router.get("/", response_model=list[AttendanceLogResponse])
async def list_attendance(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(AttendanceLog))
    return result.scalars().all()