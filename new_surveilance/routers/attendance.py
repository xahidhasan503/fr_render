from typing import List
from fastapi import APIRouter, Request, Depends, Query
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import datetime
from db.deps import get_db
from schemas import AttendanceEventCreate, DailyAttendanceResponse
# from services.face_matcher_hnsw import FaceMatcherHNSW # will implement face matcher later
from models import AttendanceLog
from datetime import date
from sqlalchemy import select

router = APIRouter(prefix="/attendance", tags=["Attendance"])

@router.post("/event")
async def receive_event(data: AttendanceEventCreate, 
                        request: Request,
                        db: AsyncSession = Depends(get_db)):
    print(">>> received attendance event, trying to match face...")
    # `match_face` returns a list of FaceMatch objects — take the top candidate when present
    matches = await request.app.state.matcher.match_face(data.embedding, db, top_k=1)
    print(f">>> matches returned: {matches}")

    if not matches:
        print(">>> no matching employee found")
        return {"status": "unknown"}

    match = matches[0]
    employee_id = match.employee_id
    print(f">>> matched employee ID: {employee_id}, similarity: {match.similarity_score:.2f}%")

    # last_event = (
    #     db.query(AttendanceLog)
    #     .filter(AttendanceLog.employee_id == employee_id)
    #     .order_by(AttendanceLog.timestamp.desc())
    #     .first()
    # )
    stmt = (
        select(AttendanceLog)
        .filter(AttendanceLog.employee_id == employee_id, func.date(AttendanceLog.timestamp) == datetime.now().date())
        .order_by(AttendanceLog.timestamp.desc())
    )
    
    result = await db.execute(stmt)
    last_event = result.scalars().first() # This replaces .first()
    print(">>> last event:", last_event)
    # Prevent duplicate CHECK-IN / CHECK-OUT
    if last_event and last_event.event_type == data.camera_type:
        return {"status": "ignored"}

    new_event = AttendanceLog(
        employee_id=employee_id,
        event_type=data.camera_type,
        timestamp=datetime.now()
    )
    print(">>> logging attendance event:", new_event)
    try:
        db.add(new_event)
        await db.commit()
    except Exception as e:
        await db.rollback()
        raise e
    print(">>> added attendance log")

    return {"status": "ok"}

@router.get("/attendance/date", response_model=List[DailyAttendanceResponse])
async def get_date_wise_attendance(
    target_date: date = Query(..., description="Date in YYYY-MM-DD format"),
    db: AsyncSession = Depends(get_db)
):
    """
    Returns the first 'check-in' record for each employee on a specific date.
    """
    # PostgreSQL DISTINCT ON requires the order_by to start with the same columns
    # results = (
    #     db.query(AttendanceLog)
    #     .filter(
    #         AttendanceLog.event_type == 'check-in',
    #         func.date(AttendanceLog.timestamp) == target_date
    #     )
    #     .order_by(
    #         AttendanceLog.employee_id, 
    #         AttendanceLog.timestamp.asc()
    #     )
    #     .distinct(AttendanceLog.employee_id)
    #     .all()
    # )

    stmt = (
        select(AttendanceLog)
        .where(
            AttendanceLog.event_type == 'CHECK_IN',
            func.date(AttendanceLog.timestamp) == target_date
        )
        .distinct(AttendanceLog.employee_id)  # Translates to DISTINCT ON (employee_id)
        .order_by(
            AttendanceLog.employee_id, 
            AttendanceLog.timestamp.asc()
        )
    )
    result = await db.execute(stmt)
    results = result.scalars().all()

    return results

@router.get("/attendance/today", response_model=List[DailyAttendanceResponse])
async def get_daily_attendance(
    # target_date: date = Query(..., description="Date in YYYY-MM-DD format"),
    db: AsyncSession = Depends(get_db)
):
    """
    Returns the first 'check-in' record for each employee on a specific date.
    """
    print(">>> today date: ", datetime.now().date())
    stmt = (
        select(AttendanceLog)
        .where(
            AttendanceLog.event_type == 'CHECK_IN',
            func.date(AttendanceLog.timestamp) == datetime.now().date()
        )
        .distinct(AttendanceLog.employee_id)  # Translates to DISTINCT ON (employee_id)
        .order_by(
            AttendanceLog.employee_id, 
            AttendanceLog.timestamp.asc()
        )
    )
    result = await db.execute(stmt)
    results = result.scalars().all()

    return results