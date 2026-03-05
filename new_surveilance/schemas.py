# schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class SystemStatusResponse(BaseModel):
    streaming_active: bool
    camera_id: int
    websocket_clients: int
    processing_status: str
    known_faces_count: int
    unknown_faces_tracked: int
    total_events_logged: int

class ConfigUpdate(BaseModel):
    model_name: Optional[str] = None
    ctx_id: Optional[int] = None
    det_size: Optional[List[int]] = None # e.g., [640, 640]
    alert_time_seconds: Optional[int] = None
    pre_event_buffer_size: Optional[int] = None
    post_event_duration_seconds: Optional[int] = None
    attendance_tolerance_minutes: Optional[int] = None
    set_entry_hour: Optional[int] = None
    set_entry_min: Optional[int] = None
    set_meridian: Optional[str] = None # 'AM' or 'PM'
    known_face_similarity_threshold: Optional[float] = None
    unknown_face_tracking_threshold: Optional[float] = None
    output_fps: Optional[int] = None
    
    enable_attendance: Optional[bool] = None
    enable_notifications: Optional[bool] = None

class ConfigResponse(BaseModel):
    model_name: str
    ctx_id: int
    det_size: List[int]
    alert_time_seconds: int
    pre_event_buffer_size: int
    post_event_duration_seconds: int
    attendance_tolerance_minutes: int
    set_entry_hour: int
    set_entry_min: int
    set_meridian: str
    known_face_similarity_threshold: float
    unknown_face_tracking_threshold: float
    output_fps: int
    
    enable_attendance: bool
    enable_notifications: bool

class KnownPersonResponse(BaseModel):
    id: str = Field(..., description="Unique ID of the known person (usually their name).")
    num_embeddings: int = Field(..., description="Number of embeddings stored for this person.")
    last_updated: str = Field(..., description="Timestamp of the last update to this person's embeddings.")

class EventLogEntry(BaseModel):
    camera_id: int
    person_id: str
    event_type: str
    event_time: str # ISO format string
    event_duration: float
    event_id: str

class NotificationMessage(BaseModel):
    type: str
    person_id: str
    event_type: str
    timestamp: str
    duration: float
    message: Optional[str] = None # Optional human-readable message

class UnknownFaceDetails(BaseModel):
    id: str = Field(..., description="Unique ID assigned to the unknown person.")
    first_seen: str = Field(..., description="Timestamp when the unknown person was first detected (ISO format).")
    last_seen: str = Field(..., description="Timestamp when the unknown person was last seen (ISO format).")
    total_time_seconds: float = Field(..., description="Total accumulated time (in seconds) the unknown person was tracked.")
    image_count: int = Field(..., description="Number of images saved for this unknown person.")

class UnknownFaceImage(BaseModel):
    filename: str
    url: str

class AttendanceRecord(BaseModel):
    name: str
    date: str
    timeOfEntry: str
    status: str

class MessageResponse(BaseModel):
    message: str
    detail: Optional[str] = None

# Department Schemas
class DepartmentCreate(BaseModel):
    name: str


class DepartmentUpdate(BaseModel):
    name: Optional[str] = None


class DepartmentResponse(BaseModel):
    id: int
    name: str

    class Config:
        orm_mode = True


# Employee Schemas

# class EmployeeCreate(BaseModel):
#     employee_id: str
#     full_name: str
#     department_id: Optional[int] = None
#     is_active: Optional[bool] = True

# class EmployeeResponse(BaseModel):
#     id: int
#     employee_id: str
#     full_name: str
#     department_id: Optional[int]
#     is_active: bool
#     created_at: Optional[datetime]

#     class Config:
#         orm_mode = True

class EmployeeCreate(BaseModel):
    employee_id: str
    full_name: str
    department_id: Optional[int] = None
    is_active: Optional[bool] = True


class EmployeeUpdate(BaseModel):
    full_name: Optional[str] = None
    department_id: Optional[int] = None
    is_active: Optional[bool] = None


class EmployeeResponse(BaseModel):
    id: int
    employee_id: str
    full_name: str
    department_id: Optional[int]
    is_active: bool
    created_at: Optional[datetime]

    class Config:
        orm_mode = True


# known face Schemas

class KnownFaceCreate(BaseModel):
    employee_id: int
    embedding: list[float]


class KnownFaceResponse(BaseModel):
    id: int
    employee_id: int
    created_at: Optional[datetime]

    class Config:
        orm_mode = True

# Camera Schemas

class CameraCreate(BaseModel):
    camera_name: str
    location_desc: Optional[str] = None
    ip_address: Optional[str] = None
    status: Optional[str] = "online"


class CameraUpdate(BaseModel):
    camera_name: Optional[str] = None
    location_desc: Optional[str] = None
    ip_address: Optional[str] = None
    status: Optional[str] = None


class CameraResponse(BaseModel):
    id: int
    camera_name: str
    location_desc: Optional[str]
    ip_address: Optional[str]
    status: str

    class Config:
        orm_mode = True

# Attendance Log Schemas

class AttendanceLogCreate(BaseModel):
    employee_id: int
    camera_id: int
    confidence_score: Optional[float] = None
    image_snapshot_path: Optional[str] = None


class AttendanceLogResponse(BaseModel):
    id: int
    employee_id: int
    camera_id: int
    timestamp: Optional[datetime]
    confidence_score: Optional[float]
    image_snapshot_path: Optional[str]

    class Config:
        orm_mode = True

# unknown detection schemas

class UnknownDetectionCreate(BaseModel):
    camera_id: int
    embedding: list[float]
    image_snapshot_path: Optional[str] = None


class UnknownDetectionUpdate(BaseModel):
    is_resolved: Optional[bool] = None


class UnknownDetectionResponse(BaseModel):
    id: int
    camera_id: int
    image_snapshot_path: Optional[str]
    timestamp: Optional[datetime]
    is_resolved: bool

    class Config:
        orm_mode = True

# schema for attendance event
class AttendanceEventCreate(BaseModel):
    camera_type: str  # CHECK_IN / CHECK_OUT
    embedding: List[float]

# schema for daily attendance response
class DailyAttendanceResponse(BaseModel):
    employee_id: int
    timestamp: datetime
    camera_id: Optional[int]
    confidence_score: Optional[float]

    class Config:
        from_attributes = True