# from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float, ForeignKey, JSON
# from sqlalchemy.sql import func
# from pgvector.sqlalchemy import Vector
# from .db import Base

# EMBED_DIM = 512  # tune to your embedding size used by FaceTracker/insightface

# class User(Base):
#     __tablename__ = "users"
#     id = Column(Integer, primary_key=True, index=True)
#     username = Column(String(64), unique=True, index=True, nullable=False)
#     email = Column(String(255), unique=True, index=True, nullable=True)
#     hashed_password = Column(String(255), nullable=False)
#     is_active = Column(Boolean, default=True)
#     is_admin = Column(Boolean, default=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())

# class KnownFace(Base):
#     __tablename__ = "known_faces"
#     id = Column(Integer, primary_key=True, index=True)
#     person_id = Column(String(128), index=True, nullable=False)
#     metadata = Column(JSON, default={})
#     embedding = Column(Vector(EMBED_DIM))
#     created_at = Column(DateTime(timezone=True), server_default=func.now())


from sqlalchemy import (
    Column, Integer, String, Boolean, Float,
    ForeignKey, TIMESTAMP, Text
)
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector
from db.db import Base


class Department(Base):
    __tablename__ = "departments"

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)


class Employee(Base):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True)
    employee_id = Column(String(50), unique=True, nullable=False)
    full_name = Column(String(255), nullable=False)
    department_id = Column(Integer, ForeignKey("departments.id"))
    is_active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP)

    department = relationship("Department")
    faces = relationship("KnownFace", back_populates="employee")


class KnownFace(Base):
    __tablename__ = "known_faces"

    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id", ondelete="CASCADE"))
    embedding = Column(Vector(512))
    created_at = Column(TIMESTAMP)

    employee = relationship("Employee", back_populates="faces")


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True)
    camera_name = Column(String(100), nullable=False)
    location_desc = Column(Text)
    ip_address = Column(String(45))
    status = Column(String(20), default="online")


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"

    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id"))
    camera_id = Column(Integer, ForeignKey("cameras.id"))
    timestamp = Column(TIMESTAMP)
    confidence_score = Column(Float)
    image_snapshot_path = Column(Text)
    event_type = Column(String(50))  # e.g., "CHECK-IN", "CHECK-OUT"


class UnknownDetection(Base):
    __tablename__ = "unknown_detections"

    id = Column(Integer, primary_key=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"))
    embedding = Column(Vector(512))
    image_snapshot_path = Column(Text)
    timestamp = Column(TIMESTAMP)
    is_resolved = Column(Boolean, default=False)
