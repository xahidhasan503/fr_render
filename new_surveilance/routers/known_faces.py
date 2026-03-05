import asyncio
from datetime import datetime
import pathlib
import sys
from fastapi import APIRouter, Request, Depends, File, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from models import KnownFace
root_path = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(root_path))

# Use absolute import instead of relative
from surveillance_core import Config, FaceAnalysisModule
from typing import List
from schemas import KnownFaceCreate, KnownFaceResponse
from db.deps import get_db
import numpy as np
import cv2

router = APIRouter(prefix="/known-faces", tags=["Known Faces"])


@router.post("/", response_model=KnownFaceResponse)
async def create_known_face(
    data: KnownFaceCreate,
    db: AsyncSession = Depends(get_db)
):
    face = KnownFace(
        employee_id=data.employee_id,
        embedding=data.embedding
    )
    db.add(face)
    await db.commit()
    await db.refresh(face)
    return face

@router.post("/{employee_id}/faces", response_model=List[KnownFaceResponse], summary="Upload multiple face images and store embeddings")
async def add_employee_faces(
    employee_id: int,
    request: Request,
    files: List[UploadFile] = File(...), # Changed to List
    db: AsyncSession = Depends(get_db),
):
    """
    Accept multiple image files, detect faces in each, extract embeddings, 
    and save them as a batch to the DB.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    # Choose face analyzer (reuse model if available)
    if getattr(request.app.state, "face_tracker", None) and getattr(request.app.state.face_tracker, "face_analyzer", None):
        face_analyzer = request.app.state.face_tracker.face_analyzer
    else:
        cfg = request.app.state.config if getattr(request.app.state, "config", None) else Config()
        face_analyzer = FaceAnalysisModule(cfg)

    known_faces_to_add = []
    loop = asyncio.get_event_loop()

    for file in files:
        data = await file.read()
        if not data:
            continue # Skip empty files

        np_arr = np.frombuffer(data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            continue # Skip invalid images

        try:
            # Run detection/embedding
            faces = await loop.run_in_executor(None, face_analyzer.get_faces, image)
            
            if not faces:
                continue # Skip images where no face is detected

            # Take the first detected face's embedding
            face = faces[0]
            embedding = face.get("embedding") if isinstance(face, dict) else getattr(face, "embedding", None)

            if embedding is not None:
                emb_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
                
                # Create the model instance
                new_face = KnownFace(
                    employee_id=employee_id, 
                    embedding=emb_list, 
                    created_at=datetime.now()
                )
                known_faces_to_add.append(new_face)

        except Exception as e:
            # Log error but keep processing other images
            print(f"Error processing file {file.filename}: {e}")
            continue

    if not known_faces_to_add:
        raise HTTPException(status_code=400, detail="No valid faces were detected in any of the uploaded images")

    # Batch Database Operation
    try:
        db.add_all(known_faces_to_add) # Add all objects at once
        await db.commit()
        
        # Refresh all objects to get their IDs
        for face in known_faces_to_add:
            await db.refresh(face)
            
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Failed to save embeddings to database")

    return known_faces_to_add


@router.get("/", response_model=list[KnownFaceResponse])
async def list_known_faces(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(KnownFace))
    return result.scalars().all()


@router.delete("/{face_id}", status_code=204)
async def delete_known_face(
    face_id: int,
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(KnownFace).where(KnownFace.id == face_id)
    )
    face = result.scalar_one_or_none()

    if not face:
        raise HTTPException(404, "Face not found")

    await db.delete(face)
    await db.commit()