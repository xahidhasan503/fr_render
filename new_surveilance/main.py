# main.py

import os
import asyncio
import logging
from pathlib import Path
import cv2
import numpy as np


from typing import List, Optional
from logging.handlers import TimedRotatingFileHandler
from asyncio import Lock
from contextlib import asynccontextmanager
from models import Employee
import json

import uvicorn
from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, 
    HTTPException, Depends, Query
)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from concurrent.futures import ThreadPoolExecutor
# Internal project imports
from db.db import AsyncSessionLocal

from surveillance_core import FaceAnalysiz
from db.deps import get_db
from surveillance_core import Config, FaceTracker, EventManager, AttendanceManager
from schemas import (
    SystemStatusResponse, ConfigUpdate, ConfigResponse, KnownPersonResponse,
    EventLogEntry, UnknownFaceDetails, UnknownFaceImage, AttendanceRecord, 
    MessageResponse, NotificationMessage, EmployeeCreate, EmployeeResponse
)
# imprting different
from routers import ( departments, employees, 
                     known_faces, cameras, attendance)

from services.face_matcher_hnsw import FaceMatcherHNSW

# --- Path Configuration ---
# This ensures 'static' is found regardless of where you run the script from
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
index_html_path = os.path.join('static', 'index.html')

app = FastAPI(
    title="Smart Surveillance System API",
    description="Backend API for a real-time face recognition and surveillance system.",
    version="2.0.1"
)

log_handler = TimedRotatingFileHandler(
    filename='logdata.txt',  
    when='midnight',         
    interval=365,            
    backupCount=5            
)

# app.include_router(auth_router, prefix="/auth", tags=["auth"])

log_handler.suffix = "%Y" 
log_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(log_handler)

app.state.notification_lock = Lock()


cpu_count = os.cpu_count() or 1
print("Detected CPU count: ", cpu_count)
app.state.executor = ThreadPoolExecutor(max_workers=cpu_count * 2)

app.state.latest_raw_frame_bytes: Optional[bytes] = None

app.state.processed_websocket_connections: List[WebSocket] = []
app.state.notification_websocket_connections: List[WebSocket] = [] 

app.state.config: Optional[Config] = None
app.state.event_manager: Optional[EventManager] = None
app.state.attendance_manager: Optional[AttendanceManager] = None
app.state.face_tracker: Optional[FaceTracker] = None

async def broadcast_notification(message: dict):
    """Broadcasts a notification message to all connected notification WebSockets."""

    for connection in list(app.state.notification_websocket_connections):
        try:
            # print("trying to send message")
            await connection.send_text(json.dumps(message))
        except WebSocketDisconnect:
            # print("Notification client disconnected during broadcast.")
            logger.warning("Notification client disconnected during broadcast.")
            app.state.notification_websocket_connections.remove(connection)
        except Exception as e:
            # print(f"Error broadcasting notification to client: {e}")
            logger.error(f"Error broadcasting notification to client: {e}")
            app.state.notification_websocket_connections.remove(connection)

@app.on_event("startup")
async def startup_event():
    logger.info("Application startup event triggered.")

    app.state.config = Config()
    app.state.event_manager = EventManager(app.state.config, notification_broadcast_func=broadcast_notification)
    app.state.attendance_manager = AttendanceManager(app.state.config, notification_broadcast_func=broadcast_notification)
    app.state.face_tracker = FaceTracker(app.state.config, app.state.event_manager, app.state.attendance_manager, notification_broadcast_func=broadcast_notification)


    app.state.face_analyzer = FaceAnalysiz(name=app.state.config.model_name, allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider'])
    app.state.face_analyzer.prepare(ctx_id=app.state.config.ctx_id, det_size=app.state.config.det_size)
    app.state.matcher = FaceMatcherHNSW(similarity_threshold=0.65)
    
    async with AsyncSessionLocal() as db:
        await app.state.matcher.create_hnsw_index(db)
    
    logger.info("✓ HNSW face matcher initialized")
    logger.info(f"Loading known face embeddings from: {app.state.config.known_faces_base_dir}")
    

    logger.info("Known face embeddings loaded.")
    app.state.streaming_active = True 
    logger.info("Background frame processing task initiated on startup.")

@app.on_event("shutdown")
async def shutdown_event():
    try:
        logger.info("Application shutdown event triggered.")
                
        for ws_list in [
            app.state.processed_websocket_connections,
            app.state.notification_websocket_connections,
        ]:
            async with app.state.notification_lock:
                for ws in list(ws_list): 
                    try:
                        await ws.close()
                    except Exception as e:
                        logger.warning(f"Error closing WebSocket during shutdown: {e}")
                    ws_list.remove(ws)
        
        if app.state.video_source and app.state.video_source.cap:
            app.state.video_source.release()

        app.state.executor.shutdown(wait=True)
        logger.info("ThreadPoolExecutor shut down.")
    except asyncio.CancelledError:
        logger.info("Shutdown process interrupted by CancelledError.")
    finally:
        logger.info("Application shutdown complete.")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", response_class=HTMLResponse, summary="Serve Frontend HTML")
async def get_index():
    """Serves the main HTML page for the surveillance system frontend."""
    return FileResponse(index_html_path)

# api for db connection testing
@app.get("/db/test")
async def root(db: AsyncSession = Depends(get_db)):
    result = await db.execute(text("SELECT 1"))
    print("status: ", result.scalar())
    # return {"status": result.scalar()}

# Register routers
app.include_router(departments.router)
app.include_router(employees.router)
app.include_router(known_faces.router)
app.include_router(cameras.router)
app.include_router(attendance.router)


# hnsw version of client-stream
@app.websocket("/ws/client-stream", name="websocket_client_stream")
async def websocket_client_stream(
    websocket: WebSocket,
    db: AsyncSession = Depends(get_db),):

    await websocket.accept()
    app.state.processed_websocket_connections.append(websocket)
    logger.info("Client stream WebSocket connected.")

    try:
        while True:
            logger.info("Client data stream started, waiting for frames...")
            
            data = await websocket.receive_bytes()
            np_arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


            if frame is None:
                logger.warning("Received invalid frame from client.")
                continue

            try: 
                # Extract faces from frame
                faces = await asyncio.get_event_loop().run_in_executor(
                    None,
                    app.state.face_analyzer.get,
                    frame
                )
                if faces:
                    for face in faces:
                        matches = await app.state.matcher.match_face(face.embedding, db, top_k=1)
                        
                processed_frame = frame.copy()
            except Exception as e:
                print("Error during frame processing with HNSW: ", e)
            if processed_frame is None:
                logger.warning("Processing failed, sending original frame back.")
                processed_frame = frame

            _, buffer = cv2.imencode('.jpg', processed_frame)
            await websocket.send_bytes(buffer.tobytes())

    except WebSocketDisconnect:
        logger.info("Client stream WebSocket disconnected.")

    except Exception as e:
        logger.error(f"Client stream WebSocket error: {e}", exc_info=True)
    finally:
        pass

@app.websocket("/ws/stream-checkin", name="websocket_checkin_stream")
async def websocket_checkin_stream(websocket: WebSocket):
    await websocket.accept()
    app.state.processed_websocket_connections.append(websocket)
    logger.info("checkin stream WebSocket connected.")
    cap = cv2.VideoCapture(0)
    try:
        while True:
            logger.info("Client data stream started, waiting for frames...")
            ret, frame = cap.read()
            if frame is None:
                print("frame is none")
                logger.warning("Received invalid frame from client.")
                continue
            processed_frame = await app.state.face_tracker.process_frame(frame, source_type="id")
            if processed_frame is None:
                logger.warning("Processing failed, sending original frame back.")
                processed_frame = frame

            _, buffer = cv2.imencode('.jpg', processed_frame)
            await websocket.send_bytes(buffer.tobytes())


    except WebSocketDisconnect:
        logger.info("Client stream WebSocket disconnected.")

    except Exception as e:
        logger.error(f"Client stream WebSocket error: {e}", exc_info=True)
    finally:
        cap.release()

@app.websocket("/ws/stream-checkout", name="websocket_checkout_stream")
async def websocket_checkout_stream(websocket: WebSocket):
    await websocket.accept()
    app.state.processed_websocket_connections.append(websocket)
    logger.info("checkout stream WebSocket connected.")
    cap = cv2.VideoCapture(2)
    try:
        while True:
            logger.info("Client data stream started, waiting for frames...")
            ret, frame = cap.read()
            if frame is None:
                print("frame is none")
                logger.warning("Received invalid frame from client.")
                continue

            processed_frame = await app.state.face_tracker.process_frame(frame, source_type="id")
            if processed_frame is None:
                logger.warning("Processing failed, sending original frame back.")
                processed_frame = frame

            _, buffer = cv2.imencode('.jpg', processed_frame)
            await websocket.send_bytes(buffer.tobytes())

    except WebSocketDisconnect:
        logger.info("Client stream WebSocket disconnected.")

    except Exception as e:
        logger.error(f"Client stream WebSocket error: {e}", exc_info=True)
    finally:
        cap.release()

# @app.websocket("/ws/stream-masked-fr", name="websocket_masked_fr")
# async def websocket_client_stream(websocket: WebSocket):
#     await websocket.accept()
#     app.state.processed_websocket_connections.append(websocket)
#     logger.info("Client stream WebSocket connected.")

#     try:
#         while True:
#             logger.info("Client data stream started, waiting for frames...")
#             data = await websocket.receive_bytes()
#             np_arr = np.frombuffer(data, np.uint8)
#             frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#             if frame is None:
#                 logger.warning("Received invalid frame from client.")
#                 continue

#             processed_frame = await app.state.face_tracker.process_frame(frame, source_type="folder")
#             if processed_frame is None:
#                 logger.warning("Processing failed, sending original frame back.")
#                 processed_frame = frame

#             _, buffer = cv2.imencode('.jpg', processed_frame)
#             await websocket.send_bytes(buffer.tobytes())

#     except WebSocketDisconnect:
#         logger.info("Client stream WebSocket disconnected.")

#     except Exception as e:
#         logger.error(f"Client stream WebSocket error: {e}", exc_info=True)


# @app.websocket("/ws/client-stream-mask")
# async def websocket_client_stream(websocket: WebSocket):
#     await websocket.accept()
#     app.state.processed_websocket_connections.append(websocket)
#     logger.info("Client stream WebSocket connected.")

#     try:
#         while True:
#             data = await websocket.receive_bytes()
#             # Decode image
#             np_arr = np.frombuffer(data, np.uint8)
#             frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#             if frame is None:
#                 logger.warning("Received invalid frame from client.")
#                 continue

#             processed_frame = await app.state.face_tracker.detect_fmask_process(frame)
#             if processed_frame is None:
#                 logger.warning("Processing failed, sending original frame back.")
#                 processed_frame = frame

#             _, buffer = cv2.imencode('.jpg', processed_frame)
#             await websocket.send_bytes(buffer.tobytes())

#     except WebSocketDisconnect:
#         logger.info("Client stream WebSocket disconnected.")
#     except Exception as e:
#         logger.error(f"Client stream WebSocket error: {e}", exc_info=True)

@app.websocket("/ws/notifications", name="websocket_notifications")
async def websocket_notifications(websocket: WebSocket):
    await websocket.accept()
    async with app.state.notification_lock:
        app.state.notification_websocket_connections.append(websocket)
    # print(f"✅ New notification client connected. Total: {len(app.state.notification_websocket_connections)}")
    # print(f">> connections: ", list(app.state.notification_websocket_connections))
    try:
        while True:            
            await websocket.send_json({"type": "ping"})
            await asyncio.sleep(60)
    except WebSocketDisconnect:
        # print(">>> notification websocket disconnected ")
        logger.info("Client disconnected from notifications.")
    except asyncio.CancelledError:
        # print(">>> notification websocket cancelled ")
        logger.info("Notification WebSocket task cancelled.")
    except Exception as e:
        # print(">>> notification websocket error ")
        logger.error(f"Notification WebSocket error: {e}", exc_info=True)
    finally:
        async with app.state.notification_lock:
            if websocket in app.state.notification_websocket_connections:
                app.state.notification_websocket_connections.remove(websocket)
        logger.info(f"Notification WebSocket connection closed. Remaining active notifications: {len(app.state.notification_websocket_connections)}")

@app.get("/api/status", response_model=SystemStatusResponse, summary="Get System Status")
async def get_system_status():
    """Provides current operational status of the surveillance system."""
    return SystemStatusResponse(
        # streaming_active=app.state.background_processing_task is not None and not app.state.background_processing_task.done(),
        camera_id=app.state.video_source.source_id,
        known_faces_count=len(app.state.face_tracker.known_faces_embeddings),
        unknown_faces_tracked=len(app.state.face_tracker.daily_faces_tracking),
        total_events_logged=len(app.state.event_manager.event_log_data)
    )

@app.post("/api/stop-stream", response_model=MessageResponse, summary="Stop Client Streams")
async def stop_stream():
    """Stops all client-side video and notification streams, but keeps backend processing active."""
    for ws_list in [app.state.processed_websocket_connections]:
        for ws in list(ws_list):
            try:
                await ws.close()
            except Exception as e:
                logger.warning(f"Error closing WebSocket during stop-stream: {e}")
            ws_list.remove(ws)
    logger.info("All client streams stopped. Backend processing continues.")
    return MessageResponse(message="All client streams stopped. Backend processing continues.")

@app.get("/api/config", response_model=ConfigResponse, summary="Get System Configuration")
async def get_config():
    """Retrieves the current system configuration."""
    return app.state.config




if __name__ == "__main__":
    data_base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    os.makedirs(os.path.join(data_base_dir, 'Known_Faces'), exist_ok=True)
    os.makedirs(os.path.join(data_base_dir, 'Event_Videos'), exist_ok=True)
    os.makedirs(os.path.join(data_base_dir, 'Attendance'), exist_ok=True)
    os.makedirs('static', exist_ok=True)

    # index_html_path = os.path.join('static', 'index.html')
    index_html_path = os.path.join('static', 'back_frame.html')

    uvicorn.run(app, 
        host="0.0.0.0", 
        port=8000, 
        ssl_keyfile="./localhost+2-key.pem",
        ssl_certfile="./localhost+2.pem",
        reload=True
        )
