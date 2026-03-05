from datetime import datetime, timedelta
import numpy as np
import cv2
import os
import time
import csv 
import shutil 
import logging
import asyncio

from sqlalchemy.ext.asyncio import AsyncSession
from collections import defaultdict, deque
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Optional, Tuple

from utilz import id_name_mapper
from insightface.app import FaceAnalysis
from utilz import FaceAnalysiz
from services.face_matcher_hnsw import FaceMatcherHNSW
from models import AttendanceLog

logger = logging.getLogger(__name__)

class Config:
    def __init__(self):
        self.model_name = 'buffalo_sc'
        self.ctx_id = 0
        self.det_size = (320, 320)
        self.alert_time_seconds = 30
        self.pre_event_buffer_size = 30
        self.post_event_duration_seconds = 5
        self.attendance_tolerance_minutes = 15
        self.set_entry_hour = 9
        self.set_entry_min = 0
        self.set_meridian = 'AM' # 'AM' or 'PM'
        self.known_face_similarity_threshold = 40
        self.unknown_face_tracking_threshold = 30
        self.output_fps = 30

        self.enable_attendance = True
        self.enable_notifications = True

        self.base_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
        
        os.makedirs(self.base_output_dir, exist_ok=True)

        self.known_faces_id_type = "id" # "folder" or "name" or "id"
        if self.known_faces_id_type == "folder":
            self.known_faces_base_dir = os.path.join(self.base_output_dir, 'Known_Faces')
        elif self.known_faces_id_type in ["name", "id"]:
            self.known_faces_base_dir = os.path.join(self.base_output_dir, 'Known_Faces/standard_group')

        self.event_videos_base_dir = os.path.join(self.base_output_dir, 'Event_Videos')
        self.attendance_dir = os.path.join(self.base_output_dir, 'Attendance')

        os.makedirs(self.known_faces_base_dir, exist_ok=True)
        os.makedirs(self.event_videos_base_dir, exist_ok=True)
        os.makedirs(self.attendance_dir, exist_ok=True)


class FaceAnalysisModule:
    """Encapsulates InsightFace model initialization and face analysis."""
    def __init__(self, config: Config):
        logger.info(f"Initializing FaceAnalysisModule with model: {config.model_name} on ctx_id: {config.ctx_id}")
        self.app = FaceAnalysiz(name=config.model_name, allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=config.ctx_id, det_size=config.det_size)
        self.GENDER = ['Female', 'Male']

    def get_faces(self, image: np.ndarray) -> list:
        """Detects and extracts faces and their embeddings from an image."""
        if image is None or not image.any():
            return []
        faces = self.app.get(image)
        return faces if faces else []
    
    def detect_faces(self, image: np.ndarray) -> list:
        """Detects and extracts faces"""
        if image is None or not image.any():
            return []
        faces = self.app.detect_face(image)
        return faces if faces else []
    
    def compare_faces(self, known_embeddings: np.ndarray, query_embedding: np.ndarray) -> np.ndarray:
        """Compares a query embedding against known embeddings and returns similarity scores."""
        if known_embeddings.size == 0 or query_embedding.size == 0:
            return np.array([])
        similarities = cosine_similarity(known_embeddings, query_embedding.reshape(1, -1))
        return similarities.flatten()

class AttendanceManager:
    """Manages attendance recording and status."""
    def __init__(self, config: Config, notification_broadcast_func=None):
        self.config = config
        self.today_date_str = datetime.today().strftime("%d-%m-%Y")
        self.attendance_file_name = f"{self.today_date_str}.csv"
        self.file_path = None
        self.recorded_ids_today = set()
        self.notification_broadcast_func = notification_broadcast_func

        if self.config.enable_attendance: # Check config flag
            self.file_path = self._make_attendance_file()
            self._list_previous_entries(self.file_path)

        entry_time_str = f"{self.config.set_entry_hour}:{self.config.set_entry_min}:00 {self.config.set_meridian}"
        self.entry_time_ref = datetime.strptime(entry_time_str, "%I:%M:%S %p")


    def _make_attendance_file(self) -> str:
        """Creates the attendance CSV file if it doesn't exist."""
        if not os.path.exists(self.config.attendance_dir):
            os.makedirs(self.config.attendance_dir)

        file_path = os.path.join(self.config.attendance_dir, self.attendance_file_name)
        
        if not os.path.exists(file_path):
            with open(file_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['name', 'date', 'timeOfEntry', 'status'])
            logger.info(f"Attendance file created: {file_path}")
        return file_path

    def _list_previous_entries(self, file_path: str):
        """Loads previously recorded names for today."""
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    reader = csv.reader(f)
                    header = next(reader, None) # Skip header
                    if not header: return # Empty file
                    
                    for row in reader:
                        if row and row[0]: # Ensure line is not empty and has a name
                            self.recorded_ids_today.add(row[0].strip())
                logger.info(f"Today's Previously Recorded names: {self.recorded_ids_today}")
            except Exception as e:
                logger.error(f"Error reading previous attendance entries from {file_path}: {e}")
        else:
            logger.info(f"Attendance file {file_path} not found for listing previous entries.")

    def _get_attendance_status(self, entered_at: datetime) -> str:
        """Determines attendance status (Early, On Time, Late)."""
        tolerance_delta = timedelta(minutes=self.config.attendance_tolerance_minutes)
        tolerance_end_time = self.entry_time_ref + tolerance_delta

        # Compare only time components
        if entered_at.time() < self.entry_time_ref.time():
            return "Early"
        elif entered_at.time() >= self.entry_time_ref.time() and entered_at.time() <= tolerance_end_time.time():
            return "On Time"
        else:
            return "Late"

    def mark_attendance(self, name: str, entered_at: datetime):
        """Records attendance for a person."""
        if not self.config.enable_attendance: # Check config flag
            return

        if name in self.recorded_ids_today:
            return

        status = self._get_attendance_status(entered_at)
        entry_time_str = entered_at.strftime("%I:%M:%S %p")

        try:
            with open(self.file_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([name, self.today_date_str, entry_time_str, status])
            self.recorded_ids_today.add(name)
            logger.info(f"Marked attendance for {name}: {status} at {entry_time_str}")
            
            if self.config.enable_notifications and hasattr(self, "notification_broadcast_func"):
                asyncio.create_task(self.notification_broadcast_func({
                    "type": "attendance",
                    "name": name,
                    "status": status,
                    "time": entry_time_str,
                    "date": self.today_date_str,
                }))
                
        except IOError as e:
            logger.error(f"Error writing to attendance file: {e}")

class EventManager:
    """Manages event logging, pre/post-event buffering, and saving event data."""
    def __init__(self, config: Config, notification_broadcast_func=None):
        self.config = config
        self.camera_id = 0 # Default, can be set/passed if multi-camera
        self.event_log_data = deque() # Using deque for efficient append/pop
        self.pre_event_buffer = deque(maxlen=self.config.pre_event_buffer_size)
        self.post_event_start_time = None
        self.post_event_frame_data = deque() # Buffer for frames captured during post-event phase
        self.post_event_video_in_progress = False # Flag to prevent multiple concurrent saves
        self.notification_broadcast_func = notification_broadcast_func # Callback for sending notifications

        os.makedirs(self.config.event_videos_base_dir, exist_ok=True)

        asyncio.create_task(self.add_log_event(person_id='system', event_type='system_started', event_duration=0))

    async def add_log_event(self, person_id: str, event_type: str, event_duration: float = 0):
        """Adds an event to the in-memory log and potentially sends a notification."""
        event_entry = {
            'camera_id': self.camera_id,
            'person_id': person_id,
            'event_type': event_type,
            'event_time': datetime.now().isoformat(), # ISO format for easy serialization
            'event_duration': round(event_duration, 2),
            'event_id': f"{person_id}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}" # Unique ID
        }
        self.event_log_data.append(event_entry)
        logger.info(f"Event logged: {event_type} for {person_id}")

        if self.config.enable_notifications and self.notification_broadcast_func: # Check config flag
            notification_message = {
                "type": "event_notification",
                "person_id": person_id,
                "event_type": event_type,
                "timestamp": event_entry['event_time'],
                "duration": event_entry['event_duration']
            }
            await self.notification_broadcast_func(notification_message)

class FaceTracker:
    """
    Orchestrates face detection, recognition, tracking, attendance, and event logging.
    """
    def __init__(self, config: Config, event_manager: EventManager, 
                 attendance_manager: AttendanceManager, 
                 notification_broadcast_func=None):
        self.config = config
        self.face_analyzer = FaceAnalysisModule(config)
        self.attendance_manager = attendance_manager
        self.event_manager = event_manager
        self.known_faces_embeddings = {}
        self.known_masked_faces_embeddings = {}

        self.daily_faces_tracking = {} 
        self.in_prev_frame_ids = set() 
        self.stayed_too_long_ids = set() 

        self.notification_broadcast_func = notification_broadcast_func

        if self.config.known_faces_id_type == "id":
            self.id_name_map =  id_name_mapper.create_mapping_dict(
                excel_file='../data/Known_Faces/standard_group/Employee Data.xlsx',
                key_column='CARD_NO',
                value_columns=['NAME', 'DESIGNATION', 'DEPARTMENT', 'JOIN DATE']
            )
            print(f"ID to Name mapping loaded for {len(self.id_name_map)} IDs.")

    def load_known_person_embeddings(self, dir_path: str, source_type="folder"):
        """Loads vector embeddings for known persons from specified directories."""
        known_embedding_data = defaultdict(list)
        if not os.path.exists(dir_path):
            print(f"Directory {dir_path} does not exist.")
            logger.warning(f"Known faces directory not found: {dir_path}. Skipping embedding loading.")
            return {}

        if source_type == "folder":
            dir_list = [d for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d))]

            for dir_name in dir_list:
                person_name = dir_name.replace('_', ' ').title()
                files_in_person_dir = os.listdir(os.path.join(dir_path, dir_name))
                
                logger.info(f"Loading embeddings for {person_name} from {len(files_in_person_dir)} images...")
                for file_loc in files_in_person_dir:
                    try:
                        image_path = os.path.join(dir_path, dir_name, file_loc)
                        image = cv2.imread(image_path)

                        if image is None:
                            logger.warning(f"Could not load image {image_path}")
                            continue
                        
                        faces = self.face_analyzer.get_faces(image)
                        if faces:
                            embedding = faces[0]['embedding']
                            print(f"Loaded face for {person_name} from {file_loc}")
                            known_embedding_data[person_name].append(embedding)
                    except Exception as e:
                        logger.error(f"Error processing image {image_path}: {e}")
                        
            self.known_masked_faces_embeddings = {
                name: np.array(embeddings) for name, embeddings in known_embedding_data.items()
            }
            
            logger.info(f"Loaded {len(self.known_faces_embeddings)} known persons.")
            return self.known_masked_faces_embeddings

        elif source_type == "id":
            file_list = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            for file_name in file_list:
                person_name = os.path.splitext(file_name)[0].replace('_', ' ').title()
                try:
                    image_path = os.path.join(dir_path, file_name)
                    image = cv2.imread(image_path)
                    if image is None:
                        logger.warning(f"Could not load image {image_path}")
                        continue
                    
                    faces = self.face_analyzer.get_faces(image)
                    if faces:
                        print(f"Loaded face for {person_name} from {file_name}")
                        embedding = faces[0]['embedding']
                        known_embedding_data[person_name].append(embedding)
                except Exception as e:
                    logger.error(f"Error processing image {image_path}: {e}")
            self.known_faces_embeddings = {
                        name: np.array(embeddings) for name, embeddings in known_embedding_data.items()
                    }
        
            logger.info(f"Loaded {len(self.known_faces_embeddings)} known persons.")
            return self.known_faces_embeddings

    def _draw_overlays(self, frame: np.ndarray, bbox: list, name: str, score: float = 0):
        """Helper to draw bounding boxes and text on the frame."""
        if name.startswith("unknown_"):
            name=''
            color = (43, 75, 255)
        else:
            color = (0, 255, 102)
        left, top, right, bottom = map(int, bbox)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def _crop_target(self, frame: np.ndarray, bbox: list) -> np.ndarray:
        """Crops a face from the frame based on its bounding box."""
        left, top, right, bottom = map(int, bbox)
        try:
            padding = 10
            top = max(0, top - padding)
            bottom = min(frame.shape[0], bottom + padding)
            left = max(0, left - padding)
            right = min(frame.shape[1], right + padding)
            target_image = frame[top:bottom, left:right]
            return target_image
        except Exception as e:
            logger.error(f"Error cropping target: {e}")
            return None

    async def process_frame(self, frame: np.ndarray, source_type="folder") -> np.ndarray:
        """
        Processes a single frame for face detection, recognition, and tracking.
        Returns the annotated frame.
        """
        if frame is None or not frame.any():
            return frame

        current_time = datetime.now()

        faces = await asyncio.get_event_loop().run_in_executor(
            None,
            self.face_analyzer.get_faces,
            frame
        )

        total_faces_count = len(faces)
        known_face_count = 0
        current_frame_detected_ids = set()
        
        drawings = []

        if source_type == "folder":
            known_faces_embeddings = self.known_masked_faces_embeddings
            # print(known_faces_embeddings)
        elif source_type == "id":
            known_faces_embeddings = self.known_faces_embeddings

        for face in faces:
            face_id = None
            similarity_score = 0
            curr_embd = face['embedding'].reshape(1, -1)
            gender = face['gender'] if 'gender' in face else None
            matched_known = False

            if known_faces_embeddings:
                for name, known_embeddings_arr in known_faces_embeddings.items():
                    sim_score = cosine_similarity(known_embeddings_arr, curr_embd).max() * 100
                    if sim_score >= self.config.known_face_similarity_threshold:
                        face_id = name
                        similarity_score = sim_score
                        matched_known = True
                        known_face_count += 1
                        self.attendance_manager.mark_attendance(name, current_time)
                        break

            if not matched_known:
                matched_unknown = False
                for stored_id, data in self.daily_faces_tracking.items():
                    if stored_id.startswith("unknown_"):
                        stored_embd = data['embedding_avg']
                        sim_score = cosine_similarity(stored_embd, curr_embd).max() * 100
                        if sim_score >= self.config.unknown_face_tracking_threshold:
                            face_id = stored_id
                            similarity_score = sim_score
                            matched_unknown = True
                            data['embedding_avg'] = (data['embedding_avg'] * data['image_count'] + curr_embd) / (data['image_count'] + 1)
                            data['image_count'] += 1
                            break

                if not matched_known and not matched_unknown:
                    all_ids = set(known_faces_embeddings.keys()) | set(self.daily_faces_tracking.keys())
                    new_unknown_id_num = 1
                    while f"unknown_{new_unknown_id_num}" in all_ids:
                        new_unknown_id_num += 1
                    new_unknown_id = f"unknown_{new_unknown_id_num}"

                    face_id = new_unknown_id
                    similarity_score = 0

                    self.daily_faces_tracking[face_id] = {
                        'camera_id': self.event_manager.camera_id,
                        'embedding_avg': curr_embd.copy(),
                        'first_seen_current_streak': current_time,
                        'last_seen': current_time,
                        'total_time_seconds': 0.0,
                        'image_count': 1
                    }

            if face_id:
                current_frame_detected_ids.add(face_id)
                if source_type == "id" and not face_id.startswith("unknown_"):
                    print(self.id_name_map.get(int(face_id), {}))
                    id_name = self.id_name_map.get(int(face_id), [{}])[0].get('NICK_NAME', 'Unknown')
                    drawings.append((f'{face_id} - {id_name}', face['bbox'], similarity_score))
                else:
                    drawings.append((face_id, face['bbox'], similarity_score))

        for detected_id in current_frame_detected_ids:
            if detected_id in self.daily_faces_tracking:
                data = self.daily_faces_tracking[detected_id]
                time_since_last_seen = (current_time - data['last_seen']).total_seconds()
                data['total_time_seconds'] += time_since_last_seen
                data['last_seen'] = current_time # Update last seen to current frame time

        self.in_prev_frame_ids = current_frame_detected_ids

        for name, bbox, score in drawings:
            self._draw_overlays(frame, bbox, name, score)

    
        known_ids = []
        nick_names = []
        names = []
        designations = []
        departments = []
        join_dates = []

        if source_type == "id":
            known_ids = list([int(id) for id in current_frame_detected_ids if not id.startswith("unknown_")])
            names = list(self.id_name_map.get(face_id)[0].get('NICK_NAME') for face_id in known_ids)
            designations = list(self.id_name_map.get(face_id)[0].get('DESIGNATION') for face_id in known_ids)
            departments = list(self.id_name_map.get(face_id)[0].get('DEPARTMENT') for face_id in known_ids)
            join_dates = list(self.id_name_map.get(face_id)[0].get('JOIN DATE') for face_id in known_ids)
            
            
        if self.config.enable_notifications and self.notification_broadcast_func:
            notification_message = {
                "type": "frame_summary",
                "total_faces": total_faces_count,
                "known_faces": known_face_count,
                "unknown_faces": (total_faces_count - known_face_count),
                "face_ids": known_ids,
                "names": names,
                "designations": designations,
                "departments": departments,
                "join_dates": join_dates,
            }
            await self.notification_broadcast_func(notification_message)

        return frame

    async def process_frame_with_hnsw(
        self,
        frame: np.ndarray,
        frame_type: str,
        db: AsyncSession,
        matcher: FaceMatcherHNSW,
        return_processed_frame: bool = True,
        similarity_threshold: float = 0.65
    ) -> Dict:
        """
        Processes a frame for face detection and matches faces using HNSW against pgvector database.
        Logs matched faces to AttendanceLog and returns results with optional annotated frame.
        
        Args:
            frame: Input video frame (numpy array)
            frame_type: Type of frame event ('CHECK_IN' or 'CHECK_OUT')
            db: AsyncSession for database operations
            matcher: FaceMatcherHNSW instance for face matching
            return_processed_frame: Whether to return annotated frame (default True)
            similarity_threshold: Minimum similarity score (0-1) to consider a match (default 0.65)
        
        Returns:
            Dictionary containing:
            {
                "matched_faces": [
                    {
                        "employee_id": int,
                        "employee_name": str,
                        "similarity_score": float,
                        "timestamp": datetime,
                        "frame_type": str
                    },
                    ...
                ],
                "unknown_faces_count": int,
                "total_faces": int,
                "processed_frame": np.ndarray (optional, if return_processed_frame=True)
            }
        """
        if frame is None or not frame.any():
            return {
                "matched_faces": [],
                "unknown_faces_count": 0,
                "total_faces": 0,
                "processed_frame": frame if return_processed_frame else None
            }

        current_time = datetime.now()
        
        # Extract faces from frame
        faces = await asyncio.get_event_loop().run_in_executor(
            None,
            self.face_analyzer.get_faces,
            frame
        )

        total_faces_count = len(faces)
        matched_faces: List[Dict] = []
        unknown_faces_count = 0
        
        logger.info(f"Detected {total_faces_count} faces in frame for {frame_type}")

        # Process each detected face
        for face in faces:
            try:
                face_embedding = face['embedding']
                bbox = face['bbox']
                
                # Match face against database using HNSW
                matches = await matcher.match_face(
                    face_embedding,
                    db,
                    top_k=1,
                    return_all=False
                )

                if matches:
                    # Face matched with known employee
                    match = matches[0]
                    employee_id = match.employee_id
                    employee_name = match.employee_name
                    similarity_score = match.similarity_score / 100.0  # Convert percentage to 0-1 scale

                    # Log to database
                    try:
                        attendance_log = AttendanceLog(
                            employee_id=employee_id,
                            event_type=frame_type,
                            timestamp=current_time,
                            camera_id=self.event_manager.camera_id if hasattr(self.event_manager, 'camera_id') else None,
                            confidence_score=similarity_score
                        )
                        db.add(attendance_log)
                        await db.flush()  # Flush to get any potential errors, don't commit yet
                        
                        logger.info(
                            f"Matched face: {employee_name} (ID: {employee_id}) "
                            f"with similarity {similarity_score*100:.2f}% for {frame_type}"
                        )
                        
                        matched_faces.append({
                            "employee_id": employee_id,
                            "employee_name": employee_name,
                            "similarity_score": similarity_score,
                            "timestamp": current_time,
                            "frame_type": frame_type
                        })
                        
                        # Draw green box with name and timestamp
                        if return_processed_frame:
                            self._draw_matched_face(frame, bbox, employee_name, current_time, is_matched=True)
                    
                    except Exception as e:
                        logger.error(f"Error logging attendance for employee {employee_id}: {e}")
                        await db.rollback()
                else:
                    # Unknown face
                    unknown_faces_count += 1
                    logger.debug(f"Unknown face detected in frame for {frame_type}")
                    
                    if return_processed_frame:
                        self._draw_matched_face(frame, bbox, "Unknown", current_time, is_matched=False)
            
            except Exception as e:
                logger.error(f"Error processing face in frame: {e}")
                unknown_faces_count += 1
                if return_processed_frame:
                    self._draw_matched_face(frame, bbox, "Unknown", current_time, is_matched=False)

        # Commit all logged entries at once
        try:
            if matched_faces:
                await db.commit()
                logger.info(f"Committed {len(matched_faces)} attendance logs to database")
        except Exception as e:
            logger.error(f"Error committing attendance logs: {e}")
            await db.rollback()

        # Send notification if enabled
        if self.config.enable_notifications and self.notification_broadcast_func:
            notification_message = {
                "type": "hnsw_frame_summary",
                "frame_type": frame_type,
                "total_faces": total_faces_count,
                "matched_faces": len(matched_faces),
                "unknown_faces": unknown_faces_count,
                "matched_employees": [
                    {
                        "id": m["employee_id"],
                        "name": m["employee_name"],
                        "similarity": round(m["similarity_score"] * 100, 2)
                    }
                    for m in matched_faces
                ],
                "timestamp": current_time.isoformat()
            }
            try:
                await self.notification_broadcast_func(notification_message)
            except Exception as e:
                logger.warning(f"Error sending notification: {e}")

        # Build return dictionary
        result = {
            "matched_faces": matched_faces,
            "unknown_faces_count": unknown_faces_count,
            "total_faces": total_faces_count,
        }
        
        if return_processed_frame:
            result["processed_frame"] = frame
        
        logger.info(
            f"Frame processing complete: {len(matched_faces)} matched, "
            f"{unknown_faces_count} unknown out of {total_faces_count} total faces"
        )
        
        return result

    def _draw_matched_face(self, frame: np.ndarray, bbox: list, label: str, timestamp: datetime, is_matched: bool = True):
        """
        Helper to draw bounding boxes and text for matched/unknown faces.
        
        Args:
            frame: Frame to draw on
            bbox: Bounding box coordinates [left, top, right, bottom]
            label: Label text (name or "Unknown")
            timestamp: Time of detection
            is_matched: True for matched faces (green), False for unknown (red)
        """
        try:
            if is_matched:
                # Green box for matched faces
                color = (0, 255, 0)  # BGR: Green
                time_str = timestamp.strftime("%H:%M:%S")
                display_text = f"{label} - {time_str}"
            else:
                # Red box for unknown faces
                color = (0, 0, 255)  # BGR: Red
                display_text = "Unknown"
            
            left, top, right, bottom = map(int, bbox)
            
            # Draw rectangle with thicker border for better visibility
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw text background for better readability
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            text_size = cv2.getTextSize(display_text, font, font_scale, thickness)[0]
            
            # Background rectangle for text
            text_x = left
            text_y = top - 10
            bg_x1, bg_y1 = text_x - 2, text_y - text_size[1] - 4
            bg_x2, bg_y2 = text_x + text_size[0] + 2, text_y + 2
            
            # Ensure text doesn't go outside frame bounds
            bg_y1 = max(0, bg_y1)
            bg_x2 = min(frame.shape[1], bg_x2)
            
            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.putText(frame, display_text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)
        
        except Exception as e:
            logger.error(f"Error drawing on frame: {e}")
    