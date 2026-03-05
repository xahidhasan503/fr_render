import cv2
import time
import requests
from insightface.app import FaceAnalysis

PEM_PATH = "../new_surveilance/localhost+2.pem"

class CameraService:
    def __init__(self, camera_id, camera_type, api_url):
        self.camera_id = camera_id
        self.camera_type = camera_type  # CHECK_IN or CHECK_OUT
        self.api_url = api_url

        self.face_app = FaceAnalysis(name="buffalo_sc")
        self.face_app.prepare(ctx_id=0)

        self.cap = cv2.VideoCapture(camera_id)

    def send_event(self, embedding):
        payload = {
            "camera_type": self.camera_type,
            "embedding": embedding.tolist()
        }

        try:
            requests.post(self.api_url, json=payload, verify=False, timeout=1)
        except Exception as e:
            print("API error:", e)

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(1)
                continue

            faces = self.face_app.get(frame)

            for face in faces:
                embedding = face.embedding
                self.send_event(embedding)

            time.sleep(0.5)  # throttle (VERY important)
