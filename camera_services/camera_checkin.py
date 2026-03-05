from base_camera import CameraService

API_URL = "https://localhost:8000/attendance/event"

if __name__ == "__main__":
    cam = CameraService(
        camera_id=2,
        camera_type="CHECK_IN",
        api_url=API_URL
    )
    cam.run()
