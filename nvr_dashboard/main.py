"""
Main application file for NVR Dashboard.
Orchestrates all components and provides FastAPI endpoints.
"""
import asyncio
from pathlib import Path
from typing import List, Dict, Any
import cv2
import numpy as np
from datetime import datetime
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from core.models import (
    Camera, CameraStatus, Event, EventType,
    StreamConfig, SystemConfig
)
from core.exceptions import NVRException
from camera import GStreamerBackend, create_stream_backend, VideoRecorder
from ai import FallDetector, FallDetectionConfig, ObjectTracker, QwenVLService
from utils.logger import setup_logging, get_logger

# Setup logging
setup_logging(level="INFO", log_file="nvr_dashboard.log")
logger = get_logger("main")

# FastAPI app
app = FastAPI(title="NVR Security Dashboard", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
static_dir = Path(__file__).parent / "web" / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ==================== Global State ====================

class AppState:
    """Global application state"""
    def __init__(self):
        self.cameras: Dict[str, Camera] = {}
        self.camera_streams: Dict[str, Any] = {}
        self.events: List[Event] = []
        self.websocket_clients: List[WebSocket] = []
        self.config = SystemConfig()

        # AI services
        self.fall_detector = None
        self.object_tracker = None
        self.qwen_service = None

        logger.info("AppState initialized")

    def initialize_ai_services(self):
        """Initialize AI services (lazy loading)"""
        if self.fall_detector is None:
            fall_config = FallDetectionConfig()
            self.fall_detector = FallDetector(fall_config)
            logger.info("Fall detector initialized")

        if self.object_tracker is None:
            self.object_tracker = ObjectTracker(
                max_age=30,
                min_hits=3,
                iou_threshold=0.3
            )
            logger.info("Object tracker initialized")

        # Qwen service (optional, requires GPU)
        # if self.qwen_service is None:
        #     self.qwen_service = QwenVLService(
        #         model_name="Qwen/Qwen2-VL-7B-Instruct",
        #         device="cuda",
        #         quantization="4bit"
        #     )
        #     logger.info("Qwen VL service initialized")


state = AppState()


# ==================== Startup/Shutdown ====================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting NVR Dashboard...")

    # Initialize AI services
    state.initialize_ai_services()

    # Load cameras from config (example)
    demo_cameras = [
        Camera(
            id="cam001",
            name="Lobby",
            rtsp_url="rtsp://admin:password@192.168.1.100:554/stream",
            location="Main Entrance",
            status=CameraStatus.OFFLINE
        ),
        Camera(
            id="cam002",
            name="Parking",
            rtsp_url="rtsp://admin:password@192.168.1.101:554/stream",
            location="Parking Lot",
            status=CameraStatus.OFFLINE
        ),
    ]

    for camera in demo_cameras:
        state.cameras[camera.id] = camera

    logger.info(f"Loaded {len(state.cameras)} cameras")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down NVR Dashboard...")

    # Stop all camera streams
    for stream_id, stream in state.camera_streams.items():
        try:
            stream["backend"].disconnect()
            stream["recorder"].cleanup()
        except Exception as e:
            logger.error(f"Error stopping stream {stream_id}: {e}")

    logger.info("Shutdown complete")


# ==================== API Endpoints ====================

@app.get("/")
async def root():
    """Serve main dashboard page"""
    html_path = static_dir / "index.html"
    with open(html_path) as f:
        return HTMLResponse(content=f.read())


@app.get("/api/cameras")
async def get_cameras():
    """Get all cameras"""
    return list(state.cameras.values())


@app.get("/api/camera/{camera_id}")
async def get_camera(camera_id: str):
    """Get specific camera"""
    camera = state.cameras.get(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


@app.post("/api/camera/{camera_id}/start")
async def start_camera(camera_id: str):
    """Start camera stream and processing"""
    camera = state.cameras.get(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    if camera_id in state.camera_streams:
        return {"status": "already_running"}

    try:
        # Create stream backend
        backend = create_stream_backend(
            use_deepstream=False,  # Set to True for DeepStream
            gpu_id=0
        )

        # Connect to stream
        stream_config = StreamConfig(
            width=1920,
            height=1080,
            fps=25,
            use_deepstream=False
        )
        backend.connect(camera.rtsp_url, stream_config)

        # Create recorder
        recorder = VideoRecorder(
            storage_path=state.config.video_storage_path,
            pre_buffer_seconds=5,
            post_buffer_seconds=10,
            fps=25
        )

        # Store stream info
        state.camera_streams[camera_id] = {
            "backend": backend,
            "recorder": recorder,
            "camera": camera
        }

        # Start processing task
        asyncio.create_task(process_camera_stream(camera_id))

        camera.status = CameraStatus.ONLINE
        logger.info(f"Started camera {camera_id}")

        return {"status": "started", "camera_id": camera_id}

    except Exception as e:
        logger.error(f"Failed to start camera {camera_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/camera/{camera_id}/stop")
async def stop_camera(camera_id: str):
    """Stop camera stream"""
    if camera_id not in state.camera_streams:
        raise HTTPException(status_code=404, detail="Camera not running")

    try:
        stream = state.camera_streams[camera_id]
        stream["backend"].disconnect()
        stream["recorder"].cleanup()

        del state.camera_streams[camera_id]

        camera = state.cameras.get(camera_id)
        if camera:
            camera.status = CameraStatus.OFFLINE

        logger.info(f"Stopped camera {camera_id}")
        return {"status": "stopped"}

    except Exception as e:
        logger.error(f"Failed to stop camera {camera_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/events")
async def get_events(limit: int = 50, event_type: str = None):
    """Get recent events"""
    events = state.events[-limit:]
    if event_type:
        events = [e for e in events if e.event_type.value == event_type]
    return events


@app.get("/api/stats")
async def get_stats():
    """Get system statistics"""
    total_cameras = len(state.cameras)
    online_cameras = sum(1 for c in state.cameras.values() if c.status == CameraStatus.ONLINE)

    today = datetime.now().date()
    today_events = sum(1 for e in state.events if e.timestamp.date() == today)
    today_falls = sum(
        1 for e in state.events
        if e.timestamp.date() == today and e.event_type == EventType.FALL_DETECTED
    )

    return {
        "total_cameras": total_cameras,
        "online_cameras": online_cameras,
        "today_events": today_events,
        "today_falls": today_falls,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time updates"""
    await websocket.accept()
    state.websocket_clients.append(websocket)

    logger.info(f"WebSocket client connected. Total: {len(state.websocket_clients)}")

    try:
        while True:
            # Keep connection alive
            await asyncio.sleep(1)

    except WebSocketDisconnect:
        state.websocket_clients.remove(websocket)
        logger.info(f"WebSocket client disconnected. Total: {len(state.websocket_clients)}")


# ==================== Camera Processing ====================

async def process_camera_stream(camera_id: str):
    """
    Main processing loop for a camera.
    Reads frames, runs AI inference, detects falls, records events.
    """
    stream_info = state.camera_streams.get(camera_id)
    if not stream_info:
        return

    backend = stream_info["backend"]
    recorder = stream_info["recorder"]
    camera = stream_info["camera"]

    logger.info(f"Processing started for camera {camera_id}")

    try:
        while camera_id in state.camera_streams:
            # Read frame
            frame = backend.read_frame()
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            # Update recorder pre-buffer
            recorder.update_pre_buffer(frame)

            # TODO: Run YOLO pose estimation
            # For demo, we'll skip actual AI inference
            # detections = run_pose_estimation(frame)

            # TODO: Track objects
            # track_ids = state.object_tracker.update(detections)

            # TODO: Detect falls
            # fall_events = state.fall_detector.detect_fall(frame, pose_data)

            # Broadcast frame to WebSocket clients (MJPEG)
            await broadcast_frame(camera_id, frame)

            await asyncio.sleep(0.04)  # ~25 FPS

    except Exception as e:
        logger.error(f"Error processing camera {camera_id}: {e}")
    finally:
        logger.info(f"Processing stopped for camera {camera_id}")


async def broadcast_frame(camera_id: str, frame: np.ndarray):
    """Broadcast frame to all WebSocket clients"""
    # Encode frame as JPEG
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_b64 = buffer.tobytes()

    # Send to all connected clients
    disconnected = []
    for ws in state.websocket_clients:
        try:
            await ws.send_json({
                "type": "camera_frame",
                "camera_id": camera_id,
                "frame": frame_b64.hex()  # or base64
            })
        except Exception:
            disconnected.append(ws)

    # Remove disconnected clients
    for ws in disconnected:
        state.websocket_clients.remove(ws)


async def broadcast_event(event: Event):
    """Broadcast event to all WebSocket clients"""
    for ws in state.websocket_clients:
        try:
            await ws.send_json({
                "type": "event",
                "event": event.dict() if hasattr(event, 'dict') else event.__dict__
            })
        except Exception:
            pass


# ==================== Main Entry Point ====================

def main():
    """Run the application"""
    logger.info("=" * 50)
    logger.info("NVR Security Dashboard")
    logger.info("=" * 50)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080,
        log_level="info",
        access_log=True
    )


if __name__ == "__main__":
    main()
