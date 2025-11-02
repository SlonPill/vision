"""
Примеры базового использования NVR Dashboard компонентов.
"""
import sys
sys.path.append('..')

from nvr_dashboard.ai import FallDetector, FallDetectionConfig
from nvr_dashboard.camera import GStreamerBackend, VideoRecorder
from nvr_dashboard.core.models import StreamConfig, Camera, CameraStatus
import cv2
import numpy as np


def example_1_fall_detector():
    """Пример 1: Использование детектора падений"""
    print("=" * 50)
    print("Example 1: Fall Detector")
    print("=" * 50)

    # Создаем конфигурацию
    config = FallDetectionConfig(
        ratio_threshold=1.6,
        angle_threshold_deg=45.0,
        velocity_threshold=3.0,
        auto_calibrate=True
    )

    # Инициализируем детектор
    detector = FallDetector(config)
    print(f"✓ Detector initialized with config: {config}")

    # Симуляция pose data (в реальности из YOLO)
    fake_pose_data = {
        "detections": [
            {
                "track_id": 1,
                "bbox": (100, 200, 250, 500),  # standing
                "keypoints": np.random.rand(17, 3)
            }
        ]
    }

    # Детекция
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    events = detector.detect_fall(frame, fake_pose_data)

    print(f"✓ Detection completed. Events: {len(events)}")


def example_2_gstreamer_backend():
    """Пример 2: Подключение к RTSP потоку"""
    print("\n" + "=" * 50)
    print("Example 2: GStreamer Backend")
    print("=" * 50)

    # Создаем backend
    backend = GStreamerBackend()

    # Конфигурация потока
    stream_config = StreamConfig(
        width=1920,
        height=1080,
        fps=25,
        latency_ms=200
    )

    # ВАЖНО: Замените на ваш RTSP URL
    rtsp_url = "rtsp://admin:password@192.168.1.100:554/stream"

    try:
        # Попытка подключения
        print(f"Connecting to: {rtsp_url}")
        # backend.connect(rtsp_url, stream_config)
        # print("✓ Connected successfully")

        # Чтение кадров
        # frame = backend.read_frame()
        # if frame is not None:
        #     print(f"✓ Frame received: {frame.shape}")

        print("⚠ Skipped (requires actual RTSP stream)")

    except Exception as e:
        print(f"✗ Connection failed: {e}")

    finally:
        backend.disconnect()
        print("✓ Disconnected")


def example_3_video_recorder():
    """Пример 3: Запись видео с буферизацией"""
    print("\n" + "=" * 50)
    print("Example 3: Video Recorder")
    print("=" * 50)

    # Создаем recorder
    recorder = VideoRecorder(
        storage_path="./test_recordings",
        pre_buffer_seconds=5,
        post_buffer_seconds=10,
        fps=25
    )

    # Симулируем поток кадров
    print("Simulating video stream...")

    for i in range(150):  # 150 кадров = ~6 секунд при 25 FPS
        # Создаем тестовый кадр
        frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        cv2.putText(
            frame,
            f"Frame {i}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        # Обновляем пре-буфер
        recorder.update_pre_buffer(frame)

        # Симулируем событие на 50-м кадре
        if i == 50:
            print("📹 Starting recording (event detected)")
            recording_id = recorder.start_recording(
                camera_id="test_camera",
                event_id="fall_001"
            )

        # Если запись активна, записываем кадры
        if i >= 50 and i < 125:  # 3 секунды пост-буфера
            recorder.write_frame(recording_id, frame)

        # Остановка записи
        if i == 125:
            video_path = recorder.stop_recording(recording_id)
            print(f"✓ Recording saved: {video_path}")

    recorder.cleanup()
    print("✓ Recorder cleanup completed")


def example_4_camera_model():
    """Пример 4: Работа с моделями данных"""
    print("\n" + "=" * 50)
    print("Example 4: Data Models")
    print("=" * 50)

    # Создание камеры
    camera = Camera(
        id="cam001",
        name="Main Entrance",
        rtsp_url="rtsp://admin:password@192.168.1.100:554",
        location="1st Floor",
        group_id="entrances",
        status=CameraStatus.ONLINE,
        fall_detection_enabled=True,
        pre_record_seconds=5,
        post_record_seconds=10
    )

    print(f"Camera: {camera.name}")
    print(f"  ID: {camera.id}")
    print(f"  Location: {camera.location}")
    print(f"  Status: {camera.status}")
    print(f"  Fall Detection: {camera.fall_detection_enabled}")
    print(f"  Created: {camera.created_at}")


def example_5_exception_handling():
    """Пример 5: Обработка исключений"""
    print("\n" + "=" * 50)
    print("Example 5: Exception Handling")
    print("=" * 50)

    from nvr_dashboard.core.exceptions import (
        ConnectionError, StreamError, NVRException
    )

    backend = GStreamerBackend()

    try:
        # Попытка подключения к несуществующему потоку
        bad_url = "rtsp://invalid.url/stream"
        stream_config = StreamConfig()

        # backend.connect(bad_url, stream_config)

        raise ConnectionError(
            "Failed to connect",
            {"url": bad_url, "reason": "host not found"}
        )

    except ConnectionError as e:
        print(f"✓ Caught ConnectionError: {e.message}")
        print(f"  Details: {e.details}")

    except StreamError as e:
        print(f"Stream error: {e}")

    except NVRException as e:
        print(f"NVR error: {e}")

    finally:
        print("✓ Exception handling example completed")


def main():
    """Запуск всех примеров"""
    print("\n🚀 NVR Dashboard - Basic Usage Examples\n")

    example_1_fall_detector()
    example_2_gstreamer_backend()
    example_3_video_recorder()
    example_4_camera_model()
    example_5_exception_handling()

    print("\n✅ All examples completed!\n")


if __name__ == "__main__":
    main()
