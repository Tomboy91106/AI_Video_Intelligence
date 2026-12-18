"""Frame sampling and YOLO object detection for uploaded videos."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


TRACKER_CONFIG = str(Path(__file__).with_name("botsort_reid.yaml"))


@dataclass
class Detection:
    timestamp_seconds: float
    class_id: int
    class_name: str
    confidence: float
    box: list[float]


def estimate_appearance(frame, box: list[float], class_id: int) -> str | None:
    """Return a coarse, explainable appearance cue for person crops."""
    if class_id != 0:
        return None
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in box]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1 + (y2 - y1) // 4 : y1 + (y2 - y1) * 3 // 5, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())
    hue = float(hsv[:, :, 0].mean())
    value = float(hsv[:, :, 2].mean())
    if saturation < 35:
        return "dark clothing" if value < 105 else "light clothing"
    if hue < 10 or hue >= 170:
        return "red/pink clothing"
    if hue < 25:
        return "orange/brown clothing"
    if hue < 40:
        return "yellow clothing"
    if hue < 85:
        return "green clothing"
    if hue < 135:
        return "blue clothing"
    return "purple clothing"


def sample_video_frames(video_path: Path, interval_seconds: float = 1.0):
    """Yield one frame approximately every interval_seconds."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The video could not be opened.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0:
        capture.release()
        raise ValueError("The video does not contain a readable frame rate.")

    frame_step = max(1, round(fps * interval_seconds))
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step == 0:
                yield frame_index / fps, frame
            frame_index += 1
    finally:
        capture.release()


def detect_video(
    video_path: Path,
    model_name: str = "yolo11n.pt",
    interval_seconds: float = 1.0,
    confidence_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """Detect objects in sampled frames and return JSON-friendly results."""
    model = YOLO(model_name)
    detections: list[dict[str, Any]] = []

    for timestamp, frame in sample_video_frames(video_path, interval_seconds):
        results = model.predict(
            source=frame,
            conf=confidence_threshold,
            verbose=False,
        )
        result = results[0]
        names = result.names
        if result.boxes is None:
            continue

        for box, confidence, class_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
        ):
            numeric_class_id = int(class_id)
            detection = Detection(
                timestamp_seconds=round(timestamp, 3),
                class_id=numeric_class_id,
                class_name=str(names[numeric_class_id]),
                confidence=round(float(confidence), 4),
                box=[round(float(value), 2) for value in box],
            )
            detections.append(asdict(detection))

    return detections


def track_video(
    video_path: Path,
    model_name: str = "yolo11s.pt",
    interval_seconds: float = 1.0,
    confidence_threshold: float = 0.25,
    image_size: int = 960,
    tracker_config: str | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO with appearance-aware tracking and return compact video-local IDs."""
    model = YOLO(model_name)
    tracked: list[dict[str, Any]] = []

    for timestamp, frame in sample_video_frames(video_path, interval_seconds):
        results = model.track(
            source=frame,
            conf=confidence_threshold,
            imgsz=image_size,
            persist=True,
            tracker=tracker_config or TRACKER_CONFIG,
            verbose=False,
        )
        result = results[0]
        if result.boxes is None or result.boxes.id is None:
            continue

        names = result.names
        for box, confidence, class_id, track_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            result.boxes.id.tolist(),
        ):
            numeric_class_id = int(class_id)
            tracked.append(
                {
                    "timestamp_seconds": round(timestamp, 3),
                    "track_id": f"person_{int(track_id)}" if numeric_class_id == 0 else f"object_{int(track_id)}",
                    "class_id": numeric_class_id,
                    "class_name": str(names[numeric_class_id]),
                    "confidence": round(float(confidence), 4),
                    "box": [round(float(value), 2) for value in box],
                    "appearance": estimate_appearance(frame, box, numeric_class_id),
                }
            )

    # Ultralytics IDs are global tracker counters and can jump after lost tracks.
    # Remap them to compact, video-local labels so the evidence stays readable.
    id_map: dict[str, str] = {}
    next_ids = {"person": 1, "object": 1}
    for item in tracked:
        raw_id = item["track_id"]
        prefix = "person" if item["class_id"] == 0 else "object"
        if raw_id not in id_map:
            id_map[raw_id] = f"{prefix}_{next_ids[prefix]}"
            next_ids[prefix] += 1
        item["track_id"] = id_map[raw_id]
    return tracked


def write_annotated_video(video_path: Path, output_path: Path, observations: list[dict[str, Any]]) -> None:
    """Render ByteTrack IDs and boxes over the original footage for verification."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The video could not be opened for annotation.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError("The annotated video could not be created.")

    observations = sorted(observations, key=lambda item: item["timestamp_seconds"])
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index / fps
            visible = [item for item in observations if abs(item["timestamp_seconds"] - timestamp) <= 0.5]
            for item in visible:
                x1, y1, x2, y2 = [int(value) for value in item["box"]]
                color = (255, 80, 190) if item["class_id"] == 0 else (40, 210, 80)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = item["track_id"]
                (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - text_height - baseline - 4)), (x1 + text_width + 6, y1), color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
            writer.write(frame)
            index += 1
    finally:
        capture.release()
        writer.release()
