"""Small, dependency-light first stage of the video processing pipeline."""

from dataclasses import asdict, dataclass
from pathlib import Path
import cv2


@dataclass
class VideoMetadata:
    filename: str
    path: str
    duration_seconds: float
    fps: float
    frame_count: int
    width: int
    height: int


def read_video_metadata(video_path: Path) -> VideoMetadata:
    """Read basic metadata without running detection or modifying the video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The uploaded file could not be opened as a video.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()

    duration = frame_count / fps if fps > 0 else 0.0
    return VideoMetadata(
        filename=video_path.name,
        path=str(video_path),
        duration_seconds=round(duration, 3),
        fps=round(fps, 3),
        frame_count=frame_count,
        width=width,
        height=height,
    )


def prepare_video(video_path: Path) -> dict:
    """Create the initial processing record for a video upload."""
    metadata = read_video_metadata(video_path)
    return {
        "status": "ready_for_analysis",
        "metadata": asdict(metadata),
        "next_stage": "frame_sampling_and_detection",
    }
