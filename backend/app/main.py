"""FastAPI entry point for the first video-processing milestone."""

from pathlib import Path
from uuid import uuid4
import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from .chat import answer_question
from .detection import detect_video, track_video, write_annotated_video
from .evidence_store import load_evidence, save_evidence
from .events import build_events
from .search import EvidenceSearch
from .video_pipeline import prepare_video
from .profiles import PROFILES, get_profile
from .semantic import analyze_video_semantics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
UPLOAD_DIR = PROJECT_ROOT / "uploads"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
ANNOTATED_DIR = PROJECT_ROOT / "annotated"
UPLOAD_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)
ANNOTATED_DIR.mkdir(exist_ok=True)
PROGRESS: dict[str, dict] = {}

app = FastAPI(
    title="GfGxOpenAI Video Intelligence API",
    version="0.1.0",
    description="Initial upload and video metadata pipeline.",
)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:4173", "http://localhost:4173"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.mount("/media", StaticFiles(directory=str(ANNOTATED_DIR)), name="media")
app.mount("/evidence-files", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence-files")
evidence_search = EvidenceSearch(EVIDENCE_DIR)


class ChatRequest(BaseModel):
    question: str
    video_id: str | None = None
    profile: str = "quick_scan"
    evidence: list[dict] = []

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/profiles")
def profiles() -> dict:
    return {"profiles": PROFILES}


@app.get("/videos/{video_id}/progress")
def video_progress(video_id: str) -> dict:
    return PROGRESS.get(video_id, {"stage": "waiting", "message": "Waiting to start analysis", "percent": 0, "done": False})


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    evidence = request.evidence
    if request.video_id:
        evidence = load_evidence(EVIDENCE_DIR, request.video_id, request.profile)
        evidence = evidence_search.query(request.video_id, request.question, evidence)
    return answer_question(request.question, evidence)


@app.post("/videos/analyze")
def analyze_video(file: UploadFile = File(...)) -> dict:
    """Save one uploaded video and return metadata for the next pipeline stage."""
    original_name = Path(file.filename or "upload").name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    video_id = uuid4().hex
    destination = UPLOAD_DIR / f"{video_id}{extension}"
    with destination.open("wb") as output:
        shutil.copyfileobj(file.file, output)

    try:
        result = prepare_video(destination)
    except ValueError as error:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error

    result["video_id"] = video_id
    return result


@app.post("/videos/{video_id}/detect")
def detect_objects(video_id: str, interval_seconds: float = 1.0) -> dict:
    """Run YOLO on a previously uploaded video."""
    matches = list(UPLOAD_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video upload was not found.")
    if interval_seconds <= 0:
        raise HTTPException(status_code=400, detail="interval_seconds must be positive.")

    try:
        detections = detect_video(matches[0], interval_seconds=interval_seconds)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    save_evidence(EVIDENCE_DIR, video_id, detections)

    return {
        "video_id": video_id,
        "status": "detection_complete",
        "sample_interval_seconds": interval_seconds,
        "detection_count": len(detections),
        "detections": detections,
    }


@app.post("/videos/{video_id}/track")
def track_objects(video_id: str, interval_seconds: float = 1.0) -> dict:
    """Run YOLO plus ByteTrack on a previously uploaded video."""
    matches = list(UPLOAD_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video upload was not found.")
    if interval_seconds <= 0:
        raise HTTPException(status_code=400, detail="interval_seconds must be positive.")

    try:
        tracks = track_video(matches[0], interval_seconds=interval_seconds)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    save_evidence(EVIDENCE_DIR, video_id, tracks)
    return {
        "video_id": video_id,
        "status": "tracking_complete",
        "sample_interval_seconds": interval_seconds,
        "track_observation_count": len(tracks),
        "tracks": tracks,
    }


@app.post("/videos/{video_id}/process")
def process_video(video_id: str, interval_seconds: float | None = None, profile: str = "quick_scan", semantic_frames: int = 2) -> dict:
    """Run tracking, event extraction, storage, and indexing for one upload."""
    matches = list(UPLOAD_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video upload was not found.")
    if semantic_frames not in {2, 4, 6, 8, 12}:
        raise HTTPException(status_code=400, detail="semantic_frames must be 2, 4, 6, 8, or 12.")
    def update_progress(stage: str, message: str, percent: int, done: bool = False, error: str | None = None):
        PROGRESS[video_id] = {"stage": stage, "message": message, "percent": percent, "done": done, "error": error}

    update_progress("tracking", "Detecting people and objects with the selected profile", 10)
    try:
        selected = get_profile(profile)
        observations = track_video(
            matches[0],
            model_name=selected["detector"],
            interval_seconds=interval_seconds or selected["interval_seconds"],
            confidence_threshold=selected["confidence"],
            image_size=selected["image_size"],
        )
        update_progress("events", f"Built {len(observations)} timestamped detector observations", 38)
        events = build_events(observations)
        try:
            semantic_events = analyze_video_semantics(matches[0], interval_seconds=5.0, max_frames=semantic_frames, progress_callback=update_progress)
        except Exception:
            # A detector result is still useful if the optional local VLM cannot
            # run on a particular machine. Never discard the full analysis.
            print("[QWEN] Semantic extraction failed; continuing with detector evidence.", flush=True)
            update_progress("qwen_fallback", "Qwen-VL was unavailable; continuing with detector evidence", 88)
            semantic_events = []
        events.extend(semantic_events)
        events.sort(key=lambda event: event["start_time_seconds"])
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    save_evidence(EVIDENCE_DIR, video_id, events, profile=profile)
    evidence_filename = f"{video_id}/{profile}.json"
    update_progress("saving", "Saving evidence and generating the labelled video", 94)
    evidence_search.index(video_id, events)
    annotated_name = f"{video_id}.mp4"
    try:
        write_annotated_video(matches[0], ANNOTATED_DIR / annotated_name, observations)
    except ValueError:
        annotated_name = None
    update_progress("complete", f"Analysis complete with {len(events)} evidence events", 100, done=True)
    return {"video_id": video_id, "profile": profile, "profile_config": selected, "semantic_frames": semantic_frames, "status": "processed", "observation_count": len(observations), "event_count": len(events), "semantic_event_count": len(semantic_events), "evidence_file": evidence_filename, "evidence_url": f"/evidence-files/{evidence_filename}", "events": events, "observations": observations, "annotated_video": f"/media/{annotated_name}" if annotated_name else None}


@app.get("/videos/{video_id}/evidence")
def get_evidence(video_id: str) -> dict:
    return {"video_id": video_id, "events": load_evidence(EVIDENCE_DIR, video_id)}
