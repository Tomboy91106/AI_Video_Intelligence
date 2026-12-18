"""Simple JSON evidence storage for the prototype."""

import json
from pathlib import Path
from typing import Any


def save_evidence(directory: Path, video_id: str, detections: list[dict[str, Any]], profile: str | None = None) -> None:
    directory.mkdir(exist_ok=True)
    target = directory / f"{video_id}.json" if not profile else directory / video_id / f"{profile}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(detections, indent=2), encoding="utf-8")


def load_evidence(directory: Path, video_id: str, profile: str | None = None) -> list[dict[str, Any]]:
    target = directory / f"{video_id}.json" if not profile else directory / video_id / f"{profile}.json"
    if profile and not target.exists():
        target = directory / f"{video_id}.json"
    if not target.exists():
        return []
    return json.loads(target.read_text(encoding="utf-8"))
