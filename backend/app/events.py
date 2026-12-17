"""Convert tracked observations into simple, explainable video events."""

from collections import defaultdict
from typing import Any


def _nearby(first: list[float], second: list[float]) -> bool:
    ax = (first[0] + first[2]) / 2
    ay = (first[1] + first[3]) / 2
    bx = (second[0] + second[2]) / 2
    by = (second[1] + second[3]) / 2
    distance = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    scale = max(first[3] - first[1], second[3] - second[1], 1)
    return distance <= scale * 1.25


def build_events(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        grouped[item["track_id"]].append(item)

    events = []
    for track_id, items in grouped.items():
        items.sort(key=lambda item: item["timestamp_seconds"])
        first = items[0]
        last = items[-1]
        # Clothing colour is intentionally not promoted to an identity label:
        # lighting, background pixels, and occlusion make that heuristic unreliable.
        subject_label = track_id
        duration = round(last["timestamp_seconds"] - first["timestamp_seconds"], 3)
        events.append({
            "event_type": "presence",
            "subject": track_id,
            "subject_label": subject_label,
            "class_name": first["class_name"],
            "start_time_seconds": first["timestamp_seconds"],
            "end_time_seconds": last["timestamp_seconds"],
            "duration_seconds": duration,
            "description": f"{subject_label} was visible from {first['timestamp_seconds']:.1f}s to {last['timestamp_seconds']:.1f}s.",
            "confidence": round(sum(item["confidence"] for item in items) / len(items), 4),
        })

    interactions: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_timestamp: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        if item["class_id"] == 0:
            by_timestamp[item["timestamp_seconds"]].append(item)
    for timestamp, people in by_timestamp.items():
        for index, first in enumerate(people):
            for second in people[index + 1:]:
                if _nearby(first["box"], second["box"]):
                    pair = tuple(sorted((first["track_id"], second["track_id"])))
                    interactions[pair].append(timestamp)
    for (first_id, second_id), timestamps in interactions.items():
        events.append({
            "event_type": "proximity",
            "subject": f"{first_id} and {second_id}",
            "subject_label": f"{first_id} and {second_id}",
            "class_name": "person interaction",
            "start_time_seconds": min(timestamps),
            "end_time_seconds": max(timestamps),
            "duration_seconds": round(max(timestamps) - min(timestamps), 3),
            "description": f"{first_id} and {second_id} were close together from {min(timestamps):.1f}s to {max(timestamps):.1f}s. This supports a possible meeting or interaction, but does not prove conversation.",
            "confidence": 0.5,
        })

    return sorted(events, key=lambda event: event["start_time_seconds"])
