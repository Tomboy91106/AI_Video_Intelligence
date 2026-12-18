"""Named analysis profiles exposed to the UI."""

PROFILES = {
    "quick_scan": {
        "label": "Quick Scan",
        "description": "Fast baseline analysis for clear, short clips.",
        "detector": "yolo11n.pt",
        "tracker": "botsort_reid.yaml",
        "confidence": 0.35,
        "image_size": 640,
        "interval_seconds": 1.0,
        "available": True,
        "speed": "Fast",
        "detail": "Baseline",
    },
    "crowded_scene": {
        "label": "Crowded Scene",
        "description": "Higher-resolution detection for distant or partially occluded people.",
        "detector": "yolo11s.pt",
        "tracker": "botsort_reid.yaml",
        "confidence": 0.25,
        "image_size": 960,
        "interval_seconds": 0.5,
        "available": True,
        "speed": "Medium",
        "detail": "High",
    },
    "people_identity": {
        "label": "People Identity",
        "description": "Prioritises stable person tracks and re-identification.",
        "detector": "yolo11s.pt",
        "tracker": "botsort_reid.yaml",
        "confidence": 0.25,
        "image_size": 960,
        "interval_seconds": 0.5,
        "available": True,
        "speed": "Medium",
        "detail": "Identity-focused",
    },
    "object_search": {
        "label": "Object Search",
        "description": "Reserved for open-vocabulary object prompts such as bags or vehicles.",
        "detector": "grounding-dino",
        "available": False,
    },
    "semantic_investigation": {
        "label": "Semantic Investigation",
        "description": "Reserved for vision-language action and appearance descriptions.",
        "detector": "qwen-vl",
        "available": False,
    },
}


def get_profile(name: str) -> dict:
    if name not in PROFILES:
        raise ValueError(f"Unknown analysis profile: {name}")
    profile = PROFILES[name]
    if not profile.get("available"):
        raise ValueError(f"{profile['label']} is not installed in this prototype yet.")
    return profile
