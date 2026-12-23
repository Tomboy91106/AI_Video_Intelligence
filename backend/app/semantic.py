"""Lazy Qwen2.5-VL semantic analysis for sampled video frames."""

import os
from pathlib import Path
from typing import Any

import cv2
from PIL import Image


_MODEL = None
_PROCESSOR = None
_DEVICE = None
_DTYPE = None


def _load_model():
    global _MODEL, _PROCESSOR, _DEVICE, _DTYPE
    if _MODEL is None:
        # Prefer Apple's integrated GPU explicitly when PyTorch exposes MPS.
        # Fall back to CPU on machines without MPS support.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        import torch

        model_id = os.getenv("QWEN_VL_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        _DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
        _DTYPE = torch.float16 if _DEVICE == "mps" else torch.float32
        print(f"[QWEN] Loading {model_id} from the local cache on {_DEVICE.upper()} ({_DTYPE})...", flush=True)
        torch.set_num_threads(min(2, torch.get_num_threads()))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=_DTYPE,
            low_cpu_mem_usage=True,
        )
        _MODEL.to(_DEVICE)
        _PROCESSOR = AutoProcessor.from_pretrained(model_id)
        print(f"[QWEN] Model and processor loaded on {_DEVICE.upper()}; ready for frame inference.", flush=True)
    return _MODEL, _PROCESSOR


def _sample_frames(video_path: Path, interval_seconds: float, max_frames: int) -> list[tuple[float, Image.Image]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The video could not be opened for semantic analysis.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0:
        capture.release()
        raise ValueError("The video does not contain a readable frame rate.")
    step = max(1, round(fps * interval_seconds))
    frames: list[tuple[float, Image.Image]] = []
    index = 0
    try:
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                frames.append((round(index / fps, 3), image))
            index += 1
    finally:
        capture.release()
    return frames


def analyze_video_semantics(video_path: Path, interval_seconds: float = 5.0, max_frames: int = 2, progress_callback=None) -> list[dict[str, Any]]:
    """Describe sampled frames with Qwen-VL and return timestamped evidence."""
    if progress_callback:
        progress_callback("qwen_loading", "Loading Qwen-VL from the local cache", 45)
    model, processor = _load_model()
    frames = _sample_frames(video_path, interval_seconds, max_frames)
    if progress_callback:
        progress_callback("qwen_sampling", f"Sampled {len(frames)} video frames", 55)
    print(f"[QWEN] Sampled {len(frames)} frame(s) every {interval_seconds:.1f}s from {video_path.name}.", flush=True)
    events: list[dict[str, Any]] = []

    import torch

    for frame_number, (timestamp, image) in enumerate(frames, start=1):
        if progress_callback:
            progress_callback("qwen_inference", f"Qwen-VL analyzing frame {frame_number}/{len(frames)} at {timestamp:.1f}s", 55 + int(frame_number / max(1, len(frames)) * 30))
        print(f"[QWEN] Inferring frame {frame_number}/{len(frames)} at {timestamp:.1f}s...", flush=True)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": (
                    "Analyze this surveillance frame conservatively. Describe only visible facts: "
                    "people, clothing when clear, objects, positions, and observable actions. "
                    "Do not identify real people, infer intent, or claim an action that is not visible. "
                    "Return one concise evidence description suitable for a timestamped investigation log."
                )},
            ],
        }]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
        inputs = inputs.to(_DEVICE)
        for key, value in inputs.items():
            if torch.is_floating_point(value):
                inputs[key] = value.to(dtype=_DTYPE)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=32)
        generated = generated[:, inputs.input_ids.shape[1]:]
        description = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()
        if description:
            print(f"[QWEN] Frame {frame_number}/{len(frames)} complete; semantic evidence captured.", flush=True)
            events.append({
                "event_type": "semantic_observation",
                "subject": "scene",
                "subject_label": "scene",
                "class_name": "semantic observation",
                "start_time_seconds": timestamp,
                "end_time_seconds": timestamp,
                "duration_seconds": 0.0,
                "description": description,
                "confidence": 0.6,
                "source": "qwen2.5-vl",
            })
        if progress_callback:
            progress_callback("qwen_inference", f"Finished semantic frame {frame_number}/{len(frames)}", 55 + int(frame_number / max(1, len(frames)) * 30))
    if progress_callback:
        progress_callback("qwen_complete", f"Qwen-VL produced {len(events)} semantic observation(s)", 88)
    print(f"[QWEN] Semantic extraction complete: {len(events)} observation(s).", flush=True)
    return events
