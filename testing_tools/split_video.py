"""Development-only utility for creating test clips from a long source video."""

import argparse
from pathlib import Path
import cv2


def split_video(source: Path, output: Path, minutes: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or fps <= 0:
        raise ValueError("Could not read the source video.")

    frames_per_part = int(fps * minutes * 60)
    part = 1
    writer = None
    for frame_index in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % frames_per_part == 0:
            if writer:
                writer.release()
            target = output / f"{source.stem}_part_{part:03d}.mp4"
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            part += 1
        writer.write(frame)
    if writer:
        writer.release()
    capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    split_video(args.source, args.output, args.minutes)
