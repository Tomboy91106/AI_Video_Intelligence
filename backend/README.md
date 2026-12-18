# Backend

## Run locally

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs` to upload a video through the API interface.

The current prototype accepts one video, tracks temporary people/object IDs with an appearance-aware tracker, creates timestamped presence events, indexes events for search, and answers questions through the chat API.

## Detection flow

1. Upload a video through `POST /videos/analyze`.
2. Copy the returned `video_id`.
3. Call `POST /videos/{video_id}/detect`.
4. Review detected class names, confidence scores, bounding boxes, and timestamps.

For the complete pipeline, call `POST /videos/{video_id}/process`. This runs tracking, event generation, evidence storage, search indexing, and labelled overlay generation. Use `GET /profiles` to inspect available modes, or pass `?profile=quick_scan`, `?profile=crowded_scene`, or `?profile=people_identity` to select one.

The first run may download the YOLO model selected in `detection.py`.

The testing-only splitter is separate from the application:

```bash
python testing_tools/split_video.py source.mp4 test_videos --minutes 30
```

## Chat API

The chat endpoint is `POST /chat` and accepts a question plus extracted evidence. Set `GROQ_API_KEY` in the environment to enable Groq answers. Without it, the endpoint returns a clear configuration response so the interface can still be developed safely.
