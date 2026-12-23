# AI Video Intelligence — TraceVision

TraceVision is an AI-powered searchable video intelligence prototype for CCTV and surveillance footage. It turns a video into timestamped evidence that can be explored through a natural-language chat interface.

Instead of manually watching an entire recording, an investigator can ask questions such as:

- How many people were detected?
- List every person and their visible time range.
- When did person_2 leave?
- Who was close to person_1?
- What was happening at 10 seconds?

Every answer is grounded in extracted evidence and includes timestamps for manual verification.

## What it does

1. Uploads a video and creates a local investigation session.
2. Detects people and objects using YOLO.
3. Tracks temporary video-local IDs with an appearance-aware BoT-SORT tracker.
4. Converts detections into presence and proximity events.
5. Uses Qwen2.5-VL to describe sampled scenes, visible clothing, objects, positions, and observable actions.
6. Stores timestamped evidence as JSON internally.
7. Uses Groq for natural-language question answering over the evidence.
8. Generates a labelled video overlay so every detected ID can be checked against the original footage.

## Main features

- ChatGPT-style scrollable investigation interface
- Light and dark mode
- Multiple investigations with lightweight browser-side chat history
- Quick Scan for fast baseline analysis
- People Identity for stronger person tracking and continuity
- Qwen-VL semantic scene descriptions
- Groq-powered evidence-grounded answers
- Optional ChromaDB/BGE-small semantic retrieval with a local lexical fallback
- Timestamped evidence for manual review
- Labelled video playback with person and object boxes
- Live processing activity and Qwen progress updates
- Selectable semantic coverage:
  - Fast — 2 frames
  - Balanced — 4 frames
  - Thorough — 6 frames
  - Deep — 8 frames, slower
  - Maximum coverage — 12 frames, slowest

More semantic frames improve temporal coverage, but they increase processing time. The default is intentionally set to 2 frames so the prototype remains responsive on modest hardware.

## Architecture

```text
Video upload
    ↓
YOLO detection + BoT-SORT tracking
    ↓
Timestamped presence, object, and proximity events
    ↓
Qwen2.5-VL sampled-frame scene observations
    ↓
Evidence JSON + labelled video overlay + optional vector index
    ↓
Natural-language question
    ↓
Evidence retrieval → Groq answer with timestamps
```

## Technology stack

- Frontend: HTML, CSS, and browser JavaScript
- API: FastAPI and Uvicorn
- Detection: Ultralytics YOLO
- Tracking: BoT-SORT with appearance-aware configuration
- Vision-language analysis: `Qwen/Qwen2.5-VL-3B-Instruct`
- Question answering: Groq API
- Retrieval: ChromaDB with `BAAI/bge-small-en-v1.5` when available
- Video processing: OpenCV

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py              FastAPI endpoints and processing pipeline
│   │   ├── detection.py         YOLO detection, tracking, and video overlay
│   │   ├── semantic.py          Qwen2.5-VL scene analysis
│   │   ├── chat.py              Evidence-grounded question answering
│   │   ├── events.py            Presence and proximity event generation
│   │   ├── search.py            ChromaDB and lexical evidence retrieval
│   │   └── profiles.py          Analysis profile definitions
│   └── requirements.txt
├── frontend/
│   └── index.html               TraceVision interface
├── docs/                        Architecture and development notes
├── testing_tools/               Utilities for preparing test clips
└── test_videos/                 Local test media, not committed
```

## Local setup

### 1. Configure the backend

From the project root:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Create a `.env` file in the project root. Do not commit this file:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_available_groq_model
QWEN_VL_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
```

`GROQ_MODEL` must be a model available to the Groq account being used. The Qwen model weights may be downloaded and cached the first time semantic analysis runs.

### 2. Start the API

Keep the virtual environment active and run:

```bash
uvicorn app.main:app --reload --port 8000
```

The API health check is available at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health), and interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 3. Start the frontend

Open a second terminal from the project root:

```bash
python3 -m http.server 4173 --directory frontend
```

Then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

## Tests

The repository includes lightweight tests for the deterministic evidence and chat logic. They do not download Qwen, call Groq, or process a video:

```bash
PYTHONPATH=backend python -m unittest discover -s tests -v
```

The full video pipeline should still be verified manually with a short CCTV clip because detector and vision-language accuracy depends on the footage, hardware, and selected frame setting.

## Using TraceVision

1. Click **Choose video** and select a CCTV clip.
2. Click **Upload video** if it was not uploaded automatically.
3. Select **Quick Scan** or **People Identity**.
4. Select a semantic accuracy level. Start with **Fast — 2 frames**.
5. Click **Analyze video**.
6. Watch the live activity panel while detection, tracking, Qwen analysis, and evidence storage run.
7. Review the extracted evidence and labelled video overlay.
8. Ask questions in the chat panel. Answers include evidence timestamps whenever available.

Changing the analysis profile or semantic frame setting clears the current analysis. Run the analysis again to generate evidence for the new settings.

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check whether the API is running |
| `GET /profiles` | List available analysis profiles |
| `POST /videos/analyze` | Upload a video and read metadata |
| `POST /videos/{video_id}/process` | Run tracking, Qwen analysis, evidence creation, and overlay generation |
| `GET /videos/{video_id}/progress` | Read live processing progress |
| `GET /videos/{video_id}/evidence` | Read saved evidence for a video |
| `POST /chat` | Ask a question about extracted evidence |

The processing endpoint accepts `profile=quick_scan` or `profile=people_identity` and `semantic_frames=2`, `4`, `6`, `8`, or `12`.

## Testing longer videos

The application accepts video files directly. The video splitter is a separate testing utility and is not part of the normal investigation workflow. It can create shorter clips from a long recording so the pipeline can be tested quickly:

```bash
python testing_tools/split_video.py source.mp4 test_videos --minutes 30
```

For a demo, short clips are recommended because Qwen semantic analysis and frame-by-frame tracking are computationally expensive.

## Important limitations

TraceVision is a research/demo prototype, not a forensic identification system.

- `person_1`, `person_2`, and similar labels are temporary video-local tracker IDs, not real identities.
- A tracker count is not a guaranteed headcount. Occlusion, blur, distance, and missed detections can cause undercounting or ID changes.
- Clothing-color cues are approximate and can be affected by lighting, compression, and background colors.
- Qwen descriptions are observations, not proof of intent or conversation.
- Proximity supports a possible interaction; it does not prove that people spoke or met.
- Important findings must be checked against the original footage and labelled overlay.
- Long videos and high frame settings require more processing time and memory.

## Privacy and responsible use

Use footage only when you have permission and a legitimate purpose. Keep uploaded videos, generated evidence, and API credentials local and secure. Do not treat model outputs as the sole basis for law-enforcement, employment, medical, or other high-impact decisions.

## Status

TraceVision is an actively developed prototype focused on searchable CCTV evidence, timestamped investigation support, and transparent human verification.
