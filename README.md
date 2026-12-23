# AI Video Intelligence — TraceVision

> **Final version:** The completed TraceVision implementation is available on the [`v3` branch](https://github.com/Tomboy91106/AI_Video_Intelligence/tree/v3).
>
> If you have opened the default `main` branch, switch to `v3` for the final demo and submission version, or merge the open `v3` pull request into `main`.

## Branch guide

| Branch | Purpose |
|---|---|
| `main` | Repository landing page and project overview |
| `v2` | Stable baseline with Quick Scan and People Identity analysis profiles |
| `v3` | Final TraceVision version with Qwen2.5-VL semantic evidence, Groq question answering, structured evidence, labelled video overlays, investigation history, and 2–12 frame semantic coverage options |

The final model stack in `v3` is YOLO + BoT-SORT for visual tracking, Qwen2.5-VL for scene understanding, and Groq for natural-language evidence queries.

An AI-powered searchable video intelligence prototype for exploring CCTV footage through timestamped questions and evidence.

## Project layout

- `backend/` — API and video-processing services
- `frontend/` — user interface
- `testing_tools/` — utilities used only to prepare test clips
- `test_videos/` — local test media, excluded from version control
- `docs/` — architecture and development notes

## Development status

The project foundation is being created first. The initial application will focus on a simple upload-to-analysis-to-chat flow. The long-video splitter will remain separate and will only help us test different portions of longer footage quickly.
