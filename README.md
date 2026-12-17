# GfGxOpenAI Video Intelligence

An AI-powered searchable video intelligence prototype for exploring CCTV footage through timestamped questions and evidence.

## Project layout

- `backend/` — API and video-processing services
- `frontend/` — user interface
- `testing_tools/` — utilities used only to prepare test clips
- `test_videos/` — local test media, excluded from version control
- `docs/` — architecture and development notes

## Development status

The project foundation is being created first. The initial application will focus on a simple upload-to-analysis-to-chat flow. The long-video splitter will remain separate and will only help us test different portions of longer footage quickly.
