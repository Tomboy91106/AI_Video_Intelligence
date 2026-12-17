# GfGxOpenAI Video Intelligence

## Project goal

Build a prototype that lets a user upload a CCTV video, extracts useful observations about people, objects, and events, and answers questions with timestamps and supporting evidence.

## Scope

- The application accepts one video directly.
- Video splitting is a separate development/testing utility, not an application feature.
- Use temporary video-specific identities such as `person_1`; do not claim real-world identity.
- Answers must include timestamps and clearly communicate uncertainty.
- Prefer simple, explainable implementations suitable for a working demo.

## Development rules

- Keep frontend and backend responsibilities separate.
- Build in small, testable milestones.
- Do not add external services or API keys until they are needed.
- Record important architectural decisions in the README or project notes.
- Validate changes with focused tests or manual checks.

## Current milestones

1. Project foundation and documentation.
2. Basic upload and chat interface shell.
3. Video metadata and processing pipeline.
4. Detection, tracking, and event extraction.
5. Searchable evidence and timestamped answers.
