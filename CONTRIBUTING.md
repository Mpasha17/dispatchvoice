# Contributing

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]" fastapi "uvicorn[standard]" python-multipart edge-tts mypy
sudo apt-get install -y ffmpeg   # or brew install ffmpeg
```

## Checks before a PR

```bash
ruff check .
mypy src/dispatchvoice/eval
pytest -q
python -m dispatchvoice.eval --mode text --gate
```

## Guidelines

- Keep the shared models in `dispatchvoice/models.py` backward compatible; the
  voice layer and eval suite depend on them.
- Memory changes: add or extend an eval scenario that would catch the
  regression (stale ETA, cancelled item, barge-in cut-off).
- Never commit secrets or `.env` files.
- Keep spoken replies short; they are read aloud to someone driving.
