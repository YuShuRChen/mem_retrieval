# graph-memory python service

Companion service for the `graph-memory` OpenClaw plugin. Owns the graph
construction and retrieval logic; the TypeScript plugin only handles host
hooks and prompt injection.

## Status

Phase 1: scaffold only. `/health` and `/retrieve` (placeholder) endpoints.
TS plugin does not call this service yet — that lands in phase 3.

## Run

```bash
cd python-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 18790
```

Keep this terminal open. Stop with Ctrl+C.

## Verify

In another terminal on the same host:

```bash
curl http://127.0.0.1:18790/health
# expected: {"status":"ok"}

curl -X POST http://127.0.0.1:18790/retrieve \
  -H 'content-type: application/json' \
  -d '{"prompt":"hello","k":3}'
# expected: {"message":"Python service alive", ...}
```
