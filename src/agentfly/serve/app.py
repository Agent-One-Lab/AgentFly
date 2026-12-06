"""The HTTP interface of an :class:`EpisodeService`.

- ``POST /v1/chat/completions``: the next response of an episode. The body is a chat-completions request plus
  ``episode_id`` (or the ``X-Episode-Id`` header). An unknown id starts an episode from this request.
- ``GET /v1/episodes/{id}/rows``: the finished episode's training rows (:mod:`.rows`), then it is released.
  With ``?directory=<path>`` the rows are written to ``<path>/<id>.npz`` (a directory both sides can reach) and the
  reply is ``{"path", "rows", "bytes"}``: rows with expert choices are hundreds of megabytes per episode.
- ``DELETE /v1/episodes/{id}``: give an episode up.
"""

import asyncio
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Response

from . import rows as row_format
from .episodes import EpisodeService


def write_file(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so that a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def create_app(service: EpisodeService) -> FastAPI:
    app = FastAPI(title="AgentFly episodes")

    @app.get("/health")
    async def health():
        service.release_abandoned()
        return {"episodes": len(service.episodes)}

    @app.post("/v1/chat/completions")
    async def next_response(request: Request):
        body = await request.json()
        key = body.get("episode_id") or request.headers.get("x-episode-id")
        if not key:
            raise HTTPException(400, "episode_id (or the X-Episode-Id header) is required")
        return await service.next_response(str(key), body)

    @app.get("/v1/episodes/{key}/rows")
    async def episode_rows(key: str, directory: Optional[str] = None):
        if key not in service.episodes:
            raise HTTPException(404, f"no episode {key}")
        try:
            rows = await service.rows(key)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e
        except Exception as e:  # noqa: BLE001 -- the harness must get an answer, not a dropped connection
            raise HTTPException(500, f"building the rows failed: {type(e).__name__}: {e}") from e
        data = await asyncio.to_thread(row_format.encode, rows)  # compression, off the event loop
        if directory is None:
            return Response(content=data, media_type="application/octet-stream")
        path = Path(directory) / f"{key}.npz"
        await asyncio.to_thread(write_file, path, data)
        return {"path": str(path), "rows": len(rows), "bytes": len(data)}

    @app.delete("/v1/episodes/{key}")
    async def release(key: str):
        return {"released": service.release(key)}

    return app
