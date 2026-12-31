# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Local OBS Browser Source. Audio has its own connection and never waits on JPEG delivery."""
import asyncio
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse


def _local(request):
    if not request.client or request.client.host not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return False
    if request.url.hostname not in ("localhost", "127.0.0.1", "::1"):
        return False
    if any(key in request.headers for key in ("forwarded", "x-forwarded-for", "x-forwarded-host")):
        return False
    if request.scope["type"] == "websocket":
        try:
            origin = urlsplit(request.headers.get("origin", ""))
        except ValueError:
            return False
        return origin.scheme == ("https" if request.url.scheme == "wss" else "http") and origin.netloc == request.url.netloc
    return True


def install_obs_routes(app, prefix, login_check, signed_in, source, send_frames):
    base = f"{prefix}/wangp_obs"

    @app.get(base, dependencies=[Depends(login_check)])
    def page(request: Request):
        if not _local(request):
            raise HTTPException(403, "Use the loopback address of this WanGP server.")
        return FileResponse(Path(__file__).parents[1] / "gradio" / "live_obs.html", media_type="text/html",
                            headers={"Cache-Control": "no-store", "Content-Security-Policy": "frame-ancestors 'none'"})

    @app.websocket(base + "/video/{stream_id}")
    async def video(socket: WebSocket, stream_id: str):
        live = source()
        if not _local(socket) or live is None or live.id != stream_id:
            await socket.close(code=1008)
            return
        # OBS follows the PCM clock in the page. Bypass gallery playout delays.
        await send_frames(socket, ((t, jpeg) for t, jpeg, _, _ in live.frames(start=0)))

    @app.websocket(base + "/audio")
    async def audio(socket: WebSocket):
        if not _local(socket) or not signed_in(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            # A source can be added before Generate and kept across sessions.
            waiting = False
            while True:
                live = source()
                if live is not None and not live._ended:
                    break
                waiting = True
                try:
                    await asyncio.wait_for(socket.receive(), timeout=.2)
                    return
                except asyncio.TimeoutError:
                    pass
            track = live.timed
            cursor = 0 if waiting else max(0, track.samples - round(track.obs_delay * track.rate))
            if socket.query_params.get("resume") == live.id:
                try:
                    cursor = min(track.samples, max(0, int(socket.query_params.get("sample", "0"))))
                except ValueError:
                    await socket.close(code=1008)
                    return
            await socket.send_json(dict(id=live.id, rate=track.rate, sample=cursor,
                                        delay=track.obs_delay, portrait=1 / track.fps))
            while True:
                ended = live._ended
                packet = track.read_pcm(cursor, 4096)
                if packet:
                    await socket.send_bytes(packet)
                    cursor += len(packet) // 4
                elif ended:
                    await socket.send_json({"end": cursor})
                    await socket.close()
                    return
                else:
                    await asyncio.sleep(.01)
        except (WebSocketDisconnect, OSError):
            pass
