"""Browser interface: chat (text or speech, any language), live map, camera, e-stop.

Instructions are processed one at a time by a worker thread; the STOP button bypasses the language
model.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import queue
import threading
import time
from contextlib import asynccontextmanager
from importlib import resources
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.websockets import WebSocketDisconnect

from ..config import ReLIConfig
from ..types import Event

log = logging.getLogger(__name__)


class Hub:
    """Fan-out of server events to every connected WebSocket (thread-safe publish)."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue] = set()

    def publish(self, message: dict[str, Any]) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fanout, message)

    def _fanout(self, message: dict[str, Any]) -> None:
        for q in list(self.clients):
            if q.qsize() < 500:  # drop messages for clients that stopped reading
                q.put_nowait(message)


def _data_url(image) -> str | None:
    import cv2

    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def create_app(cfg: ReLIConfig, system=None) -> FastAPI:
    from ..runtime import build_system
    from ..speech import build_transcriber

    hub = Hub()

    def on_event(e: Event) -> None:
        if e.kind == "response":
            hub.publish({"type": "response", "text": e.text, "language": e.language})
        elif e.kind == "image":
            url = _data_url(e.data)
            if url:
                hub.publish({"type": "image", "data": url})
        elif e.kind in ("plan", "status"):
            hub.publish({"type": e.kind, "data": e.data})

    if system is None:
        system = build_system(cfg, on_event)
    else:
        system.agent.on_event = on_event
    agent, robot, grounder = system.agent, system.robot, system.grounder
    transcriber = build_transcriber(cfg)
    inbox: queue.Queue[tuple[str, str | None]] = queue.Queue()
    stopping = threading.Event()

    def worker() -> None:
        while not stopping.is_set():
            try:
                text, language = inbox.get(timeout=0.2)
            except queue.Empty:
                continue
            agent.handle(text, language)

    def telemetry() -> None:
        last = None
        while not stopping.is_set():
            try:
                p = robot.pose()
                snap = (round(p.x, 3), round(p.y, 3), round(p.yaw_deg, 1))
                if snap != last:
                    last = snap
                    hub.publish({"type": "pose", "x": p.x, "y": p.y, "yaw": p.yaw_deg})
            except Exception:  # e.g. no odometry received yet
                pass
            time.sleep(0.1)

    @asynccontextmanager
    async def lifespan(_app):
        hub.loop = asyncio.get_running_loop()
        for target in (worker, telemetry):
            threading.Thread(target=target, daemon=True).start()
        try:
            yield
        finally:
            stopping.set()
            system.close()

    app = FastAPI(title="ReLI", lifespan=lifespan)

    @app.get("/")
    async def index() -> HTMLResponse:
        html = resources.files("reli.web").joinpath("static/index.html").read_text("utf-8")
        return HTMLResponse(html)

    @app.get("/api/info")
    async def info() -> dict:
        return {
            "robot": cfg.robot.name,
            "backend": cfg.robot.backend,
            "model": f"{cfg.llm.provider}:{cfg.llm.model}",
            "perception": cfg.perception.detector if grounder is not None else None,
            "camera": grounder is not None and grounder.frame() is not None,
            "speech": cfg.speech.backend,
            "language": cfg.language.fixed,
            "destinations": [
                {"key": k, "name": d.name or k, "x": d.x, "y": d.y}
                for k, d in cfg.destinations.items()
            ],
        }

    @app.post("/api/stop")
    async def stop() -> dict:
        agent.emergency_stop()
        return {"ok": True}

    @app.post("/api/transcribe")
    async def transcribe(
        audio: UploadFile = File(...),  # noqa: B008 - FastAPI idiom
        language: str | None = Form(None),
    ) -> dict:
        if transcriber is None:
            raise HTTPException(
                400, "speech.backend is 'browser'; recognise speech in the browser instead"
            )
        data = await audio.read()
        result = await asyncio.to_thread(
            transcriber.transcribe, data, audio.filename or "speech.webm", language or None
        )
        return {"text": result.text, "language": result.language}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        q: asyncio.Queue = asyncio.Queue()
        hub.clients.add(q)

        async def pump() -> None:
            while True:
                await socket.send_text(json.dumps(await q.get(), ensure_ascii=False))

        task = asyncio.create_task(pump())
        try:
            while True:
                msg = json.loads(await socket.receive_text())
                if msg.get("type") == "stop":
                    agent.emergency_stop()
                elif msg.get("type") == "user_input":
                    text = str(msg.get("text", "")).strip()
                    if text:
                        hub.publish({"type": "user", "text": text})
                        inbox.put((text, msg.get("language") or None))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()
            hub.clients.discard(q)

    @app.get("/video")
    async def video() -> StreamingResponse:
        if grounder is None or grounder.frame() is None:
            raise HTTPException(404, "no camera")
        import cv2

        period = 1.0 / cfg.web.video_fps
        refresh = 1.0 / cfg.web.detection_refresh_hz

        def frames():
            objects, last = [], 0.0
            while not stopping.is_set():
                frame = grounder.frame()
                if frame is not None:
                    if cfg.web.overlay_detections and time.monotonic() - last > refresh:
                        try:
                            objects = grounder.observe(None).objects
                        except Exception:  # the video stream must keep running
                            log.exception("Overlay detection failed")
                        last = time.monotonic()
                    if objects:
                        frame = grounder.annotate(frame, objects)
                    ok, jpg = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.web.jpeg_quality]
                    )
                    if ok:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                        )
                time.sleep(period)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    app.state.hub = hub
    app.state.system = system
    return app


def serve(cfg: ReLIConfig) -> None:
    import uvicorn

    app = create_app(cfg)
    log.info("Open http://%s:%d", cfg.web.host, cfg.web.port)
    uvicorn.run(app, host=cfg.web.host, port=cfg.web.port, log_level="warning")
