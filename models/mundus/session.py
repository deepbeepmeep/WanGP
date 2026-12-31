# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A local browser session for one active progressive generation. Only the generation thread uses torch."""
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
from time import monotonic
from urllib.parse import urlsplit
import webbrowser

from tqdm import tqdm
from shared.utils.phase_progress import check_abort
from .patches import Pose
from .prediction import Plan, Predictor

VENDOR = Path(__file__).resolve().parents[2] / "shared/gradio/vendor/spark"


class Session:
    def __init__(self, path, distance, port=0, world=None):
        self.path = Path(path)
        self.distance = distance
        self.condition = threading.Condition()
        self.pending = None
        self.queued = self.current = None
        self.world = world
        self.predictor = Predictor(distance)
        self.camera = Pose((0., 0., 0.), 0., 0.)
        self.last_target = None
        self.busy = False
        self.closing = False
        self.patches = []
        self.full = False
        self.count = 0
        self.message = "Walk to a New View"
        self.last_seen = monotonic()
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.port = port

    def request(self, data):
        with self.condition:
            self.last_seen = monotonic()
            if data.get("finish") is True:
                self.closing = True
                self.pending = self.queued = None
            elif not self.closing:
                camera = Pose.parse(data, self.distance, self.camera.position)
                self.camera = camera
                if data.get("track") is True:
                    automatic = data.get("auto") is True
                    plan = self.predictor.track(camera, float(data["time"]), automatic)
                    if self.queued is not None and self.queued.manual:
                        return
                    if not automatic:
                        self.pending = self.queued = None
                    if self.full or plan is None:
                        return
                    if self.predictor.close(self.last_target, plan.target):
                        self.pending = self.queued = None
                        return
                else:
                    if self.full:
                        raise ValueError("Scene is full")
                    plan = Plan(camera, camera, 0., manual=True)
                self.queued, self.pending = plan, plan.target
            self.condition.notify_all()

    def status(self, text):
        with self.condition:
            self.message = text

    def redirected(self):
        """Only discard speculative work when there is a concrete replacement."""
        with self.condition:
            if self.current is None or self.current.manual or self.queued is None:
                return False
            a, b = self.current.target, self.queued.target
            return (self.queued.manual or math.dist(a.position, b.position) > self.distance
                    or abs(math.remainder(a.yaw - b.yaw, 2 * math.pi)) > 1.15)

    def publish(self, payload, message, full=False, duration=None):
        with self.condition:
            if payload is not None:
                if self.world is None:
                    self.patches.append(payload)
                self.count += 1
                if duration is not None:
                    self.predictor.observe(duration)
            if full:
                self.full = True
                self.pending = self.queued = None
            self.message = message
            self.busy = False

    def state(self):
        with self.condition:
            self.last_seen = monotonic()
            pages = self.world.nearby(self.camera.position) if self.world else list(range(self.count))
            return dict(count=self.count, message=self.message, pending=self.pending is not None,
                        busy=self.busy, closing=self.closing, limit=self.count if self.full else None, full=self.full,
                        pages=pages, lead=self.current.lead if self.current and self.busy else 0.)

    def take_plan(self):
        """Claim the latest request on the generation thread, without blocking gallery actions."""
        with self.condition:
            if self.pending is None:
                return None
            self.pending = None
            self.current, self.queued = self.queued, None
            self.last_target = self.current.target
            self.busy = True
            return self.current

    def next(self):
        while True:
            check_abort()
            with self.condition:
                if self.closing or monotonic() - self.last_seen > 120:
                    return None
                plan = self.take_plan()
                if plan is not None:
                    return plan.target
                self.condition.wait(.2)

    def __enter__(self):
        from shared.gradio.strip_gallery import MeshGallery

        self.html = Path(__file__).with_name("walk.html").read_bytes()
        self.viewer = MeshGallery.get_viewer_javascript(self.prefix + "vendor/").encode()
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.server.session = self
        self.host = f"127.0.0.1:{self.server.server_port}"
        self.url = "http://" + self.host + self.prefix
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        self.thread.start()
        self.last_seen = monotonic()
        tqdm.write(f"Mundus Live Viewer - {self.url}")
        try:
            webbrowser.open(self.url, new=2)
        except webbrowser.Error:
            tqdm.write("Open the Mundus Live Viewer link in a local browser.")
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.server.session = None
        self.patches.clear()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def route(self):
        session = self.server.session
        path = urlsplit(self.path).path
        if session is None or self.headers.get("Host") != session.host or not path.startswith(session.prefix):
            return None
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return None
        return path[len(session.prefix):]

    def respond(self, payload, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_GET(self):
        route = self.route()
        s = self.server.session
        if route is None:
            return self.send_error(404)
        if route == "":
            return self.respond(s.html, "text/html; charset=utf-8")
        if route == "gallery.js":
            return self.respond(s.viewer, "text/javascript; charset=utf-8")
        if route.startswith("vendor/spark/"):
            name = route[len("vendor/spark/"):]
            if name in {"spark.module.min.js", "three.module.js", "three.core.js", "OrbitControls.js", "Pass.js"}:
                return self.respond((VENDOR / name).read_bytes(), "text/javascript")
        if route == "base.ply":
            source = s.world.base_source() if s.world else s.path
            return self.respond(source if isinstance(source, bytes) else source.read_bytes(), "application/octet-stream")
        if route == "state":
            return self.respond(json.dumps(s.state()).encode())
        if route.startswith("patch/"):
            key = route[6:]
            if key.isascii() and key.isdigit() and len(key) <= 10:
                with s.condition:
                    if s.world:
                        data = s.world.payload(int(key)) if int(key) < len(s.world.pages) else None
                    else:
                        data = s.patches[int(key)] if int(key) < len(s.patches) else None
                if data:
                    return self.respond(data, "application/octet-stream")
        self.send_error(404)

    def do_POST(self):
        s = self.server.session
        if self.route() != "request" or self.headers.get("Origin") != "http://" + s.host:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 1 <= length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError
            s.request(data)
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
            return self.respond(b'{"error":"Move closer to the scene and try again."}', code=400)
        self.respond(json.dumps(s.state()).encode() if data.get("track") else b'{"ok":true}')
