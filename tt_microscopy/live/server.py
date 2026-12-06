"""Lightweight local HTTP + SSE QC dashboard server (stdlib ``http.server``)."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from tt_microscopy.ax import (
    AX_SCHEMA_VERSION,
    EXIT_OK,
    build_next_actions,
    dumps_strict_json,
    evaluate_qc,
)
from tt_microscopy.live.dashboard import DASHBOARD_HTML
from tt_microscopy.live.pipeline import LiveSession
from tt_microscopy.live.render import (
    read_pick_coords,
    render_fft_power_spectrum_png,
    render_micrograph_png,
)


class LiveDashboardServer:
    """Serves the embedded QC dashboard and JSON/SSE control API for a ``LiveSession``."""

    def __init__(self, session: LiveSession, *, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.session = session
        self.host = host
        self.port = int(port)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        port = self._httpd.server_address[1] if self._httpd is not None else self.port
        return f"http://{self.host}:{port}"

    def start(self) -> str:
        """Start the HTTP server in a daemon thread and return its bound URL."""
        if self._httpd is not None:
            return self.url

        session = self.session

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # keep CLI stdout clean (critical for --json mode)

            def _send_bytes(
                self,
                status: int,
                content_type: str,
                body: bytes,
                *,
                cache_control: str = "no-store",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
                raw = dumps_strict_json(payload).encode("utf-8")
                self._send_bytes(int(status), "application/json; charset=utf-8", raw)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                    return data if isinstance(data, dict) else {}
                except json.JSONDecodeError:
                    return {}

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query or "")

                if path in ("/", "/index.html"):
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                    return
                if path == "/favicon.ico":
                    self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"", cache_control="public, max-age=86400")
                    return
                if path == "/api/status":
                    self._send_json(session.status_snapshot())
                    return
                if path == "/api/qc-verdict":
                    snap = session.status_snapshot()
                    verdict = evaluate_qc("live", snap, exit_code=EXIT_OK)
                    actions = build_next_actions("live", snap, exit_code=EXIT_OK)
                    self._send_json(
                        {
                            "ok": verdict["status"] != "fail",
                            "schema_version": AX_SCHEMA_VERSION,
                            "command": "live",
                            "qc_verdict": verdict,
                            "next_actions": actions,
                            "stats": snap.get("stats", {}),
                        }
                    )
                    return
                if path == "/api/movies":
                    self._send_json({"movies": session.store.list_movies(limit=100)})
                    return
                if path == "/api/exposures":
                    status_filter = (qs.get("status", ["all"])[0] or "all").strip().lower()
                    search = qs.get("q", [None])[0]
                    try:
                        limit = max(1, min(1000, int(qs.get("limit", ["200"])[0])))
                        offset = max(0, int(qs.get("offset", ["0"])[0]))
                    except ValueError:
                        self._send_json({"error": "Invalid limit or offset"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    rows, total = session.store.list_exposures(
                        status=status_filter,
                        limit=limit,
                        offset=offset,
                        search=search,
                    )
                    self._send_json(
                        {
                            "exposures": rows,
                            "total": total,
                            "limit": limit,
                            "offset": offset,
                            "status": status_filter,
                            "qc_criteria": session.config.qc.to_dict(),
                        }
                    )
                    return

                # Exposure sub-resources: /api/exposures/<movie_id>/image and /api/exposures/<movie_id>/picks
                if path.startswith("/api/exposures/") and (path.endswith("/image") or path.endswith("/picks")):
                    rel = path[len("/api/exposures/") :]
                    if rel.endswith("/image"):
                        movie_id = unquote(rel[: -len("/image")])
                        mode = (qs.get("mode", ["raw"])[0] or "raw").strip().lower()
                        movie = session.store.get_movie(movie_id)
                        if movie is None:
                            self._send_json({"error": f"Unknown exposure: {movie_id}"}, status=HTTPStatus.NOT_FOUND)
                            return
                        if mode == "denoised":
                            img_path = movie.get("denoised_path")
                        elif mode in ("raw", "fft"):
                            img_path = movie.get("micrograph_path")
                        else:
                            self._send_json({"error": f"Invalid image mode: {mode!r}"}, status=HTTPStatus.BAD_REQUEST)
                            return
                        if not img_path:
                            self._send_json(
                                {"error": f"No {mode} image available for {movie_id}"},
                                status=HTTPStatus.NOT_FOUND,
                            )
                            return
                        try:
                            if mode == "fft":
                                png = render_fft_power_spectrum_png(img_path, target_size=384)
                            else:
                                png = render_micrograph_png(img_path, target_size=512)
                        except FileNotFoundError:
                            self._send_json(
                                {"error": f"Image file missing on disk for {movie_id}"},
                                status=HTTPStatus.NOT_FOUND,
                            )
                            return
                        except Exception as exc:
                            self._send_json(
                                {"error": f"Failed to render {mode} image: {exc}"},
                                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                            )
                            return
                        self._send_bytes(
                            HTTPStatus.OK,
                            "image/png",
                            png,
                            cache_control="private, max-age=30",
                        )
                        return

                    if rel.endswith("/picks"):
                        movie_id = unquote(rel[: -len("/picks")])
                        movie = session.store.get_movie(movie_id)
                        if movie is None:
                            self._send_json({"error": f"Unknown exposure: {movie_id}"}, status=HTTPStatus.NOT_FOUND)
                            return
                        coords_path = movie.get("coords_path")
                        mic_path = movie.get("micrograph_path")
                        if not coords_path:
                            self._send_json({"movie_id": movie_id, "width": 0, "height": 0, "picks": []})
                            return
                        coords = read_pick_coords(coords_path, micrograph_path=mic_path)
                        self._send_json({"movie_id": movie_id, **coords})
                        return

                if path == "/api/classes":
                    gallery = session.class_gallery()
                    if "include_images=0" in (parsed.query or ""):
                        gallery = {
                            **gallery,
                            "classes": [
                                {k: v for k, v in cls.items() if k != "image_data_url"}
                                for cls in gallery.get("classes", [])
                            ],
                        }
                    self._send_json(gallery)
                    return
                if path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while not session._stop_event.is_set():
                            snap = dumps_strict_json(session.status_snapshot())
                            chunk = f"data: {snap}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            time.sleep(1.0)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                body = self._read_json_body()

                if path == "/api/control":
                    action = str(body.get("action", "")).strip().lower()
                    if action == "pause":
                        self._send_json({"status": "ok", **session.pause()})
                    elif action == "resume":
                        self._send_json({"status": "ok", **session.resume()})
                    elif action == "trigger_class2d":
                        self._send_json({"status": "ok", **session.trigger_class2d()})
                    elif action == "set_small_particle":
                        enabled = bool(body.get("enabled", True))
                        self._send_json({"status": "ok", **session.set_small_particle(enabled)})
                    else:
                        self._send_json(
                            {"status": "error", "error": f"Unknown control action: {action!r}"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                    return

                if path == "/api/qc-thresholds":
                    try:
                        res = session.update_qc_thresholds(body)
                    except (TypeError, ValueError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(res)
                    return

                if path.startswith("/api/exposures/") and path.endswith("/override"):
                    rel = path[len("/api/exposures/") : -len("/override")]
                    movie_id = unquote(rel)
                    override = body.get("override", "auto")
                    try:
                        res = session.set_movie_override(movie_id, override)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return
                    if res is None:
                        self._send_json({"ok": False, "error": f"Unknown exposure: {movie_id}"}, status=HTTPStatus.NOT_FOUND)
                        return
                    self._send_json(res)
                    return

                if path == "/api/classes/select":
                    min_score = body.get("min_score")
                    selected_ids = body.get("selected_ids")
                    try:
                        ms_val = float(min_score) if min_score is not None else None
                        ids_val = [int(x) for x in selected_ids] if selected_ids is not None else None
                    except (TypeError, ValueError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                        return
                    res = session.update_class_selection(min_score=ms_val, selected_ids=ids_val)
                    status = HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND
                    self._send_json(res, status=status)
                    return

                if path == "/api/export-star":
                    include_rejected = bool(body.get("include_rejected", False))
                    res = session.export_star(include_rejected=include_rejected)
                    self._send_json({"status": "ok", **res})
                    return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="live-http", daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
