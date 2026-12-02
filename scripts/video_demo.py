#!/usr/bin/env python3
"""Serve the local deepfake demo on 127.0.0.1."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.temporal.demo import VideoInputError, VideoScorer  # noqa: E402
from ffpp_dip.video.reader import VideoReadError  # noqa: E402

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class DemoHandler(BaseHTTPRequestHandler):
    scorer: VideoScorer

    def send_content(self, status: HTTPStatus, content: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status: HTTPStatus, data: dict) -> None:
        self.send_content(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self) -> None:
        asset = ASSETS.get(self.path)
        if asset is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        name, kind = asset
        self.send_content(HTTPStatus.OK, (REPO / "web" / name).read_bytes(), kind)

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "video/mp4":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Choose an MP4 video."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            size = 0
        if size <= 0:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Choose a non-empty MP4 video."})
            return
        if size > MAX_UPLOAD_BYTES:
            self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Choose a video under 100 MB."})
            return

        try:
            with TemporaryDirectory(prefix="ffpp-demo-") as directory:
                path = Path(directory) / "input.mp4"
                self.save_upload(path, size)
                result = self.scorer.analyze(path)
        except VideoInputError as exc:
            self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except (VideoReadError, cv2.error):
            self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "The video could not be decoded."})
        except TimeoutError:
            self.send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "The upload timed out. Try again."})
        else:
            self.send_json(HTTPStatus.OK, result)

    def save_upload(self, path: Path, size: int) -> None:
        self.connection.settimeout(30)
        with path.open("wb") as file:
            while size:
                chunk = self.rfile.read(min(size, 1024 * 1024))
                if not chunk:
                    raise VideoInputError("The video upload was incomplete.")
                file.write(chunk)
                size -= len(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        DemoHandler.scorer = VideoScorer()
    except FileNotFoundError:
        parser.exit(1, "Quick benchmark features are missing. Run preparation and extraction from the README first.\n")
    with HTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        print(f"Deepfake check at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
