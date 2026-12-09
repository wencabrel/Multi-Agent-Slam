"""Local server for the 3D multi-session viewer (browser front end in core/visualization/web/).

Design: docs/design/realtime_viewer.md

It serves two folders under one address: the web app at `/` and the scene written by scripts/viewer/build_scene.py (+ scripts/viewer/extract_camera.py) at `/data/`.  Nothing is computed here: the
viewer replays the recorded run at the recorded speed (1x = sensor rate) from the exported results, and says so on screen.  The LiDAR reference is shown for display and scoring only.

usage (repo root): PYTHONPATH=. python -m core.visualization.realtime_viewer --scene outputs/viewer/canteen [--port 8765]
"""

from __future__ import annotations

import argparse
import functools
import json
import http.server
import socketserver
import urllib.parse
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"


class _Handler(http.server.SimpleHTTPRequestHandler):
    """static files with the scene folder mounted at /data/, no caching, quiet log"""

    def __init__(self, *args, scene: Path, **kw):
        self._scene = scene
        super().__init__(*args, directory=str(WEB_DIR), **kw)

    def translate_path(self, path: str) -> str:
        clean = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        if clean.startswith("/data/"):
            rel = Path(clean[len("/data/") :])
            target = (self._scene / rel).resolve()
            if self._scene.resolve() not in target.parents and target != self._scene.resolve():
                return str(WEB_DIR / "404")  # no path escapes out of the scene folder
            return str(target)
        return super().translate_path(path)

    def do_GET(self) -> None:
        # a folder of several scenes: /data/scenes.json lists them (a single scene has no such file)
        if (
            self.path.split("?", 1)[0] == "/data/scenes.json"
            and not (self._scene / "scenes.json").exists()
        ):
            names = sorted(m.parent.name for m in self._scene.glob("*/manifest.json"))
            if names:
                body = json.dumps(names).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # quiet: one line per error only
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(scene: Path, port: int = 8765, host: str = "127.0.0.1") -> _Server:
    """the server object (not started): tests start it in a thread"""
    scene = Path(scene)
    if not (scene / "manifest.json").exists() and not list(scene.glob("*/manifest.json")):
        raise FileNotFoundError(
            f"no manifest.json in {scene} or its sub-folders: run scripts/viewer/build_scene.py first"
        )
    return _Server((host, port), functools.partial(_Handler, scene=scene))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scene",
        type=Path,
        required=True,
        help="folder written by scripts/viewer/build_scene.py, or a folder of several such scenes",
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = make_server(a.scene, a.port, a.host)
    print(f"viewer: http://{a.host}:{a.port}/   (scene {a.scene}; Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
