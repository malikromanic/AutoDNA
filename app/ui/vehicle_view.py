"""Vehicle View page: the three.js viewer from ``app/viewer3d`` inside the app.

The page is served by a small HTTP server on 127.0.0.1, because a browser
does not let a ``file://`` page load JavaScript modules or the 3D model.
"""

import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QVBoxLayout, QWidget

VIEWER_DIR = Path(__file__).resolve().parent.parent / "viewer3d"


class _ViewerRequestHandler(SimpleHTTPRequestHandler):
    """Serves the viewer files without printing every request."""

    # Windows can report .js as text/plain, which the browser rejects for modules.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".glb": "model/gltf-binary",
    }

    def end_headers(self):
        # Always reload, so edits to the viewer show up immediately.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format, *args):
        pass


def _start_server() -> ThreadingHTTPServer:
    """Serve VIEWER_DIR on a free local port in a background thread."""
    handler = partial(_ViewerRequestHandler, directory=str(VIEWER_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class VehicleView(QWidget):
    """3D model of the vehicle."""

    def __init__(self):
        super().__init__()
        self._server = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.webview = QWebEngineView()
        layout.addWidget(self.webview)

    def showEvent(self, event):
        """Load the viewer the first time the page is opened."""
        super().showEvent(event)
        if self._server is None:
            self._server = _start_server()
            port = self._server.server_address[1]
            self.webview.setUrl(QUrl(f"http://127.0.0.1:{port}/index.html"))
