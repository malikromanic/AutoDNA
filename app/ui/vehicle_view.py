"""Vehicle View page: the three.js viewer from ``app/viewer3d`` inside the app.

The page is served by a small HTTP server on 127.0.0.1, because a browser
does not let a ``file://`` page load JavaScript modules or the 3D model.

A side panel with sliders and preset buttons drives the animation. Every
change is sent to the page as ``window.autodna.setState({...})`` (defined in
``viewer3d/controls.js``) with ``runJavaScript``.
"""

import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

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


# (state key, label, unit, min, max, step, slider value -> state value)
_SLIDERS = [
    ("rpm",   "Engine speed", "rpm",  0, 7000, 50, 1),
    ("speed", "Speed",        "km/h", 0, 200,  1,  1),
    ("fuel",  "Fuel",         "%",    0, 100,  1,  0.01),
]

# Preset buttons: (label, slider values). Fuel is left as it is.
_PRESETS = [
    ("Stop",   {"rpm": 0,    "speed": 0}),
    ("Idle",   {"rpm": 800,  "speed": 0}),
    ("City",   {"rpm": 2000, "speed": 50}),
    ("Cruise", {"rpm": 2500, "speed": 110}),
]


class VehicleView(QWidget):
    """3D model of the vehicle with a side panel of test controls."""

    def __init__(self):
        super().__init__()
        self._server = None
        self._sliders = {}  # state key -> (QSlider, value label, definition)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.webview = QWebEngineView()
        # The page forgets its state when it (re)loads, so send all values again.
        self.webview.loadFinished.connect(lambda ok: ok and self._send_state(self._values()))
        layout.addWidget(self.webview, stretch=1)
        layout.addWidget(self._build_panel())

    def _build_panel(self) -> QFrame:
        panel = QFrame()
        panel.setFixedWidth(220)
        panel.setStyleSheet("""
            QFrame { background-color: #f4f5f7; border-left: 1px solid #d0d0d0; }
            QLabel { border: none; color: #333333; font-size: 12px; }
            QPushButton {
                background-color: #ffffff; border: 1px solid #d0d0d0;
                border-radius: 6px; padding: 6px 10px; font-size: 12px; color: #333333;
            }
            QPushButton:hover { background-color: #eaf1fb; border-color: #0066cc; color: #0066cc; }
        """)
        col = QVBoxLayout(panel)
        col.setContentsMargins(14, 14, 14, 14)

        title = QLabel("TEST CONTROLS")
        title.setStyleSheet("color: #aaaaaa; font-size: 9px; font-weight: bold; letter-spacing: 1px;")
        col.addWidget(title)

        for definition in _SLIDERS:
            key, _label, _unit, lo, hi, step, _scale = definition
            value_label = QLabel()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setSingleStep(step)
            slider.setPageStep(step * 10)
            self._sliders[key] = (slider, value_label, definition)
            slider.valueChanged.connect(lambda _v, k=key: self._on_slider(k))
            col.addWidget(value_label)
            col.addWidget(slider)

        self._sliders["fuel"][0].setValue(100)  # start with a full tank, like the page
        for key in self._sliders:
            self._update_label(key)

        col.addSpacing(10)
        for text, values in _PRESETS:
            button = QPushButton(text)
            button.clicked.connect(lambda _c, v=values: self._apply_preset(v))
            col.addWidget(button)
        col.addStretch()
        return panel

    def _values(self) -> dict:
        """Current slider positions converted to setState values."""
        return {key: s.value() * d[6] for key, (s, _l, d) in self._sliders.items()}

    def _update_label(self, key: str):
        slider, value_label, (_k, label, unit, *_rest) = self._sliders[key]
        value_label.setText(f"{label}: {slider.value()} {unit}")

    def _on_slider(self, key: str):
        self._update_label(key)
        self._send_state({key: self._values()[key]})

    def _apply_preset(self, values: dict):
        for key, value in values.items():
            self._sliders[key][0].setValue(value)  # triggers _on_slider

    def _send_state(self, values: dict):
        """Call window.autodna.setState(values) in the page, if it is loaded."""
        js = f"window.autodna && window.autodna.setState({json.dumps(values)});"
        self.webview.page().runJavaScript(js)

    def showEvent(self, event):
        """Load the viewer the first time the page is opened."""
        super().showEvent(event)
        if self._server is None:
            self._server = _start_server()
            port = self._server.server_address[1]
            # ?embedded hides the page's own HTML sliders (the panel replaces them).
            self.webview.setUrl(QUrl(f"http://127.0.0.1:{port}/index.html?embedded=1"))
