"""make_ui_shots.py -- screenshot the live UI, one PNG per tab.

    python tools/make_ui_shots.py

Starts app.py on a free port, drives each tab through its API so the page has
content, then screenshots the whole window with Edge headless.

This is a different kind of screenshot from make_shots.py: those render the SVG
in isolation, this one shows the real HTML shell with sliders and metrics, which
is what a reader wants to see before running the thing.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app  # noqa: E402

SHOTS = os.path.join(ROOT, "shots")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.isfile(EDGE):
    EDGE = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"

# each tab: (name, api path, payload that produces a representative view)
TABS = [
    # The tab is selected by URL hash; the parameter VALUES in the screenshot
    # come from the form defaults, because a headless Edge started from the CLI
    # cannot script the page.  So the defaults themselves are chosen to be the
    # interesting case -- see web/index.html's initial value attributes.
    ("07_ui_fft", "/api/fft",
     {"n": 1024, "fs": 8000, "signal": "sine", "freq": 1015, "window": False,
      "win": "", "mode": "auto"}),
    ("08_ui_fir", "/api/fir",
     {"type": "lowpass", "n": 51, "fc": 1000, "fs": 8000, "win": "hamming"}),
    ("09_ui_iir", "/api/iir",
     {"type": "lowpass", "order": 6, "fc": 1000, "fs": 8000}),
    ("10_ui_stft", "/api/stft",
     {"signal": "chirp", "nfft": 256, "hop": 64, "win": "hann", "dur": 1.0,
      "fs": 8000}),
]


def free_port(start=8900, tries=60):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port")


def warm(port, path, payload):
    """Run one API call so the server-side caches are hot before the shot."""
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (port, path),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(r.read())


def shot(port, tab, out_png, width=1600, height=1000):
    """Screenshot one tab.

    The tab is selected through the URL hash, which the page reads on load.
    Falls back to the default tab if the hash handling is not present, so the
    screenshot is still useful.
    """
    url = "file:///" if False else "http://127.0.0.1:%d/#%s" % (port, tab)
    cmd = [
        EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--no-default-browser-check", "--disable-extensions",
        "--virtual-time-budget=6000",
        "--window-size=%d,%d" % (width, height),
        "--force-device-scale-factor=1",
        "--screenshot=" + out_png,
        url,
    ]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    dt = (time.perf_counter() - t0) * 1e3
    ok = os.path.isfile(out_png) and os.path.getsize(out_png) > 5000
    return ok, dt, (r.stderr or b"")[:300].decode("utf-8", "replace")


def main():
    if not os.path.isfile(EDGE):
        print("Edge not found")
        return 1
    port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), app.Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    print("server on http://127.0.0.1:%d" % port)

    # warm every tab's endpoint first
    for _, path, payload in TABS:
        try:
            n = warm(port, path, payload)
            print("  warm %-10s %6d bytes" % (path, n))
        except Exception as e:  # noqa: BLE001
            print("  warm %-10s FAILED %s" % (path, e))

    made = []
    for name, path, payload in TABS:
        tab = name.split("_")[-1]
        out = os.path.join(SHOTS, name + ".png")
        ok, dt, err = shot(port, tab, out)
        if ok:
            print("  %-14s %7.1f KB  %.0f ms" % (name, os.path.getsize(out) / 1024.0, dt))
            made.append(out)
        else:
            print("  %-14s FAILED %s" % (name, err[:200]))

    srv.shutdown()
    srv.server_close()
    print("\n%d UI screenshots" % len(made))
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())