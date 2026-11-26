"""app.py -- local web UI for dsp-lab.

    python app.py            # http://127.0.0.1:8765
    python app.py --port 8123

Standard library only: http.server + json + threading.  No Flask, no Jinja,
no bundler.  The front end is one hand-written HTML file that fetches JSON and
injects the SVG strings the back end returns.

Endpoints
    GET  /                       the UI
    GET  /web/<file>             static assets
    GET  /out/<file>             generated WAVs
    POST /api/fft                {"n":16384,"kind":"sine","freq":..., ...}
    POST /api/fir                {"n":51,"fc":1000,"fs":8000,"win":"hamming",...}
    POST /api/iir                {"order":6,"fc":1000,"fs":8000,"type":"lowpass"}
    POST /api/stft               {"nfft":256,"hop":64,"win":"hann","signal":"chirp"}
    POST /api/audio              {"kind":"fir","...":...}  -> {"wav": "/out/x.wav"}
    GET  /api/verify             last cross-check summary (if tools ran)

Every handler returns {"svg": "<svg ...>", "metrics": {...}, "notes": [...]}.
"""

import argparse
import json
import math
import mimetypes
import os
import socket
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dsp import audio as A          # noqa: E402
from dsp import fft as F            # noqa: E402
from dsp import fir as FIR          # noqa: E402
from dsp import iir as IIR          # noqa: E402
from dsp import stft as STFT        # noqa: E402
from viz import svg as SVG          # noqa: E402

WEB_DIR = os.path.join(HERE, "web")
OUT_DIR = os.path.join(HERE, "out")
DEFAULT_PORT = 8765

TWO_PI = 2.0 * math.pi


# ===========================================================================
# signal generators shared by the tabs (kept here so the UI has one vocabulary)
# ===========================================================================
SIGNALS = {
    "sine": "single sine",
    "two_tone": "two tones",
    "chirp": "log sweep",
    "impulse": "impulse",
    "step": "step",
    "noise": "white noise",
    "square": "square (aliased)",
    "am": "amplitude modulated",
    "bursts": "gated tone bursts",
    "dc": "constant",
}


def make_signal(kind, n, fs, freq=1000.0, freq2=2500.0, amp=0.8):
    kind = (kind or "sine").strip().lower()
    if kind == "sine":
        return A.sine(n, fs, freq, amp)
    if kind == "two_tone":
        a = A.sine(n, fs, freq, amp * 0.7)
        b = A.sine(n, fs, freq2, amp * 0.35)
        return [x + y for x, y in zip(a, b)]
    if kind == "chirp":
        return A.sine_sweep(n, fs, max(20.0, freq * 0.1), min(fs * 0.48, freq2), "log", amp)
    if kind == "impulse":
        s = [0.0] * n
        if n:
            s[0] = amp
        return s
    if kind == "step":
        return [amp if i >= n // 8 else 0.0 for i in range(n)]
    if kind == "noise":
        return A.white_noise(n, amp * 0.7, seed=12345)
    if kind == "square":
        return A.square(n, fs, freq, amp)
    if kind == "am":
        car = A.sine(n, fs, freq, 1.0)
        mod = [1.0 + 0.7 * math.sin(TWO_PI * 5.0 * i / fs) for i in range(n)]
        # (1 + 0.7) * amp would reach 1.44 for amp=0.8 and clip on the way out;
        # scale by the modulation peak so the composite stays inside [-1, 1]
        return [c * m * amp / 1.7 for c, m in zip(car, mod)]
    if kind == "bursts":
        g = STFT.signal_bursts(n, fs, min(freq, fs * 0.45), 0.25, 0.3)
        return [v * amp for v in g]
    if kind == "dc":
        return [amp * 0.5] * n
    raise ValueError("unknown signal %r" % kind)


# ===========================================================================
# handlers
# ===========================================================================
def api_fft(p):
    n = int(p.get("n", 1024))
    n = max(8, min(n, 131072))
    fs = float(p.get("fs", 8000.0))
    kind = p.get("signal", "sine")
    freq = float(p.get("freq", 1000.0))
    window_on = bool(p.get("window", False))
    win_name = p.get("win", "hann")
    mode = p.get("mode", "auto")
    notes = []

    x = make_signal(kind, n, fs, freq, float(p.get("freq2", 2500.0)))

    t0 = time.perf_counter()
    if window_on:
        w = FIR.window(win_name, n, periodic=True)
        xw = [x[i] * w[i] for i in range(n)]
    else:
        xw = list(x)
    X = F.fft_any(xw, mode)
    dt = (time.perf_counter() - t0) * 1e3

    half = n // 2
    mag = [abs(X[k]) for k in range(half + 1)]
    freqs = [k * fs / n for k in range(half + 1)]
    peak = max(mag) if mag else 0.0
    db = [20.0 * math.log10(v / peak) if peak > 0 and v > 0 else -200.0 for v in mag]

    # time-domain series, decimated by the plotter itself
    t_axis = [i / fs for i in range(n)]
    svg1 = SVG.line_plot(t_axis, xw, width=760, height=230,
                         title="input (%s, n=%d)" % (kind, n),
                         xlabel="time", ylabel="amplitude", xunit=" [s]")
    svg2 = SVG.line_plot(freqs[1:], db[1:], width=760, height=300,
                         title="magnitude spectrum", xlabel="frequency",
                         ylabel="magnitude", xunit=" [Hz]", yunit=" [dB]",
                         y_range=(-120.0, 5.0), colour="#4aa8ff",
                         gridlines=[{"y": -3.0, "colour": "#8b5cf6", "label": "-3 dB"},
                                    {"y": -60.0, "colour": "#6b7280", "label": "-60 dB"}])

    if not F.is_pow2(n):
        if mode == "zero":
            notes.append("n=%d is not a power of two: zero-padded to %d, so the bin "
                         "grid is fs/%d but the resolution is still fs/%d"
                         % (n, F.next_pow2(n), F.next_pow2(n), n))
        else:
            notes.append("n=%d is not a power of two: used Bluestein (chirp-z), "
                         "which is exact but ~3x slower than radix-2" % n)

    # spectral leakage demo numbers
    if window_on:
        cg = math.fsum(FIR.window(win_name, n, periodic=True))
        notes.append("window %s applied: coherent gain = %.4f, so every magnitude "
                     "drops by that factor (%.2f dB) unless you normalise"
                     % (win_name, cg, 20.0 * math.log10(cg)))

    return {
        "svg": [svg1, svg2],
        "metrics": {
            "n": n,
            "fft_time_ms": dt,
            "bin_width_hz": fs / n,
            "peak_bin": int(max(range(len(mag)), key=lambda i: mag[i])) if mag else 0,
            "peak_hz": freqs[int(max(range(len(mag)), key=lambda i: mag[i]))] if mag else 0.0,
            "dc": mag[0] if mag else 0.0,
            "nyquist": mag[-1] if mag else 0.0,
            "energy_parseval": math.fsum(v * v for v in mag),
            "windowed": window_on,
            "window": win_name if window_on else None,
        },
        "notes": notes,
    }


def api_fir(p):
    fs = float(p.get("fs", 8000.0))
    fc = float(p.get("fc", 1000.0))
    n = int(p.get("n", 51))
    n = max(3, min(n, 4001))
    win = p.get("win", "hamming")
    kind = p.get("type", "lowpass")
    beta = float(p.get("beta", 6.0))
    notes = []

    if kind == "highpass":
        h = FIR.highpass(n, fc, fs, win, beta)
    elif kind == "bandpass":
        h = FIR.bandpass(n, float(p.get("f1", 800.0)), float(p.get("f2", 1500.0)),
                         fs, win, beta)
    else:
        h = FIR.lowpass(n, fc, fs, win, beta)

    npts = 2048
    H = FIR.freqresp(h, npts=npts)
    mag = [abs(v) for v in H]
    db = FIR.magnitude_db(H)
    freqs = [k * fs / (2.0 * (npts // 2)) for k in range(npts // 2 + 1)]
    db_half = db[:npts // 2 + 1]

    metrics = FIR.analyze(h, fs, None if kind != "lowpass" else fc, npts=npts)
    if kind == "lowpass":
        sf = 1.5 * fc
        i0 = int(math.ceil(min(sf, fs / 2.0) / fs * npts))
        metrics["stopband_db"] = max(db[i0:npts // 2 + 1])
        metrics["stopband_from_hz"] = sf
        # flat part only: at 0.9*fc the transition band has already begun
        # (Hamming is 0.1 dB down at 0.77*fc for N=51), so measuring there
        # would report the intended roll-off as ripple
        metrics["passband_ripple_db"] = max(
            abs(v) for v in db[:max(2, int(0.5 * fc / fs * npts))])
        metrics["passband_measured_to_hz"] = 0.5 * fc
    metrics["window"] = win
    metrics["type"] = kind

    svg1 = SVG.stem_plot(h, height=240, title="impulse response h[n] (%d taps)" % n,
                         ylabel="h[n]")
    svg2 = SVG.line_plot(freqs[1:], db_half[1:], width=760, height=330,
                         title="|H(f)|  %s, %s window, N=%d" % (kind, win, n),
                         xlabel="frequency", ylabel="magnitude",
                         xunit=" [Hz]", yunit=" [dB]",
                         y_range=(-140.0, 10.0), colour="#4aa8ff",
                         gridlines=[{"y": -3.0, "colour": "#8b5cf6", "label": "-3 dB"},
                                    {"y": -55.0, "colour": "#f59e0b", "label": "-55 dB gate"},
                                    {"y": -70.0, "colour": "#ef4444", "label": "-70 dB gate"}],
                         markers=[{"x": metrics["minus6db_hz"], "y": -6.0,
                                   "label": "-6 dB", "colour": "#ff5f56"}])

    notes.append("N=%d taps -> group delay %.1f samples = %.3f ms at %.0f Hz"
                 % (n, (n - 1) / 2.0, 1000.0 * (n - 1) / 2.0 / fs, fs))
    if kind == "lowpass":
        notes.append("stopband measured from %.0f Hz: %.2f dB"
                     % (metrics["stopband_from_hz"], metrics["stopband_db"]))
    if win in ("hamming",) and kind == "lowpass" and metrics.get("stopband_db", 0) > -55:
        notes.append("Hamming cannot reach -55 dB here: its first sidelobe is "
                     "-42.7 dB, and the floor is set by the window, not by N. "
                     "Use Blackman or a Kaiser with beta>=5.1.")

    return {"svg": [svg1, svg2], "metrics": metrics, "notes": notes}


def api_iir(p):
    fs = float(p.get("fs", 8000.0))
    fc = float(p.get("fc", 1000.0))
    order = int(p.get("order", 6))
    order = max(1, min(order, 16))
    kind = p.get("type", "lowpass")
    notes = []

    t0 = time.perf_counter()
    if kind == "highpass":
        d = IIR.butter_highpass(order, fc, fs)
    elif kind == "bandpass":
        d = IIR.butter_bandpass(order, float(p.get("f1", 800.0)),
                                float(p.get("f2", 1500.0)), fs)
    else:
        d = IIR.butter_lowpass(order, fc, fs)
    dt = (time.perf_counter() - t0) * 1e3

    npts = 2048
    H = IIR.freqresp(d["sos"], npts=npts)
    mag = [abs(v) for v in H]
    db = IIR.magnitude_db(H)
    freqs = [k * fs / npts for k in range(npts // 2 + 1)]
    db_half = db[:npts // 2 + 1]
    gd = IIR.group_delay(d["sos"], npts=npts)[:npts // 2 + 1]

    m = IIR.analyze(d, npts=npts)
    m["design_time_ms"] = dt
    m["type"] = kind
    m["fc"] = fc

    # the pitfall, shown live: run the naive substitution for comparison
    if kind == "lowpass" and order <= 12:
        bn, an = IIR.poly_substitution_naive(order, fc, fs)
        try:
            sos_n = IIR.sos_from_ba(bn, an)
            Hn = IIR.freqresp(sos_n, npts=npts)
            dbn = IIR.magnitude_db(Hn)
            band = dbn[:max(2, int(0.5 * fc / fs * npts))]
            m["naive_peak_passband_db"] = max(0.0, max(band))
        except Exception:  # noqa: BLE001
            m["naive_peak_passband_db"] = None
        notes.append("root-mapped passband peak %.4f dB vs naive polynomial "
                     "substitution %.4f dB -- the naive numerator keeps only the "
                     "constant gain and drops the (z+1)^%d zeros at z=-1, so the "
                     "passband bulges; float64 round-off is NOT the cause "
                     "(correct expansion matches to ~1e-9 at n=12)"
                     % (m["peak_passband_db"],
                        m.get("naive_peak_passband_db") or 0.0, order))

    if order > 8:
        notes.append("order %d exceeds 8: a single (b, a) section loses precision, "
                     "so the cascade of %d biquads is used (this is why SOS exists)"
                     % (order, len(d["sos"])))
    notes.append("-3 dB at %.4f Hz (target %.1f Hz, error %.4f Hz) after prewarp"
                 % (m["minus3db_hz"], fc, m["minus3db_hz"] - fc))
    notes.append("%d sections, max pole radius %.6f, group delay %.2f samples"
                 % (len(d["sos"]), m["radius_max_pole"],
                    sorted(gd)[len(gd) // 2]))

    svg1 = SVG.line_plot(freqs[1:], db_half[1:], width=760, height=330,
                         title="|H(f)|  Butterworth %s N=%d" % (kind, order),
                         xlabel="frequency", ylabel="magnitude",
                         xunit=" [Hz]", yunit=" [dB]",
                         y_range=(-140.0, 10.0), colour="#4aa8ff",
                         gridlines=[{"y": -3.0, "colour": "#8b5cf6", "label": "-3 dB"}],
                         markers=[{"x": m["minus3db_hz"], "y": -3.0103,
                                   "label": "-3 dB @ %.1f Hz" % m["minus3db_hz"],
                                   "colour": "#ff5f56"}])
    svg2 = SVG.line_plot(freqs[1:len(gd)], gd[1:len(gd)], width=760, height=230,
                         title="group delay", xlabel="frequency", ylabel="group delay",
                         xunit=" [Hz]", yunit=" [samples]", colour="#f9a825")
    return {"svg": [svg1, svg2], "metrics": m, "notes": notes}


def api_stft(p):
    fs = float(p.get("fs", 8000.0))
    nfft = int(p.get("nfft", 256))
    nfft = max(16, min(nfft, 4096))
    hop = p.get("hop")
    hop = int(hop) if hop not in (None, "", "0") else max(1, nfft // 4)
    hop = max(1, min(hop, nfft))
    win = p.get("win", "hann")
    dur = float(p.get("dur", 1.0))
    n = int(dur * fs)
    kind = p.get("signal", "chirp")
    notes = []

    x = make_signal(kind, n, fs, float(p.get("freq", 1000.0)),
                    float(p.get("freq2", 2500.0)))

    r = STFT.stft(x, fs, nfft=nfft, hop=hop, win=win)
    t0 = time.perf_counter()
    svg1 = SVG.spectrogram(r["db"], fs=fs, nfft=nfft, hop=hop,
                           title="spectrogram  %s  nfft=%d hop=%d %s"
                                 % (kind, nfft, hop, win),
                           width=760, height=340)
    dt = (time.perf_counter() - t0) * 1e3

    # one frame in the middle, to show the window+FFT of a single slice
    mid = r["n_frames"] // 2
    fdb = r["db"][mid] if r["mag"] else []
    svg2 = SVG.line_plot(r["freqs"][1:], fdb[1:], width=760, height=230,
                         title="one frame (t=%.2f s)" % r["times"][mid] if r["times"] else "one frame",
                         xlabel="frequency", ylabel="level",
                         xunit=" [Hz]", yunit=" [dB]", y_range=(-120.0, 5.0),
                         colour="#12b886")

    dev1, dev2 = STFT.overlap_add_test(nfft, hop, win)
    metrics = {
        "n_frames": r["n_frames"],
        "n_bins": r["n_bins"],
        "nfft": nfft,
        "nfft_fft": r["nfft_fft"],
        "hop": hop,
        "overlap_pct": 100.0 * (1.0 - hop / float(nfft)),
        "bin_width_hz": fs / r["nfft_fft"],
        "time_res_ms": 1000.0 * hop / fs,
        "duration_s": len(x) / fs,
        "cola_amplitude_dev": dev1,
        "cola_power_dev": dev2,
        "svg_time_ms": dt,
        "coherent_gain": r["coherent_gain"],
        "window": win,
    }
    if dev1 > 1e-9:
        notes.append("this window/hop pair is not amplitude-COLA (deviation %.2e): "
                     "overlap-add synthesis will ripple by that much" % dev1)
    else:
        notes.append("window/hop satisfies amplitude COLA exactly: overlap-add "
                     "reconstruction is ripple-free")
    notes.append("time resolution %.1f ms vs frequency resolution %.1f Hz -- "
                 "the product is fixed at ~1, so one improves only by worsening "
                 "the other" % (metrics["time_res_ms"], metrics["bin_width_hz"]))
    return {"svg": [svg1, svg2], "metrics": metrics, "notes": notes}


def api_audio(p):
    """Render a WAV and return its URL plus a level report."""
    fs = float(p.get("fs", 8000.0))
    kind = p.get("kind", "fft")
    dur = float(p.get("dur", 1.0))
    n = max(16, int(dur * fs))
    notes = []

    src = make_signal(p.get("signal", "sine"), n, fs,
                      float(p.get("freq", 1000.0)), float(p.get("freq2", 2500.0)))

    if kind == "fir":
        win = p.get("win", "hamming")
        taps = int(p.get("n", 51))
        fc = float(p.get("fc", 1000.0))
        h = FIR.lowpass(taps, fc, fs, win)
        dry_path = "dry_%s_%d.wav" % (p.get("signal", "sine"), n)
        wet_path = "fir_%s_%d_%d_%s.wav" % (p.get("signal", "sine"), taps,
                                            int(fc), win)
        y = [0.0] * n
        # direct-form FIR convolution, written out
        for i in range(n):
            acc = 0.0
            for k in range(min(i + 1, len(h))):
                acc += h[k] * src[i - k]
            y[i] = acc
        notes.append("FIR %s N=%d fc=%.0f Hz: delay %.1f samples (%.2f ms)"
                     % (win, taps, fc, (taps - 1) / 2.0,
                        1000.0 * (taps - 1) / 2.0 / fs))
    elif kind == "iir":
        order = int(p.get("order", 6))
        fc = float(p.get("fc", 1000.0))
        d = IIR.butter_lowpass(order, fc, fs)
        dry_path = "dry_%s_%d.wav" % (p.get("signal", "sine"), n)
        wet_path = "iir_%s_%d_%d.wav" % (p.get("signal", "sine"), order, int(fc))
        y = IIR.sosfilt(d["sos"], src)
        notes.append("IIR Butterworth N=%d: nonlinear phase, but only %d "
                     "multiply-adds per sample vs %d for an equivalent FIR"
                     % (order, len(d["sos"]) * 5, 8 * order + 1))
    elif kind == "quant":
        bits = int(p.get("bits", 8))
        dry_path = "dry_%s_%d.wav" % (p.get("signal", "sine"), n)
        wet_path = "quant_%s_%dbit.wav" % (p.get("signal", "sine"), bits)
        levels = 2 ** (bits - 1)
        y = [round(v * levels) / levels for v in src]
        notes.append("%d-bit quantisation: step = %.5f, SNR ~ %.1f dB"
                     % (bits, 2.0 / (2 ** bits), 6.02 * bits + 1.76))
    else:
        dry_path = "dry_%s_%d.wav" % (p.get("signal", "sine"), n)
        wet_path = None
        y = None
        notes.append("no processing selected: only the dry signal is rendered")

    os.makedirs(OUT_DIR, exist_ok=True)
    A.write_wav(os.path.join(OUT_DIR, dry_path), src, fs, sampwidth=2)
    out = {"dry": "/out/" + dry_path,
           "dry_stats": A.clip_report(src)}
    if wet_path:
        A.write_wav(os.path.join(OUT_DIR, wet_path), y, fs, sampwidth=2)
        out["wet"] = "/out/" + wet_path
        out["wet_stats"] = A.clip_report(y)
    out["notes"] = notes
    return out


# ===========================================================================
# HTTP plumbing
# ===========================================================================
API = {
    "/api/fft": api_fft,
    "/api/fir": api_fir,
    "/api/iir": api_iir,
    "/api/stft": api_stft,
    "/api/audio": api_audio,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "dsp-lab/1.0"
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        # quiet by default; flip DSP_LAB_VERBOSE=1 to see request lines
        if os.environ.get("DSP_LAB_VERBOSE"):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    # ---- helpers ---------------------------------------------------------
    def _send(self, code, body, ctype="text/html; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False),
                   "application/json; charset=utf-8")

    def _safe_join(self, root, rel):
        rel = urllib.parse.unquote(rel).lstrip("/").replace("\\", "/")
        full = os.path.abspath(os.path.join(root, rel))
        root_abs = os.path.abspath(root)
        if not full.startswith(root_abs + os.sep) and full != root_abs:
            return None
        return full

    # ---- routing ---------------------------------------------------------
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._serve_file(os.path.join(WEB_DIR, "index.html"),
                                    "text/html; charset=utf-8")
        if path.startswith("/web/"):
            full = self._safe_join(WEB_DIR, path[len("/web/"):])
            return self._maybe_file(full)
        if path.startswith("/out/"):
            full = self._safe_join(OUT_DIR, path[len("/out/"):])
            return self._maybe_file(full, cache=False)
        if path == "/api/signals":
            return self._json({"signals": SIGNALS,
                               "windows": list(FIR.WINDOWS) + ["kaiser"]})
        if path == "/api/health":
            return self._json({"ok": True, "python": sys.version.split()[0],
                               "deps": "stdlib only"})
        return self._json({"error": "not found", "path": path}, 404)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        fn = API.get(path)
        if fn is None:
            return self._json({"error": "no such endpoint", "path": path}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            params = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(params, dict):
                raise ValueError("payload must be a JSON object")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": "bad request: %s" % e}, 400)
        try:
            t0 = time.perf_counter()
            result = fn(params)
            result.setdefault("metrics", {})["total_ms"] = (time.perf_counter() - t0) * 1e3
            return self._json(result)
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc(limit=6)
            sys.stderr.write(tb)
            return self._json({"error": "%s: %s" % (type(e).__name__, e),
                               "trace": tb.splitlines()[-6:]}, 500)

    # ---- static ----------------------------------------------------------
    def _maybe_file(self, full, cache=True):
        if not full or not os.path.isfile(full):
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith(".wav"):
            ctype = "audio/wav"
        return self._serve_file(full, ctype, cache=cache)

    def _serve_file(self, full, ctype, cache=True):
        if not os.path.isfile(full):
            return self._json({"error": "missing file: %s" % full}, 404)
        with open(full, "rb") as f:
            data = f.read()
        extra = None if cache else {"Cache-Control": "no-store"}
        return self._send(200, data, ctype, extra)


def free_port(start=DEFAULT_PORT, tries=40):
    """Find a free port starting at `start`.

    Binding each candidate in turn is the only reliable check on Windows:
    a connect() probe can succeed against a socket in TIME_WAIT.
    """
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port in %d..%d" % (start, start + tries - 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description="dsp-lab local UI")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="open a browser")
    ap.add_argument("--no-port-scan", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    port = args.port if args.no_port_scan else free_port(args.port)
    srv = ThreadingHTTPServer((args.host, port), Handler)
    srv.daemon_threads = True
    url = "http://%s:%d" % (args.host, port)

    print("dsp-lab")
    print("  serving   %s" % HERE)
    print("  url       %s" % url)
    print("  python    %s" % sys.version.split()[0])
    print("  deps      standard library only")
    print("  stop      Ctrl+C")
    if args.open:
        import webbrowser
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())