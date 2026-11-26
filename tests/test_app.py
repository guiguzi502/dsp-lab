"""Tests for app.py: the HTTP surface, exercised in-process.

The server is started on port 0 (the OS picks a free one) inside a thread, so
these tests never collide with a running `python app.py` and never leave a
socket open.  No third-party imports: urllib from the standard library is the
client.
"""

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

import app
from http.server import ThreadingHTTPServer


# ---------------------------------------------------------------------------
# server fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True)
    t.start()
    # wait until the socket actually accepts
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.02)
    yield "http://127.0.0.1:%d" % port
    srv.shutdown()
    srv.server_close()
    t.join(timeout=2.0)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=60) as r:
        return r.status, r.read()


def post(base, path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode())


# ---------------------------------------------------------------------------
# static surface
# ---------------------------------------------------------------------------
def test_root_serves_the_ui(server):
    st, body = get(server, "/")
    assert st == 200
    text = body.decode("utf-8")
    assert "<!DOCTYPE html>" in text
    assert "dsp-lab" in text
    # the four required tabs plus audio
    for tab in ("FFT", "FIR", "IIR", "STFT"):
        assert tab in text


def test_health(server):
    st, body = get(server, "/api/health")
    d = json.loads(body.decode())
    assert d["ok"] is True
    assert d["deps"] == "stdlib only"


def test_static_asset_served(server):
    st, body = get(server, "/web/index.html")
    assert st == 200
    assert b"<!DOCTYPE html>" in body


def test_404_for_unknown_endpoint(server):
    with pytest.raises(urllib.error.HTTPError) as ei:
        get(server, "/api/nope")
    assert ei.value.code == 404


def test_path_traversal_is_blocked(server):
    with pytest.raises(urllib.error.HTTPError) as ei:
        get(server, "/web/../app.py")
    assert ei.value.code in (403, 404)


def test_signals_listing(server):
    st, body = get(server, "/api/signals")
    d = json.loads(body.decode())
    assert "chirp" in d["signals"]
    assert "hamming" in d["windows"]


# ---------------------------------------------------------------------------
# FFT endpoint
# ---------------------------------------------------------------------------
def test_fft_returns_svg_and_metrics(server):
    st, d = post(server, "/api/fft",
                 {"n": 1024, "fs": 8000, "signal": "sine", "freq": 1000})
    assert st == 200
    assert len(d["svg"]) == 2
    assert d["svg"][1].startswith("<svg")
    assert d["metrics"]["n"] == 1024
    assert abs(d["metrics"]["bin_width_hz"] - 8000.0 / 1024) < 1e-9
    assert d["metrics"]["peak_bin"] == 128      # 1000 Hz / 7.8125 Hz per bin


def test_fft_non_power_of_two_bluestein(server):
    st, d = post(server, "/api/fft",
                 {"n": 1000, "fs": 8000, "signal": "sine", "freq": 1000,
                  "mode": "auto"})
    assert st == 200
    assert any("Bluestein" in n for n in d["notes"])


def test_fft_non_power_of_two_zeropad(server):
    st, d = post(server, "/api/fft",
                 {"n": 1000, "fs": 8000, "signal": "sine", "freq": 1000,
                  "mode": "zero"})
    assert st == 200
    assert any("zero-padded" in n for n in d["notes"])


def test_fft_window_note_mentions_coherent_gain(server):
    st, d = post(server, "/api/fft",
                 {"n": 512, "fs": 8000, "signal": "sine", "freq": 1000,
                  "window": True, "win": "hamming"})
    assert any("coherent gain" in n for n in d["notes"])


def test_fft_rejects_nonsense_payload(server):
    data = b"not json"
    req = urllib.request.Request(server + "/api/fft", data=data,
                                headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=30)
    assert ei.value.code == 400


# ---------------------------------------------------------------------------
# FIR endpoint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["lowpass", "highpass", "bandpass"])
def test_fir_types(server, kind):
    st, d = post(server, "/api/fir",
                 {"type": kind, "n": 51, "fc": 1000, "fs": 8000,
                  "win": "hamming", "f1": 800, "f2": 1500})
    assert st == 200
    assert len(d["svg"]) == 2
    assert d["metrics"]["n_taps"] == 51


def test_fir_hamming_reports_the_stopband(server):
    st, d = post(server, "/api/fir",
                 {"type": "lowpass", "n": 51, "fc": 1000, "fs": 8000,
                  "win": "hamming"})
    assert d["metrics"]["stopband_db"] <= -55.0


def test_fir_blackman_reports_the_stopband(server):
    st, d = post(server, "/api/fir",
                 {"type": "lowpass", "n": 51, "fc": 1000, "fs": 8000,
                  "win": "blackman"})
    assert d["metrics"]["stopband_db"] <= -70.0


# ---------------------------------------------------------------------------
# IIR endpoint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 4, 6, 8, 12, 16])
def test_iir_orders(server, order):
    st, d = post(server, "/api/iir",
                 {"type": "lowpass", "order": order, "fc": 1000, "fs": 8000})
    assert st == 200
    assert d["metrics"]["order"] == order
    assert d["metrics"]["stable"] is True


def test_iir_minus3db_is_on_fc(server):
    st, d = post(server, "/api/iir",
                 {"type": "lowpass", "order": 6, "fc": 1000, "fs": 8000})
    assert abs(d["metrics"]["minus3db_hz"] - 1000.0) < 1.0


def test_iir_reports_the_pitfall_comparison(server):
    st, d = post(server, "/api/iir",
                 {"type": "lowpass", "order": 6, "fc": 1000, "fs": 8000})
    naive = d["metrics"].get("naive_peak_passband_db")
    assert naive is not None
    assert naive > 0.5, "the naive route should show the inflated passband"
    assert any("passband peak" in n for n in d["notes"])


def test_iir_high_order_suggests_sos(server):
    st, d = post(server, "/api/iir",
                 {"type": "lowpass", "order": 12, "fc": 1000, "fs": 8000})
    assert any("order 12 exceeds 8" in n for n in d["notes"])


# ---------------------------------------------------------------------------
# STFT endpoint
# ---------------------------------------------------------------------------
def test_stft_returns_spectrogram(server):
    st, d = post(server, "/api/stft",
                 {"signal": "chirp", "nfft": 256, "hop": 64, "win": "hann",
                  "dur": 0.5, "fs": 8000})
    assert st == 200
    assert len(d["svg"]) == 2
    assert d["metrics"]["nfft"] == 256
    assert d["metrics"]["hop"] == 64
    assert abs(d["metrics"]["overlap_pct"] - 75.0) < 1e-9
    assert d["metrics"]["n_frames"] > 5


def test_stft_reports_cola(server):
    st, d = post(server, "/api/stft",
                 {"signal": "chirp", "nfft": 256, "hop": 64, "win": "hann",
                  "dur": 0.3, "fs": 8000})
    assert d["metrics"]["cola_amplitude_dev"] < 1e-9
    assert any("COLA" in n for n in d["notes"])


def test_stft_flags_non_cola_window(server):
    st, d = post(server, "/api/stft",
                 {"signal": "chirp", "nfft": 256, "hop": 128, "win": "blackman",
                  "dur": 0.3, "fs": 8000})
    assert d["metrics"]["cola_amplitude_dev"] > 0.05
    assert any("not amplitude-COLA" in n for n in d["notes"])


def test_stft_time_frequency_product_is_fixed(server):
    """df * dt == fs/nfft * hop/fs == hop/nfft, independent of fs."""
    st, d = post(server, "/api/stft",
                 {"signal": "chirp", "nfft": 256, "hop": 32, "win": "hann",
                  "dur": 0.3, "fs": 8000})
    m = d["metrics"]
    product = m["bin_width_hz"] * m["time_res_ms"] / 1000.0
    assert abs(product - m["hop"] / float(m["nfft"])) < 1e-9


# ---------------------------------------------------------------------------
# audio endpoint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["fir", "iir", "quant"])
def test_audio_renders_both_files(server, kind):
    st, d = post(server, "/api/audio",
                 {"kind": kind, "signal": "sine", "freq": 1000, "dur": 0.3,
                  "fc": 800, "n": 31, "order": 6, "bits": 8, "fs": 8000})
    assert st == 200
    assert d["dry"].startswith("/out/")
    assert d["wet"].startswith("/out/")
    # the files must actually be fetchable
    for url in (d["dry"], d["wet"]):
        st2, body = get(server, url)
        assert st2 == 200
        assert body[:4] == b"RIFF"


def test_audio_filters_attenuate_a_blocked_tone(server):
    """A 3000 Hz tone through a 500 Hz lowpass must come out much quieter."""
    st, d = post(server, "/api/audio",
                 {"kind": "fir", "signal": "sine", "freq": 3000, "dur": 0.3,
                  "fc": 500, "n": 81, "fs": 8000})
    assert d["wet_stats"]["peak"] < d["dry_stats"]["peak"] * 0.2


def test_quantisation_adds_level_steps(server):
    st, d = post(server, "/api/audio",
                 {"kind": "quant", "signal": "sine", "freq": 300, "dur": 0.3,
                  "bits": 3, "fs": 8000})
    assert any("quantisation" in n for n in d["notes"])


# ---------------------------------------------------------------------------
# robustness
# ---------------------------------------------------------------------------
def test_out_of_range_parameters_are_clamped(server):
    st, d = post(server, "/api/fft", {"n": 99999999, "fs": 8000,
                                      "signal": "sine", "freq": 1000})
    assert st == 200
    assert d["metrics"]["n"] <= 131072


def test_unknown_signal_returns_500_with_message(server):
    with pytest.raises(urllib.error.HTTPError) as ei:
        post(server, "/api/fft", {"n": 64, "signal": "nonsense", "fs": 8000})
    assert ei.value.code == 500
    body = json.loads(ei.value.read().decode())
    assert "unknown signal" in body["error"]


def test_free_port_returns_a_bindable_port():
    p = app.free_port(39000, tries=50)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", p))   # must not raise


def test_make_signal_covers_every_advertised_kind():
    for kind in app.SIGNALS:
        s = app.make_signal(kind, 256, 8000.0, 1000.0, 2500.0)
        assert len(s) == 256
        assert all(abs(v) <= 1.0 + 1e-9 for v in s)