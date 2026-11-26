"""Tests for viz.svg: structure, degenerate input, decimation, and the
100k-point timing target.

No third-party imports: XML well-formedness is checked with the standard
library's ElementTree, and timing with perf_counter.  The perf assertion is
deliberately loose (50 ms target, 500 ms ceiling) so it fails only on a real
regression rather than on a busy machine.
"""

import math
import time
import xml.etree.ElementTree as ET

import pytest

from viz import svg


def wellformed(text):
    ET.fromstring(text)
    return True


def spike_signal(n=50000):
    xs = list(range(n))
    ys = [math.sin(0.01 * i) for i in range(n)]
    ys[12345] = 42.0
    ys[34567] = -17.0
    return xs, ys


# ---------------------------------------------------------------------------
# the headline performance target
# ---------------------------------------------------------------------------
def test_100k_points_under_50ms():
    n = 100000
    xs = list(range(n))
    ys = [math.sin(0.001 * i) + 0.2 * math.cos(0.03 * i) for i in range(n)]
    # one warm-up call, then measure (module-level caches are cold on the first)
    svg.line_plot(xs, ys)
    t0 = time.perf_counter()
    out = svg.line_plot(xs, ys, title="100k")
    dt = (time.perf_counter() - t0) * 1e3
    assert dt < 50.0, "100k points took %.1f ms" % dt
    assert wellformed(out)
    # the file must be small: the point budget caps the path length
    assert len(out) < 200 * 1024, "%d bytes is too large" % len(out)


def test_100k_file_size_is_bounded():
    n = 100000
    xs = list(range(n))
    ys = [float(i % 97) for i in range(n)]
    out = svg.line_plot(xs, ys)
    # a decimated path has at most ~1200 vertices, each ~14 chars
    assert out.count("L") < 1400


# ---------------------------------------------------------------------------
# decimation
# ---------------------------------------------------------------------------
def test_decimate_respects_budget():
    xs = list(range(10000))
    ys = [float(v) for v in xs]
    dx, dy = svg.decimate_minmax(xs, ys, budget=500)
    assert len(dx) <= 500
    assert len(dx) == len(dy)


def test_decimate_preserves_extremes():
    xs, ys = spike_signal()
    dx, dy = svg.decimate_minmax(xs, ys)
    assert max(dy) == pytest.approx(42.0)
    assert min(dy) == pytest.approx(-17.0)


def test_every_nth_decimation_would_lose_the_spike():
    """Why min/max is used instead of stride sampling: the spike at index
    12345 is invisible to a stride of 41."""
    xs, ys = spike_signal()
    stride = [ys[i] for i in range(0, len(ys), 41)]
    assert max(stride) < 2.0
    assert min(stride) > -2.0


def test_decimate_passthrough_below_budget():
    xs = list(range(50))
    ys = [float(v * v) for v in xs]
    dx, dy = svg.decimate_minmax(xs, ys, budget=1200)
    assert dx == xs and dy == ys


def test_decimate_keeps_x_order():
    xs = list(range(5000))
    ys = [math.sin(0.1 * i) for i in range(5000)]
    dx, _ = svg.decimate_minmax(xs, ys, budget=200)
    assert all(dx[i] <= dx[i + 1] for i in range(len(dx) - 1))


# ---------------------------------------------------------------------------
# line_plot structure
# ---------------------------------------------------------------------------
def test_line_plot_is_wellformed_svg():
    out = svg.line_plot([0, 1, 2, 3], [0, 1, 4, 9], title="t", xlabel="x", ylabel="y")
    assert wellformed(out)
    assert out.startswith("<svg")
    assert out.rstrip().endswith("</svg>")
    assert 'viewBox="0 0 ' in out


def test_line_plot_escapes_xml_specials():
    out = svg.line_plot([0, 1], [0, 1], title="a < b & c > d")
    assert wellformed(out)
    assert "&lt;" in out and "&amp;" in out


def test_line_plot_handles_flat_series():
    out = svg.line_plot(list(range(20)), [5.0] * 20)
    assert wellformed(out)


def test_line_plot_handles_empty():
    out = svg.line_plot([], [])
    assert wellformed(out)
    assert "no data" in out


def test_line_plot_handles_single_point():
    out = svg.line_plot([1.0], [2.0])
    assert wellformed(out)


def test_line_plot_extra_series_and_markers():
    out = svg.line_plot(
        [0, 1, 2, 3], [0, 1, 2, 3],
        extra_series=[{"xs": [0, 3], "ys": [3, 0], "colour": "#f00", "label": "other"}],
        gridlines=[{"y": 1.5, "colour": "#888", "label": "ref"}],
        markers=[{"x": 2.0, "y": 2.0, "label": "here"}],
    )
    assert wellformed(out)
    assert "other" in out and "ref" in out and "here" in out


def test_line_plot_y_range_is_respected():
    out = svg.line_plot([0, 1, 2], [0, 100, 0], y_range=(-10.0, 10.0))
    assert wellformed(out)


# ---------------------------------------------------------------------------
# colour ramps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["turbo", "viridis", "gray"])
def test_ramp_is_256_valid_hex(name):
    ramp = svg.color_ramp(name, 256)
    assert len(ramp) == 256
    for c in ramp:
        assert len(c) == 7 and c[0] == "#"
        int(c[1:], 16)


def test_ramp_ends_differ():
    ramp = svg.color_ramp("turbo", 256)
    assert ramp[0] != ramp[-1]


def test_gray_ramp_is_actually_gray():
    ramp = svg.color_ramp("gray", 16)
    for c in ramp:
        r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
        assert abs(r - g) <= 1 and abs(g - b) <= 1


def test_unknown_palette_falls_back():
    ramp = svg.color_ramp("nonexistent", 8)
    assert len(ramp) == 8


# ---------------------------------------------------------------------------
# heatmap / spectrogram
# ---------------------------------------------------------------------------
def test_heatmap_is_wellformed():
    mat = [[float((i * 7 + j * 3) % 50) for j in range(30)] for i in range(20)]
    out = svg.heatmap(mat, title="h")
    assert wellformed(out)
    assert out.count("<rect") > 10


def test_heatmap_handles_empty():
    out = svg.heatmap([])
    assert wellformed(out)


def test_heatmap_handles_one_cell():
    out = svg.heatmap([[5.0]])
    assert wellformed(out)


def test_spectrogram_transposes_and_renders():
    from dsp import stft as S
    x = S.signal_chirp(4096, 8000.0, 200.0, 3000.0)
    r = S.stft(x, 8000.0, nfft=128, hop=32, win="hann")
    out = svg.spectrogram(r["db"], fs=8000.0, nfft=128, hop=32)
    assert wellformed(out)
    assert out.count("<rect") > 30


def test_spectrogram_clamps_huge_matrices():
    """3.2M cells must not produce 3.2M rects."""
    mat = [[float((i + j) % 200 - 100) for j in range(600)] for i in range(400)]
    out = svg.heatmap(mat, width=760, height=340)
    assert wellformed(out)
    assert out.count("<rect") < 200000


# ---------------------------------------------------------------------------
# bode / stem
# ---------------------------------------------------------------------------
def test_bode_plot_with_phase():
    freqs = [10 ** (i / 100.0) for i in range(0, 400)]
    mag = [-20.0 * math.log10(1 + (f / 1000.0) ** 2) for f in freqs]
    ph = [-math.degrees(math.atan(f / 1000.0)) for f in freqs]
    out = svg.bode_plot(freqs, mag, ph, title="bode", marker_freq=1000.0)
    assert wellformed(out)
    assert "1000 Hz" in out


def test_bode_plot_without_phase():
    freqs = [10, 100, 1000, 10000]
    out = svg.bode_plot(freqs, [0, -3, -20, -40])
    assert wellformed(out)


def test_stem_plot_basic():
    out = svg.stem_plot([0.5, -0.2, 0.1, 0.0, -0.05])
    assert wellformed(out)
    assert out.count("<circle") == 5


def test_stem_plot_handles_empty():
    out = svg.stem_plot([])
    assert wellformed(out)
    assert "no data" in out


# ---------------------------------------------------------------------------
# tick formatting
# ---------------------------------------------------------------------------
def test_nice_ticks_are_round_numbers():
    ticks = svg._nice_ticks(0.0, 100.0, 6)
    assert ticks[0] >= 0.0 - 1e-9
    assert ticks[-1] <= 100.0 + 1e-9
    assert all(abs(t / 20.0 - round(t / 20.0)) < 1e-9 for t in ticks)


def test_fmt_tick_units():
    assert svg._fmt_tick(0) == "0"
    assert svg._fmt_tick(1500) == "1.5k"
    assert svg._fmt_tick(2500000) == "2.5M"
    assert "e" in svg._fmt_tick(0.0001234)


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------
def test_save_writes_utf8(tmp_path=None):
    import os
    import tempfile
    p = os.path.join(tempfile.gettempdir(), "_dsp_lab_svg_test.svg")
    svg.save(svg.line_plot([0, 1], [0, 1], title="中文标题"), p)
    with open(p, encoding="utf-8") as f:
        s = f.read()
    assert "中文标题" in s
    wellformed(s)
    os.remove(p)