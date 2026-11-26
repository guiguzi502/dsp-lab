"""verify_svg.py -- timing and structural checks for viz.svg.

    python tools/verify_svg.py

The acceptance target is: 100k points -> SVG in under 50 ms.
This script measures it and also asserts that the output is well-formed XML
and that decimation preserves peaks.
"""

import os
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dsp import stft as S
from viz import svg

FAILS = []
CHECKS = 0


def report(name, ok, detail=""):
    global CHECKS
    CHECKS += 1
    print("  %-58s %s  %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(name)


def wellformed(svg_text):
    try:
        ET.fromstring(svg_text)
        return True, ""
    except ET.ParseError as e:
        return False, str(e)


def main():
    print("== environment ==")
    print("  python %s" % sys.version.split()[0])

    # ---- 1. the headline target -------------------------------------------
    print("\n== 1. 100k points -> SVG under 50 ms ==")
    n = 100000
    xs = [i / 100.0 for i in range(n)]
    # a signal with real structure + sharp spikes, so decimation is exercised
    ys = []
    for i in range(n):
        v = math_sin(0.001 * i) + 0.3 * math_sin(0.017 * i)
        if i % 5000 == 0:
            v += 3.0
        ys.append(v)

    for label, reps in (("cold (module freshly imported)", 1), ("warm", 5)):
        best = None
        for _ in range(reps):
            t0 = time.perf_counter()
            out = svg.line_plot(xs, ys, title="100k point stress", xlabel="sample")
            dt = (time.perf_counter() - t0) * 1e3
            if best is None or dt < best:
                best = dt
        ok, err = wellformed(out)
        print("       |  %-34s %7.2f ms   %6.1f KB" % (label, best, len(out) / 1024.0))
        report("100k line_plot < 50 ms (%s)" % label.split(" ")[0], best < 50.0,
               "%.2f ms" % best)
        report("100k line_plot well-formed (%s)" % label.split(" ")[0], ok, err)

    # ---- 2. decimation keeps peaks ----------------------------------------
    print("\n== 2. decimation preserves spikes (min/max envelope) ==")
    n = 50000
    xs = list(range(n))
    ys = [0.0] * n
    ys[31337] = 99.0        # single-sample spike
    ys[41234] = -77.0       # single-sample trough
    dx, dy = svg.decimate_minmax(xs, ys, budget=1200)
    print("       |  %d points -> %d points" % (n, len(dx)))
    report("decimated to <= budget", len(dx) <= 1200, "%d" % len(dx))
    report("positive spike survives", max(dy) >= 99.0, "max=%.1f" % max(dy))
    report("negative trough survives", min(dy) <= -77.0, "min=%.1f" % min(dy))
    # every-Nth sampling would lose them; prove the difference
    every = [ys[i] for i in range(0, n, max(1, n // 1200))]
    print("       |  every-Nth would have max=%.2f min=%.2f (spike lost)"
          % (max(every), min(every)))
    report("every-Nth drops the spike (why we do not use it)", max(every) < 1.0,
           "max=%.2f" % max(every))

    # ---- 3. small series are not decimated --------------------------------
    print("\n== 3. series under budget pass through untouched ==")
    xs = list(range(100))
    ys = [float(i * i) for i in range(100)]
    dx, dy = svg.decimate_minmax(xs, ys, budget=1200)
    report("100 points unchanged", dx == xs and dy == ys, "%d points" % len(dx))

    # ---- 4. spectrogram -----------------------------------------------
    print("\n== 4. spectrogram heatmap ==")
    x = S.signal_chirp(8000, 8000.0, 200.0, 3000.0)
    r = S.stft(x, 8000.0, nfft=256, hop=64, win="hann")
    t0 = time.perf_counter()
    out = svg.spectrogram(r["db"], fs=8000.0, nfft=256, hop=64,
                          title="chirp 200-3000 Hz")
    dt = (time.perf_counter() - t0) * 1e3
    print("       |  %d frames x %d bins -> %6.1f KB in %.1f ms"
          % (r["n_frames"], r["n_bins"], len(out) / 1024.0, dt))
    ok, err = wellformed(out)
    report("spectrogram well-formed", ok, err)
    report("spectrogram under 100 ms", dt < 100.0, "%.1f ms" % dt)
    report("spectrogram has rect cells", out.count("<rect") > 50,
           "%d rects" % out.count("<rect"))

    # ---- 5. palettes -----------------------------------------------------
    print("\n== 5. large spectrogram is clamped to screen resolution ==")
    big = S.signal_chirp(400000, 8000.0, 100.0, 3900.0)
    rb = S.stft(big, 8000.0, nfft=2048, hop=128, win="hann")
    cells = rb["n_frames"] * rb["n_bins"]
    t0 = time.perf_counter()
    out = svg.spectrogram(rb["db"], fs=8000.0, nfft=2048, hop=128, title="big")
    dt = (time.perf_counter() - t0) * 1e3
    n_rect = out.count("<rect")
    print("       |  %d frames x %d bins = %s cells -> %.1f ms, %.1f KB, %d rects"
          % (rb["n_frames"], rb["n_bins"], "{:,}".format(cells), dt,
             len(out) / 1024.0, n_rect))
    report("large spectrogram well-formed", wellformed(out)[0])
    report("rect count clamped below cell count", n_rect < cells / 100,
           "%d rects vs %s cells" % (n_rect, "{:,}".format(cells)))
    report("large spectrogram under 2 s", dt < 2000.0, "%.0f ms" % dt)

    print("\n== 6. colour ramps ==")
    for name in ("turbo", "viridis", "gray"):
        ramp = svg.color_ramp(name, 256)
        report("%-8s ramp has 256 entries" % name, len(ramp) == 256, "%d" % len(ramp))
        report("%-8s ramp entries are valid hex" % name,
               all(len(c) == 7 and c[0] == "#" for c in ramp))
        print("       |  %s: %s ... %s" % (name, ramp[0], ramp[-1]))

    # ---- 6. other plot types ---------------------------------------------
    print("\n== 7. bode / stem / heatmap render ==")
    freqs = [10 ** (i / 200.0) for i in range(0, 700)]
    mag_db = [-10.0 * (1.0 if f > 1000 else (f / 1000.0) ** 2) for f in freqs]
    phase = [-45.0 * min(1.0, f / 1000.0) for f in freqs]
    out = svg.bode_plot(freqs, [(-m) for m in mag_db], phase, title="bode",
                        marker_freq=1000.0)
    ok, err = wellformed(out)
    report("bode_plot well-formed", ok, err)
    report("bode_plot draws marker", "1000 Hz" in out)

    out = svg.stem_plot([0.1, -0.2, 0.3, -0.1, 0.05], title="taps")
    ok, err = wellformed(out)
    report("stem_plot well-formed", ok, err)

    out = svg.heatmap([[float(i + j) for j in range(40)] for i in range(30)],
                      title="raw heatmap")
    ok, err = wellformed(out)
    report("heatmap well-formed", ok, err)

    # ---- 7. empty / degenerate input -------------------------------------
    print("\n== 8. degenerate inputs do not crash ==")
    for label, fn in (
        ("line_plot empty", lambda: svg.line_plot([], [])),
        ("line_plot one point", lambda: svg.line_plot([1.0], [2.0])),
        ("line_plot flat", lambda: svg.line_plot(list(range(50)), [0.0] * 50)),
        ("heatmap empty", lambda: svg.heatmap([])),
        ("stem empty", lambda: svg.stem_plot([])),
    ):
        try:
            o = fn()
            ok, err = wellformed(o)
            report(label, ok, err)
        except Exception as e:  # noqa: BLE001
            report(label, False, "%s: %s" % (type(e).__name__, e))

    print("\n== summary ==")
    if FAILS:
        print("  %d/%d checks FAILED" % (len(FAILS), CHECKS))
        for f in FAILS:
            print("    - " + f)
        return 1
    print("  %d/%d checks passed" % (CHECKS, CHECKS))
    return 0


def math_sin(v):
    import math
    return math.sin(v)


if __name__ == "__main__":
    sys.exit(main())